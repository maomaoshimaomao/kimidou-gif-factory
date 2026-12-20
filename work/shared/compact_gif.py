"""Explicit size profiles; preserve original exports and native analysis inputs."""
from pathlib import Path
from bisect import bisect_right
from itertools import accumulate
import argparse,io,json,shutil,struct,subprocess,sys,tempfile
from PIL import Image,ImageDraw,ImageSequence

BASE=Path(__file__).resolve().parent

def frame_schedule(boundaries_us,max_fps=None):
    if len(boundaries_us)<2 or boundaries_us[0]!=0 or any(b<=a for a,b in zip(boundaries_us,boundaries_us[1:])):
        raise ValueError('Strictly increasing presentation boundaries starting at zero required')
    total=boundaries_us[-1];count=len(boundaries_us)-1
    if max_fps is None:
        indices=list(range(count));times=boundaries_us
    else:
        if not 0<max_fps<=100:raise ValueError('Positive GIF frame rate at most100 required')
        n=min(count,max(1,round(total/1e6*max_fps)))
        times=[round(i*total/n) for i in range(n+1)]
        indices=[max(0,min(count-1,bisect_right(boundaries_us,(a+b)/2)-1)) for a,b in zip(times,times[1:])]
        indices[0]=0
        if n>1:indices[-1]=count-1
    ticks=[round(t/10000) for t in times]
    durations=[(b-a)*10 for a,b in zip(ticks,ticks[1:])]
    if any(t<=0 for t in durations):raise ValueError('Cadence below GIF timing precision')
    return indices,durations


def adaptive_schedule(frames, boundaries_us, max_fps):
    """Keep the ordinary cadence in motion, merge quiet frames and rescue brief salient peaks."""
    import numpy as np

    ordinary, holds = frame_schedule(boundaries_us, max_fps)
    if len(frames) != len(boundaries_us) - 1:
        raise ValueError('Frame and time counts differ')
    if len(ordinary) < 3 or any(a >= b for a,b in zip(ordinary,ordinary[1:])):
        return ordinary, holds
    signatures = [np.asarray(f.convert('RGB').resize((144,144),Image.Resampling.BILINEAR),
                             dtype=np.int16) for f in frames]
    ticks = [round(t / 10000) for t in boundaries_us]
    last = len(frames) - 1
    starts = [0, *(ms // 10 for ms in accumulate(holds))]
    total = starts[-1]
    timeline = dict(zip(starts, ordinary))
    protected = {starts[0], starts[-2]}

    def change(a, b):
        diff = np.abs(signatures[a] - signatures[b]).mean(axis=2)
        return float(diff.mean()), float(diff.reshape(18,8,18,8).mean(axis=(1,3)).max())

    def quiet(a, b):
        full, local = change(a, b)
        return full <= 3.8 and local <= 20.0

    # A conspicuous one-native-frame excursion must not disappear between
    # evenly spaced samples. Bound additions to avoid filling noisy footage.
    bursts = []
    ordinary_set = set(ordinary)
    adjacent_local = [change(i,i+1)[1] for i in range(last)]
    for i in range(1, last):
        if i in ordinary_set or min(ticks[i] - ticks[i-1], ticks[i+1] - ticks[i]) < 2:
            continue
        before, after = adjacent_local[i-1:i+1]
        if min(before, after) >= 28.0 and quiet(i-1, i+1):
            bursts.append((min(before, after), i))
    for _, i in sorted(bursts, reverse=True)[:max(1, round(boundaries_us[-1] / 500000))]:
        start, stop = ticks[i:i+2]
        if start in protected or stop >= starts[-2] or any(start < t < stop for t in timeline):
            continue
        revised = sorted(set(timeline) | {start, stop, total})
        if any(b-a < 2 for a,b in zip(revised,revised[1:])):
            continue
        timeline[start] = i
        timeline.setdefault(stop, i+1)
        protected.update((start, stop))

    ordered = sorted(timeline)
    kept = [0]
    for pos, t in enumerate(ordered[1:], 1):
        # Compare against both the last retained pose and the following pose;
        # in particular, do not eat the quiet frame immediately before motion.
        next_t = ordered[pos+1] if pos+1 < len(ordered) else ordered[-1]
        if (t not in protected and next_t - kept[-1] <= 19
                and quiet(timeline[kept[-1]], timeline[t]) and quiet(timeline[t], timeline[next_t])):
            continue
        kept.append(t)
    duration_ms = [(b-a) * 10 for a,b in zip(kept, kept[1:] + [total])]
    indices = [timeline[t] for t in kept]
    if any(a >= b for a,b in zip(indices,indices[1:])):
        return ordinary, holds
    return indices, duration_ms


def _quantize_frames(frames,boundaries,width,colors,fps,*,cadence='uniform',palette_thumb=96):
    if cadence not in ('uniform','adaptive') or (cadence=='adaptive' and fps is None):
        raise ValueError('Invalid GIF cadence profile')
    indices,durations=(adaptive_schedule(frames,boundaries,fps) if cadence=='adaptive'
                       else frame_schedule(boundaries,fps))
    size=(min(width,frames[0].width),round(frames[0].height*min(width,frames[0].width)/frames[0].width))
    resized=[frames[i].copy() if frames[i].size==size else frames[i].resize(size,Image.Resampling.LANCZOS) for i in indices]
    ts=max(64,int(palette_thumb))
    thumbs=[]
    for frame in resized:
        thumb=frame.copy();thumb.thumbnail((ts,ts));thumbs.append(thumb)
    palette_image=Image.new('RGB',(ts*8,ts*((len(thumbs)+7)//8)))
    for i,thumb in enumerate(thumbs):palette_image.paste(thumb,(i%8*ts,i//8*ts))
    palette=palette_image.quantize(colors=colors,method=Image.Quantize.MEDIANCUT)
    quantized=[frame.quantize(palette=palette,dither=Image.Dither.NONE) for frame in resized]
    return indices,durations,size,palette,quantized


def _patch_gif_durations(gif_bytes,durations_ms):
    b=bytearray(gif_bytes)
    if b[:6] not in (b'GIF87a',b'GIF89a'):
        raise ValueError('Not a valid GIF header')
    pos=6;packed=b[pos+4];pos+=7
    if packed&0x80:
        pos+=3*(1<<((packed&0x07)+1))
    gce_offsets=[]
    n=len(b)
    while pos<n:
        blk=b[pos]
        if blk==0x3B:
            break
        if blk==0x21:
            label=b[pos+1];pos+=2
            if label==0xF9:
                if b[pos]!=4:
                    raise ValueError('Unexpected GIF GCE block size')
                gce_offsets.append(pos+2)
                pos+=6
            else:
                while b[pos]!=0:
                    pos+=1+b[pos]
                pos+=1
        elif blk==0x2C:
            ipacked=b[pos+9];pos+=10
            if ipacked&0x80:
                pos+=3*(1<<((ipacked&0x07)+1))
            pos+=1
            while b[pos]!=0:
                pos+=1+b[pos]
            pos+=1
        else:
            raise ValueError(f'Unexpected GIF block 0x{blk:02x} at {pos}')
    if len(gce_offsets)!=len(durations_ms):
        raise ValueError(f'FFmpeg GIF frame count {len(gce_offsets)} != expected {len(durations_ms)}')
    for off,d_ms in zip(gce_offsets,durations_ms):
        struct.pack_into('<H',b,off,max(1,round(d_ms/10)))
    return bytes(b)


def _encode_ffmpeg_gif_bytes(resized,durations,colors,*,bayer_scale=4):
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg:
        return None
    with tempfile.TemporaryDirectory() as td:
        td_p=Path(td)
        for i,im in enumerate(resized):
            im.save(td_p/f'f{i:04d}.bmp',format='BMP')
        pal_p=td_p/'pal.png'
        out_p=td_p/'out.gif'
        vf_pal=f'palettegen=max_colors={int(colors)}:stats_mode=diff'
        vf_use=f'[0:v][1:v]paletteuse=dither=bayer:bayer_scale={int(bayer_scale)}:diff_mode=rectangle'
        try:
            subprocess.run([ffmpeg,'-y','-v','error','-framerate','15','-i',str(td_p/'f%04d.bmp'),
                            '-vf',vf_pal,str(pal_p)],check=True)
            subprocess.run([ffmpeg,'-y','-v','error','-framerate','15','-i',str(td_p/'f%04d.bmp'),
                            '-i',str(pal_p),'-lavfi',vf_use,'-loop','0',str(out_p)],check=True)
            return _patch_gif_durations(out_p.read_bytes(),durations)
        except Exception:
            return None


def measure_profile_bytes(frames,boundaries,width,colors,fps,*,cadence='adaptive',palette_thumb=160,encoder='pillow',bayer_scale=4):
    if encoder=='ffmpeg':
        if cadence not in ('uniform','adaptive') or (cadence=='adaptive' and fps is None):
            raise ValueError('Invalid GIF cadence profile')
        indices,durations=(adaptive_schedule(frames,boundaries,fps) if cadence=='adaptive'
                           else frame_schedule(boundaries,fps))
        size=(min(width,frames[0].width),round(frames[0].height*min(width,frames[0].width)/frames[0].width))
        resized=[frames[i].copy() if frames[i].size==size else frames[i].resize(size,Image.Resampling.LANCZOS) for i in indices]
        raw=_encode_ffmpeg_gif_bytes(resized,durations,colors,bayer_scale=bayer_scale)
        if raw is not None:
            return dict(bytes=len(raw),width=size[0],height=size[1],colors=colors,fps=fps,frames_selected=len(indices),encoder='ffmpeg')
    indices,durations,size,palette,quantized=_quantize_frames(
        frames,boundaries,width,colors,fps,cadence=cadence,palette_thumb=palette_thumb)
    buf=io.BytesIO()
    quantized[0].save(buf,format='GIF',save_all=True,append_images=quantized[1:],duration=durations,
                      loop=0,disposal=1,optimize=True,palette=palette.getpalette())
    return dict(bytes=buf.tell(),width=size[0],height=size[1],colors=colors,fps=fps,frames_selected=len(indices),encoder='pillow')


def export_profile(frames,boundaries,path,width,colors,fps,*,cadence='uniform',palette_thumb=96,encoder='pillow',bayer_scale=4):
    if path.exists():raise FileExistsError('Preserve previous export')
    used_encoder='pillow'
    if encoder=='ffmpeg':
        if cadence not in ('uniform','adaptive') or (cadence=='adaptive' and fps is None):
            raise ValueError('Invalid GIF cadence profile')
        indices,durations=(adaptive_schedule(frames,boundaries,fps) if cadence=='adaptive'
                           else frame_schedule(boundaries,fps))
        size=(min(width,frames[0].width),round(frames[0].height*min(width,frames[0].width)/frames[0].width))
        resized=[frames[i].copy() if frames[i].size==size else frames[i].resize(size,Image.Resampling.LANCZOS) for i in indices]
        raw=_encode_ffmpeg_gif_bytes(resized,durations,colors,bayer_scale=bayer_scale)
        if raw is not None:
            path.write_bytes(raw)
            used_encoder='ffmpeg'
    if used_encoder=='pillow':
        indices,durations,size,palette,quantized=_quantize_frames(
            frames,boundaries,width,colors,fps,cadence=cadence,palette_thumb=palette_thumb)
        quantized[0].save(path,save_all=True,append_images=quantized[1:],duration=durations,
                          loop=0,disposal=1,optimize=True,palette=palette.getpalette())
    with Image.open(path) as image:
        decoded=[f.convert('RGB').copy() for f in ImageSequence.Iterator(image)]
        actual_duration=sum(f.info['duration'] for f in ImageSequence.Iterator(image))
    if actual_duration!=sum(durations):raise RuntimeError('Export changed playback duration')
    # Visual comparison contains actual decoded output, not input thumbnails.
    chosen=sorted({0,len(decoded)//4,len(decoded)//2,len(decoded)*3//4,len(decoded)-1})
    panel=Image.new('RGB',(240*len(chosen),260),'#151515');draw=ImageDraw.Draw(panel)
    for i,index in enumerate(chosen):
        thumb=decoded[index].copy();thumb.thumbnail((235,230));panel.paste(thumb,(i*240,22));draw.text((i*240+3,3),f'output frame {index}',fill='white')
    panel.save(path.with_suffix('.jpg'))
    pal_desc=(f'ffmpeg palettegen(stats_mode=diff) + bayer(scale={bayer_scale}), diff_mode=rectangle'
              if used_encoder=='ffmpeg' else 'global shared palette, no dithering')
    return dict(file=str(path.resolve()),bytes=path.stat().st_size,width=size[0],height=size[1],colors=colors,
        source_frame_indices=indices,frames_selected=len(indices),decoded_frames=len(decoded),
        native_frame_retention=fps is None,duration_ms=actual_duration,requested_fps=fps,cadence=cadence,
        palette=pal_desc,encoder=used_encoder,delta_optimization=True,content_speed=1.)

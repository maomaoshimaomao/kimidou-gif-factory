"""Native-time longer previews; retain resized crops, not whole HD frame arrays."""
from bisect import bisect_left, bisect_right
from pathlib import Path
from fractions import Fraction
import json,math,sys
import av,cv2
from PIL import Image
BASE=Path(__file__).resolve().parent
from compact_gif import (
    adaptive_schedule,
    compute_adaptive_signatures,
    encode_selected_gif_bytes,
    export_profile,
    measure_profile_bytes,
)

class _IndexMismatch(Exception):
    pass


def _seek_frames(container, stream, times, start, end):
    """Align decoded frames to their absolute index, beginning at the preceding keyframe."""
    first = bisect_right(times, start) - 1
    if (first < 0 or (stream.frames and stream.frames != len(times))
            or (stream.start_time is not None and float(stream.start_time * stream.time_base) != times[0])):
        raise _IndexMismatch
    container.seek(math.floor(times[first] / float(stream.time_base)),
                   stream=stream, backward=True, any_frame=False)
    index = None
    for frame in container.decode(stream):
        if frame.pts is None or frame.is_corrupt:
            raise _IndexMismatch
        t = float(frame.pts * frame.time_base)
        if index is None:
            index = bisect_left(times, t)
            if index > first:
                raise _IndexMismatch
        if index >= len(times) or times[index] != t:
            raise _IndexMismatch
        if index >= first:
            yield index, frame, t
        if t >= end - 1e-9:
            return
        index += 1
    if index != len(times):
        raise _IndexMismatch


def indexed_frames(source, times, start, end):
    """Read real native frames with absolute indices; include a boundary frame for trimming.

    Supply ordered presentation seconds decoded from this source, or None for a
    sequential scan. When seeking, include the frame at or immediately before
    start and the first frame at or after end when present. A sequential fallback
    can begin earlier, so callers should always filter by the returned time.
    """
    first_emitted = last_emitted = None
    if times is not None and len(times):
        try:
            with av.open(str(source)) as container:
                stream = container.streams.video[0]
                stream.codec_context.thread_count = 2
                for index, frame, t in _seek_frames(container, stream, times, start, end):
                    if first_emitted is None:
                        first_emitted = index
                    last_emitted = index
                    yield index, frame, t
            return
        except (_IndexMismatch, av.FFmpegError):
            # Resume without emitting the same frames twice. Check the prefix
            # already handed to the caller against the sequential source.
            pass
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        index = -1
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is None or frame.is_corrupt:
                raise ValueError('Corrupt native frame or missing actual PTS')
            t = float(frame.pts * frame.time_base)
            if last_emitted is not None and index <= last_emitted:
                if index >= first_emitted and t != times[index]:
                    raise ValueError('Source changed since native frame indexing')
                continue
            yield index, frame, t
            if t >= end - 1e-9:
                return
        if last_emitted is not None and index < last_emitted:
            raise ValueError('Source ended before its already decoded interval')


def prepare_clip(source,start,end,crop,max_width=480,*,native_timestamps=None):
    if not all(isinstance(t,(int,float)) and math.isfinite(t) for t in [start,end]) or not 0<=start<end:raise ValueError('Ordered finite source interval required')
    records=[];images=[];previous=None
    with av.open(str(source)) as container:
        stream=container.streams.video[0];size=(stream.width,stream.height)
    x1,y1,x2,y2=crop
    if any(type(v) is not int for v in crop) or not 0<=x1<x2<=size[0] or not 0<=y1<y2<=size[1]:raise ValueError('Fixed integer crop inside source required')
    scale=min(1,max_width/(x2-x1));target=(max(2,int((x2-x1)*scale)//2*2),max(2,int((y2-y1)*scale)//2*2))
    def retain(item,next_time):
        index,frame,t=item;left=max(start,t);right=min(end,next_time)
        if right<=left+1e-9:return
        rgb=frame.to_ndarray(format='rgb24')[y1:y2,x1:x2]
        images.append(Image.fromarray(cv2.resize(rgb,target,interpolation=cv2.INTER_AREA)))
        records.append(dict(source_frame_index=index,source_pts=int(frame.pts),source_time_base=str(frame.time_base),source_time=t,
            local_pts_us=round((left-start)*1e6),display_end_us=round((right-start)*1e6)))
    for index,frame,t in indexed_frames(source,native_timestamps,start,end):
        if previous is not None:
            if t<=previous[2]:raise ValueError('Native times must increase')
            if t>start and previous[2]<end:retain(previous,t)
        elif t>start+1e-9:raise ValueError('Requested start precedes first available frame')
        if t>=end-1e-9:break
        previous=index,frame,t
    else:
        if previous is not None:
            duration=float(previous[1].duration*previous[1].time_base) if previous[1].duration else 0
            if duration<=0 or end>previous[2]+duration+1e-9:raise ValueError('End exceeds established source display time')
            retain(previous,previous[2]+duration)
    if len(images)<2:raise ValueError('At least two actual display frames required')
    return records,images,size

def _decode_native_crops(source,start,end,crop,*,native_timestamps=None):
    if not all(isinstance(t,(int,float)) and math.isfinite(t) for t in [start,end]) or not 0<=start<end:raise ValueError('Ordered finite source interval required')
    records=[];rgb_frames=[];previous=None
    with av.open(str(source)) as container:
        stream=container.streams.video[0];size=(stream.width,stream.height)
    x1,y1,x2,y2=crop
    if any(type(v) is not int for v in crop) or not 0<=x1<x2<=size[0] or not 0<=y1<y2<=size[1]:raise ValueError('Fixed integer crop inside source required')
    def retain(item,next_time):
        index,frame,t=item;left=max(start,t);right=min(end,next_time)
        if right<=left+1e-9:return
        rgb_frames.append(frame.to_ndarray(format='rgb24')[y1:y2,x1:x2].copy())
        records.append(dict(source_frame_index=index,source_pts=int(frame.pts),source_time_base=str(frame.time_base),source_time=t,
            local_pts_us=round((left-start)*1e6),display_end_us=round((right-start)*1e6)))
    for index,frame,t in indexed_frames(source,native_timestamps,start,end):
        if previous is not None:
            if t<=previous[2]:raise ValueError('Native times must increase')
            if t>start and previous[2]<end:retain(previous,t)
        elif t>start+1e-9:raise ValueError('Requested start precedes first available frame')
        if t>=end-1e-9:break
        previous=index,frame,t
    else:
        if previous is not None:
            duration=float(previous[1].duration*previous[1].time_base) if previous[1].duration else 0
            if duration<=0 or end>previous[2]+duration+1e-9:raise ValueError('End exceeds established source display time')
            retain(previous,previous[2]+duration)
    if len(rgb_frames)<2:raise ValueError('At least two actual display frames required')
    return records,rgb_frames,size


def _resize_like_prepare_clip(rgb_frames,raw_w,raw_h,max_width):
    scale=min(1,max_width/raw_w)
    target=(max(2,int(raw_w*scale)//2*2),max(2,int(raw_h*scale)//2*2))
    return [Image.fromarray(cv2.resize(rgb,target,interpolation=cv2.INTER_AREA)) for rgb in rgb_frames]


def export_cycle(source,start,end,crop,directory,*,gif_cadence='uniform',gif_width=360,gif_colors=192,native_timestamps=None,write_mp4_preview=True,gif_fps=15,palette_thumb=96,single_step_resize=False,encoder='pillow',bayer_scale=4):
    directory=Path(directory)
    if directory.exists():raise FileExistsError('Preserve previous versions; choose a new directory')
    clip_max_width=gif_width if (single_step_resize and not write_mp4_preview) else max(480,gif_width)
    rows,images,size=prepare_clip(source,start,end,crop,max_width=clip_max_width,native_timestamps=native_timestamps)
    boundaries=[r['local_pts_us'] for r in rows]+[round((end-start)*1e6)]
    durations={a:b-a for a,b in zip(boundaries,boundaries[1:])}
    if min(durations.values())<=0:raise ValueError('Positive native presentation duration required')
    directory.mkdir(parents=True);path=directory/'preview.mp4';tb=Fraction(1,1000000)
    if write_mp4_preview:
        with av.open(str(path),'w',options={'movflags':'+faststart','video_track_timescale':'1000000'}) as container:
            stream=container.add_stream('libx264',rate=Fraction(len(images)*1000000,boundaries[-1]));stream.width,stream.height=images[0].size
            stream.pix_fmt='yuv420p';stream.time_base=tb;stream.codec_context.time_base=tb;stream.codec_context.max_b_frames=0
            stream.options={'crf':'20','preset':'fast','tune':'zerolatency','bf':'0','threads':'2'}
            def mux(packet):
                key=round(packet.pts*packet.time_base*1e6)
                if key not in durations:raise RuntimeError('Encoder changed native timeline')
                packet.duration=round(Fraction(durations[key],1000000)/packet.time_base);container.mux(packet)
            for row,image in zip(rows,images):
                frame=av.VideoFrame.from_image(image);frame.pts=row['local_pts_us'];frame.time_base=tb
                for packet in stream.encode(frame):mux(packet)
            for packet in stream.encode():mux(packet)
        with av.open(str(path)) as container:
            actual=[];last_end=None
            for frame in container.decode(video=0):actual.append(round(frame.pts*frame.time_base*1e6));last_end=round((frame.pts+frame.duration)*frame.time_base*1e6)
        if actual!=boundaries[:-1] or last_end!=boundaries[-1]:raise RuntimeError('Preview presentation times changed')
    gif=export_profile(images,boundaries,directory/'clip.gif',gif_width,gif_colors,gif_fps,cadence=gif_cadence,palette_thumb=palette_thumb,encoder=encoder,bayer_scale=bayer_scale)
    result=dict(source=str(source),start=start,end=end,crop=crop,source_size=list(size),native_frames=len(rows),duration_seconds=end-start,
        source_frames=rows,preview_file=str(path.resolve()) if write_mp4_preview else None,preview_size=list(images[0].size),gif=gif,
        content_speed=1,source_frames_interpolated=False,concatenated_segments=1,source_end_exclusive=True)
    (directory/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(directory.name,'native_frames',len(rows),'seconds',round(end-start,4),'GIF_bytes',gif['bytes'],file=sys.stderr,flush=True)
    return result


def _write_prebuilt_cycle(source,start,end,crop,directory,rows,size,boundaries,prebuilt,*,gif_colors,gif_fps,bayer_scale,sweet_spot=None):
    directory=Path(directory)
    if directory.exists():raise FileExistsError('Preserve previous versions; choose a new directory')
    directory.mkdir(parents=True)
    gif=export_profile(None,boundaries,directory/'clip.gif',prebuilt['width'],gif_colors,gif_fps,
                       cadence='adaptive',encoder=prebuilt['encoder'],bayer_scale=bayer_scale,prebuilt=prebuilt)
    result=dict(source=str(source),start=start,end=end,crop=crop,source_size=list(size),native_frames=len(rows),duration_seconds=end-start,
        source_frames=rows,preview_file=None,preview_size=[prebuilt['width'],prebuilt['height']],gif=gif,
        content_speed=1,source_frames_interpolated=False,concatenated_segments=1,source_end_exclusive=True)
    if sweet_spot is not None:
        result['sweet_spot']=sweet_spot
    (directory/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(directory.name,'native_frames',len(rows),'seconds',round(end-start,4),'GIF_bytes',gif['bytes'],file=sys.stderr,flush=True)
    return result


def export_sweet_spot_cycle(source,start,end,crop,directory,*,native_timestamps=None,write_mp4_preview=False,
                            min_bytes=3*1024*1024,sweet_low=4*1024*1024,sweet_target=int(4.55*1024*1024),
                            sweet_high=5*1024*1024,hard_max=int(5.25*1024*1024),force_256_colors=False,
                            max_width_cap=540,max_pixel_area=320_000,max_fps_cap=18,
                            min_width_floor=0,min_fps_floor=15,encoder='pillow',bayer_scale=4):
    directory=Path(directory)
    if directory.exists():raise FileExistsError('Preserve previous versions; choose a new directory')
    x1,y1,x2,y2=crop
    raw_w,raw_h=x2-x1,y2-y1
    crop_w=max(2,raw_w//2*2)
    area_w=int(math.sqrt(max_pixel_area*raw_w/raw_h))//2*2 if raw_h>0 else crop_w
    eff_max_w=min(crop_w,max_width_cap,max(2,area_w))
    eff_max_w=max(2,eff_max_w//2*2)
    while eff_max_w>2 and raw_w>0:
        th=max(2,int(round(raw_h*eff_max_w/raw_w))//2*2)
        if eff_max_w*th<=max_pixel_area:
            break
        eff_max_w-=2
    eff_min_w=min(eff_max_w,max(2,int(min_width_floor)//2*2)) if min_width_floor else 0
    rows,rgb_frames,size=_decode_native_crops(source,start,end,crop,native_timestamps=native_timestamps)
    boundaries=[r['local_pts_us'] for r in rows]+[round((end-start)*1e6)]
    if min(b-a for a,b in zip(boundaries,boundaries[1:]))<=0:raise ValueError('Positive native presentation duration required')
    signatures=compute_adaptive_signatures(rgb_frames)
    schedule_cache={}
    measure_cache={}

    def schedule_for(fps):
        if fps not in schedule_cache:
            schedule_cache[fps]=adaptive_schedule(rgb_frames,boundaries,fps,signatures=signatures)
        return schedule_cache[fps]

    def eval_profile(w,colors,fps,palette_thumb):
        w_even=min(eff_max_w,max(2,int(w)//2*2))
        key=(w_even,colors,fps,palette_thumb,encoder,bayer_scale)
        if key not in measure_cache:
            indices,durations=schedule_for(fps)
            target_w=max(2,min(raw_w,w_even)//2*2)
            target_h=max(2,int(round(raw_h*target_w/raw_w))//2*2)
            target=(target_w,target_h)
            resized=[Image.fromarray(cv2.resize(rgb_frames[i],target,interpolation=cv2.INTER_AREA)) for i in indices]
            raw,used_enc=encode_selected_gif_bytes(
                resized,durations,colors,palette_thumb=palette_thumb,encoder=encoder,bayer_scale=bayer_scale)
            measure_cache[key]=dict(
                bytes=len(raw),width=target[0],height=target[1],colors=colors,fps=fps,
                frames_selected=len(indices),encoder=used_enc,
                raw_bytes=raw,indices=indices,durations=durations)
        return measure_cache[key]

    baseline_bytes=None
    if eff_min_w<=0:
        baseline=eval_profile(min(360,eff_max_w),192,15,96)
        baseline_bytes=baseline['bytes']
        if baseline['bytes']>=min_bytes:
            c_colors=256 if force_256_colors else 192
            c_thumb=160 if force_256_colors else 96
            ss_meta=dict(escalated=False,baseline_bytes=baseline_bytes,force_256_colors=bool(force_256_colors),
                         encoder=encoder,probes_run=len(measure_cache))
            if not write_mp4_preview:
                win=eval_profile(min(360,eff_max_w),c_colors,15,c_thumb)
                ss_meta['encoder']=win['encoder']
                ss_meta['probes_run']=len(measure_cache)
                return _write_prebuilt_cycle(source,start,end,crop,directory,rows,size,boundaries,win,
                                             gif_colors=c_colors,gif_fps=15,bayer_scale=bayer_scale,sweet_spot=ss_meta)
            result=export_cycle(source,start,end,crop,directory,gif_cadence='adaptive',gif_width=min(360,eff_max_w),gif_colors=c_colors,
                                native_timestamps=native_timestamps,write_mp4_preview=write_mp4_preview,
                                gif_fps=15,palette_thumb=c_thumb,single_step_resize=True,
                                encoder=encoder,bayer_scale=bayer_scale)
            ss_meta['encoder']=result['gif']['encoder']
            result['sweet_spot']=ss_meta
            (directory/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
            return result

    evaluated=[]
    def probe(w,fps):
        m=eval_profile(w,256,fps,160)
        entry=(m['width'],fps,m['bytes'])
        if entry not in evaluated:
            evaluated.append(entry)
        return m

    full_15=probe(eff_max_w,15)
    if full_15['bytes']>=sweet_low:
        if full_15['bytes']<=sweet_high:
            best_w,best_fps=full_15['width'],15
        else:
            # Resolution-first: estimate highest fps in [min_fps_floor, 14] that fits <= sweet_high
            chosen=None
            fps_floor=max(10,int(min_fps_floor))
            if fps_floor<15:
                f_est=max(fps_floor,min(14,math.floor(15.0*sweet_high/max(1,full_15['bytes']))))
                m_est=probe(eff_max_w,f_est)
                if m_est['bytes']<=sweet_high:
                    best_f=f_est
                    for f_up in range(f_est+1,15):
                        m_up=probe(eff_max_w,f_up)
                        if m_up['bytes']<=sweet_high:
                            best_f=f_up
                        else:
                            break
                    chosen=(m_est['width'],best_f)
                elif f_est>fps_floor:
                    # Step down directly to fps_floor; if that fits, check one step up if space exists
                    m_fl=probe(eff_max_w,fps_floor)
                    if m_fl['bytes']<=sweet_high:
                        best_f=fps_floor
                        for f_up in range(fps_floor+1,f_est):
                            m_up=probe(eff_max_w,f_up)
                            if m_up['bytes']<=sweet_high:
                                best_f=f_up
                            else:
                                break
                        chosen=(m_fl['width'],best_f)
            if chosen is not None:
                best_w,best_fps=chosen
            else:
                search_fps=max(10,min(15,int(min_fps_floor)))
                lo=eff_min_w if eff_min_w>0 else min(360,eff_max_w)
                hi=eff_max_w
                m_lo=probe(lo,search_fps)
                m_hi=probe(hi,search_fps)
                # Only search between lo and hi when lo is strictly below sweet_target < hi
                if m_lo['bytes']<sweet_target and hi-lo>=4:
                    b_lo,b_hi=m_lo['bytes'],m_hi['bytes']
                    for _ in range(4):
                        if hi-lo<4:break
                        if b_hi>b_lo and b_lo<sweet_target<b_hi:
                            ratio=(sweet_target-b_lo)/(b_hi-b_lo)
                            w_pred=int(math.sqrt(lo*lo+ratio*(hi*hi-lo*lo)))//2*2
                            mid=max(lo+2,min(hi-2,w_pred))
                        else:
                            mid=((lo+hi)//2)//2*2
                        if mid<=lo or mid>=hi:
                            mid=((lo+hi)//2)//2*2
                            if mid<=lo or mid>=hi:break
                        m=probe(mid,search_fps)
                        if sweet_low<=m['bytes']<=sweet_high and abs(m['bytes']-sweet_target)<=0.05*sweet_target:
                            break
                        if m['bytes']<sweet_target:
                            lo,b_lo=mid,m['bytes']
                        else:
                            hi,b_hi=mid,m['bytes']
                # Prefer candidates meeting eff_min_w floor if any fit within hard_max
                pool=([c for c in evaluated if c[0]>=eff_min_w] or evaluated) if eff_min_w>0 else evaluated
                in_band=[c for c in pool if sweet_low<=c[2]<=sweet_high]
                in_safe=[c for c in pool if min_bytes<=c[2]<=hard_max]
                under_cap=[c for c in pool if c[2]<=hard_max]
                if in_band:
                    best_w,best_fps,_=max(in_band,key=lambda c:(c[0],-abs(c[2]-sweet_target)))
                elif in_safe:
                    best_w,best_fps,_=max(in_safe,key=lambda c:(c[0],-abs(c[2]-sweet_target)))
                elif under_cap:
                    best_w,best_fps,_=max(under_cap,key=lambda c:(c[0],c[2]))
                else:
                    best_w,best_fps,_=min(pool,key=lambda c:c[2])
    else:
        native_fps=len(rows)/(end-start)
        fps_cap=max(15,min(max_fps_cap,round(native_fps)))
        cand_fps=[f for f in (16,18,20,22,24) if f<=fps_cap]
        if fps_cap>15 and fps_cap not in cand_fps:
            cand_fps.append(fps_cap)
            cand_fps.sort()
        for f in cand_fps:
            m=probe(eff_max_w,f)
            if m['bytes']>sweet_high:
                break
        in_band=[c for c in evaluated if sweet_low<=c[2]<=sweet_high]
        under_cap=[c for c in evaluated if c[2]<=hard_max]
        if in_band:
            best_w,best_fps,_=min(in_band,key=lambda c:abs(c[2]-sweet_target))
        elif all(c[2]<sweet_low for c in evaluated):
            best_w,best_fps,_=max(evaluated,key=lambda c:c[2])
        elif under_cap:
            best_w,best_fps,_=min(under_cap,key=lambda c:abs(c[2]-sweet_target))
        else:
            best_w,best_fps,_=min(evaluated,key=lambda c:abs(c[2]-sweet_target))

    ss_meta=dict(escalated=True,baseline_bytes=baseline_bytes,
                 chosen_width=best_w,chosen_colors=256,chosen_fps=best_fps,
                 eff_max_width=eff_max_w,eff_min_width=eff_min_w,
                 max_fps_cap=max_fps_cap,min_fps_floor=min_fps_floor,
                 encoder=encoder,bayer_scale=bayer_scale,probes_run=len(measure_cache))
    if not write_mp4_preview:
        win=eval_profile(best_w,256,best_fps,160)
        ss_meta['encoder']=win['encoder']
        ss_meta['probes_run']=len(measure_cache)
        return _write_prebuilt_cycle(source,start,end,crop,directory,rows,size,boundaries,win,
                                     gif_colors=256,gif_fps=best_fps,bayer_scale=bayer_scale,sweet_spot=ss_meta)
    result=export_cycle(source,start,end,crop,directory,gif_cadence='adaptive',gif_width=best_w,gif_colors=256,
                        native_timestamps=native_timestamps,write_mp4_preview=write_mp4_preview,
                        gif_fps=best_fps,palette_thumb=160,single_step_resize=True,
                        encoder=encoder,bayer_scale=bayer_scale)
    ss_meta['encoder']=result['gif']['encoder']
    result['sweet_spot']=ss_meta
    (directory/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    return result

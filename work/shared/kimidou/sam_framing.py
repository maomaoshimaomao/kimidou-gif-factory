"""One whole-interval rectangle from full-frame SAM mask measurements.

Input bounding boxes must be computed from every native binary mask, with right
and bottom exclusive. This measures returned masks; it cannot establish that a
model found every physical paw, tail or participant.
"""
from __future__ import annotations

import math


def _padded_envelope_crop(envelope, width, height, side_padding, vertical_padding,
                          min_vertical_ratio):
    if envelope is None:return [0,0,width,height]
    left,top,right,bottom=envelope
    px=max(2,(right-left)*side_padding);py=max(2,(bottom-top)*vertical_padding)
    crop=[max(0,math.floor(left-px)),max(0,math.floor(top-py)),
          min(width,math.ceil(right+px)),min(height,math.ceil(bottom+py))]
    required_h=min(height,math.ceil((crop[2]-crop[0])*min_vertical_ratio))
    if crop[3]-crop[1]<required_h:
        top=max(0,min(height-required_h,math.floor((crop[1]+crop[3]-required_h)/2)))
        crop[1]=top;crop[3]=top+required_h
    return crop


def plan_mask_framing(rows, width, height, required_ids=None, side_padding=.08,
                      vertical_padding=.12, min_vertical_ratio=.60):
    """Return a fixed pixel rectangle, envelope, gap and source-edge evidence.

    Each row has frame_index and masks=[{object_id,bbox:[x1,y1,x2,y2]}].
    Missing expected objects in any observed frame retain the entire source.
    An empty mask must be represented by an omitted object, never a zero box.
    """
    if width <= 0 or height <= 0:
        raise ValueError('Positive source dimensions required')
    if not 0 <= side_padding <= .5 or not 0 <= vertical_padding <= .5:
        raise ValueError('Padding outside [0,.5]')
    rows=list(rows)
    expected=set(required_ids or (m['object_id'] for r in rows for m in r.get('masks',[])))
    missing=[]; boxes=[]; edges=set()
    for row in rows:
        present=set()
        for mask in row.get('masks',[]):
            b=list(mask['bbox'])
            if len(b)!=4 or not all(math.isfinite(v) for v in b) or not (0<=b[0]<b[2]<=width and 0<=b[1]<b[3]<=height):
                raise ValueError('Mask boxes must be ordered exclusive pixel bounds inside source')
            present.add(mask['object_id']);boxes.append(b)
            for contact,touch in [('left',b[0]==0),('top',b[1]==0),('right',b[2]==width),('bottom',b[3]==height)]:
                if touch: edges.add(contact)
        if expected-present:
            missing.append(dict(frame_index=row['frame_index'],object_ids=sorted(expected-present)))
    envelope=None
    if boxes:
        envelope=[min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)]
    crop=_padded_envelope_crop(envelope,width,height,side_padding,vertical_padding,min_vertical_ratio)
    proposal_crop=crop.copy()
    safe_crop=crop.copy() if not missing else [0,0,width,height]
    return dict(schema='sam2-mask-fixed-envelope-v1',crop=safe_crop,
                proposal_crop=proposal_crop,safe_crop=safe_crop,envelope=envelope,
                status='mask_envelope_measured' if envelope and not missing else 'unknown_missing_masks',
                frame_count=len(rows),object_ids=sorted(expected),missing=missing,
                padding=dict(side=side_padding,vertical=vertical_padding,min_vertical_ratio=min_vertical_ratio),
                source_edge_contacts=sorted(edges),possible_source_clipping=bool(edges),
                physical_completeness='unverified',fixed_for_whole_interval=True)


def guard_crop_with_detections(plan, rows, width, height):
    """Retain every supplied native cat/dog detection as well as SAM masks.

    Normalized detector boxes remain detector evidence, never invented masks or
    new SAM object IDs. This covers a later detected participant even when it
    never co-occurs with the prompt-frame participants. Body parts missed by
    both detectors still require visual review. The original plan is unchanged.
    """
    from copy import deepcopy
    if width<=0 or height<=0:raise ValueError('Positive source dimensions required')
    result=deepcopy(plan)
    original_proposal=list(plan.get('proposal_crop',plan.get('crop',[0,0,width,height])))
    sam_envelope=plan.get('envelope')
    extents=[] if sam_envelope is None else [list(sam_envelope)]
    observations=[];audit=[]
    for index,row in enumerate(rows):
        frame=dict(source_frame_index=row.get('source_frame_index',row.get('frame_index',index)),
                   time=row.get('time'),animal_boxes=[])
        for box in row.get('boxes',[]):
            label=box.get('class_name','cat')
            if label not in ('cat','dog'):continue
            try:
                bounds=[float(box[key]) for key in ('x1','y1','x2','y2')]
                if not all(math.isfinite(v) for v in bounds) or not (0<=bounds[0]<bounds[2]<=1 and 0<=bounds[1]<bounds[3]<=1):
                    raise ValueError('Normalized ordered source box required')
                if 'confidence' in box and (not math.isfinite(float(box['confidence'])) or not 0<=float(box['confidence'])<=1):
                    raise ValueError('Finite confidence inside [0,1] required')
            except (KeyError,ValueError,TypeError) as error:
                raise ValueError(f"Invalid native animal detection at frame {frame['source_frame_index']}: {error}") from error
            pixels=[bounds[0]*width,bounds[1]*height,bounds[2]*width,bounds[3]*height]
            observed=dict(class_name=label,pixel_bbox=pixels)
            if 'confidence' in box:observed['confidence']=float(box['confidence'])
            frame['animal_boxes'].append(observed);observations.append(observed);extents.append(pixels)
        audit.append(frame)
    envelope=None if not extents else [min(b[0] for b in extents),min(b[1] for b in extents),
                                      max(b[2] for b in extents),max(b[3] for b in extents)]
    padding=plan.get('padding',dict(side=.08,vertical=.12,min_vertical_ratio=.60))
    proposal=_padded_envelope_crop(envelope,width,height,padding['side'],padding['vertical'],padding['min_vertical_ratio'])
    missing_sam=not sam_envelope or bool(plan.get('missing')) or plan.get('status')=='unknown_missing_masks'
    safe=[0,0,width,height] if missing_sam else proposal.copy()
    reasons=[]

    def inside(box,crop):
        return crop[0]<=box[0] and crop[1]<=box[1] and crop[2]>=box[2] and crop[3]>=box[3]

    for observation in observations:
        observation['inside_original_sam_proposal']=inside(observation['pixel_bbox'],original_proposal)
        observation['inside_safe_crop']=inside(observation['pixel_bbox'],safe)
    outside_original=sum(not observation['inside_original_sam_proposal'] for observation in observations)
    outside_safe=sum(not observation['inside_safe_crop'] for observation in observations)
    if outside_original:reasons.append('native_animal_box_outside_sam_proposal')
    if observations and envelope!=sam_envelope:reasons.append('native_detection_union_extends_sam_envelope')
    if missing_sam:reasons.append('missing_sam_masks_keep_full_source_safe_crop')
    if not observations:reasons.append('no_native_animal_detections')
    result.update(schema='sam2-native-detection-guard-v1',sam_proposal_crop=original_proposal,
                  sam_safe_crop=list(plan.get('safe_crop',original_proposal)),sam_envelope=deepcopy(sam_envelope),
                  combined_envelope=envelope,proposal_crop=proposal,safe_crop=safe,crop=safe.copy(),
                  expansion_reasons=reasons,padding=deepcopy(padding),
                  physical_completeness='unverified',
                  native_detection_coverage=dict(scope='supplied_native_cat_dog_box_extents',
                      native_frame_count=len(audit),animal_detection_count=len(observations),
                      frames_with_animal_detections=sum(bool(frame['animal_boxes']) for frame in audit),
                      outside_original_proposal_count=outside_original,outside_safe_crop_count=outside_safe,
                      every_observed_animal_box_retained=outside_safe==0,frames=audit))
    return result


def segment_video_interval(info, start, end, initial_boxes_normalized, weights,
                           output_dir, device='cuda', *, prompt_time=None,
                           sam2_source_dir=None,
                           sam2_config='configs/sam2.1/sam2.1_hiera_s.yaml',
                           prompt_provenance=None):
    """Run actual SAM on any native-source interval using automatic box prompts.

    ``info`` is MediaInfo, a dict with path, or a source Path. Boxes are normalized
    x1/y1/x2/y2 dicts, optionally with integer object_id. They must describe the
    native frame at prompt_time, or the interval's first decoded frame if omitted.
    The caller supplies its automatic detector provenance. No candidate selection,
    scene timing, action label, manual box, or hard ROI is generated here.

    Requires the official SAM2 Python package, or an explicit inspected source
    checkout. The official optional CUDA connected-components extension is not
    required. Every mask is persisted compactly at original source resolution.
    Model imports and CUDA initialization happen only after argument validation.
    """
    from pathlib import Path
    import contextlib
    import gc
    import json
    import sys
    import tempfile
    import time
    import zipfile

    if not (math.isfinite(start) and math.isfinite(end) and 0<=start<end):
        raise ValueError('Ordered nonnegative interval required')
    boxes=list(initial_boxes_normalized)
    if not boxes:
        raise ValueError('At least one automatic source-frame box is required')
    ids=[]
    for index,box in enumerate(boxes,1):
        bounds=[float(box[k]) for k in ('x1','y1','x2','y2')]
        if not all(math.isfinite(v) for v in bounds) or not (0<=bounds[0]<bounds[2]<=1 and 0<=bounds[1]<bounds[3]<=1):
            raise ValueError('Normalized ordered source boxes required')
        object_id=box.get('object_id',index)
        if not isinstance(object_id,int) or object_id in ids:
            raise ValueError('Unique integer object IDs required')
        ids.append(object_id)
    if device not in ('cpu','cuda'):
        raise ValueError('Device must be cpu or cuda')
    if prompt_time is not None and not start<=prompt_time<=end:
        raise ValueError('Prompt time must lie inside requested source interval')
    path=Path(info.get('path') if isinstance(info,dict) else getattr(info,'path',info))
    weights=Path(weights)
    if not path.is_file():raise FileNotFoundError(path)
    if not weights.is_file():raise FileNotFoundError(weights)
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    evidence_path=output_dir/'sam_evidence.json'
    archive_path=output_dir/'sam_native_masks.zip'
    if evidence_path.exists() or archive_path.exists():
        raise FileExistsError('SAM output exists; choose a fresh output directory')
    source_dir=Path(sam2_source_dir).resolve() if sam2_source_dir else None
    if source_dir:
        if not (source_dir/'sam2/build_sam.py').is_file():
            raise ValueError('Expected official source checkout containing sam2/build_sam.py')
        sys.path.insert(0,str(source_dir))
    import av
    import numpy as np
    import torch
    import sam2
    import sam2.sam2_video_predictor as video_module
    from sam2.build_sam import build_sam2_video_predictor
    from sam2.utils.misc import _load_img_as_tensor
    if source_dir and not Path(sam2.__file__).resolve().is_relative_to(source_dir):
        raise RuntimeError('A different SAM2 source is already imported in this process')
    timer=time.perf_counter();model=None;state=None
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    native=[];packed={};rows=[]
    try:
        with tempfile.TemporaryDirectory(prefix='sam_native_',dir=output_dir) as temporary:
            temp=Path(temporary)
            with av.open(str(path)) as container:
                video=container.streams.video[0]
                for source_index,frame in enumerate(container.decode(video)):
                    if frame.pts is None:raise ValueError('Source frame has no native PTS')
                    pts=float(frame.pts*frame.time_base)
                    if pts<start:continue
                    if pts>end:break
                    image=frame.to_image().convert('RGB')
                    image.save(temp/f'{len(native):06d}.jpg',quality=95)
                    native.append(dict(source_frame_index=source_index,time=pts,pts=frame.pts,time_base=str(frame.time_base)))
            if not native:raise ValueError('No native presentation frames in interval')
            width,height=image.size
            prompt_index=0 if prompt_time is None else min(range(len(native)),key=lambda i:abs(native[i]['time']-prompt_time))

            class BoundedOfficialFrames:
                def __init__(self):self.cache={}
                def __len__(self):return len(native)
                def __getitem__(self,index):
                    if index not in self.cache:
                        tensor,_,_=_load_img_as_tensor(str(temp/f'{index:06d}.jpg'),1024)
                        tensor=tensor.float()
                        tensor-=torch.tensor((.485,.456,.406))[:,None,None]
                        tensor/=torch.tensor((.229,.224,.225))[:,None,None]
                        if len(self.cache)>=2:self.cache.pop(next(iter(self.cache)))
                        self.cache[index]=tensor
                    return self.cache[index]

            model=build_sam2_video_predictor(sam2_config,str(weights),device=device,
                apply_postprocessing=False,hydra_overrides_extra=[
                    '++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true',
                    '++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05',
                    '++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98',
                    '++model.binarize_mask_from_pts_for_mem_enc=true',
                    '++model.fill_hole_area=0'])
            if model.image_size!=1024 or model.fill_hole_area!=0:
                raise ValueError('This bounded input adapter expects official 1024-pixel configuration and no hole extension')
            autocast=torch.autocast('cuda',dtype=torch.bfloat16) if device=='cuda' else contextlib.nullcontext()
            with torch.inference_mode(),autocast:
                original_loader=video_module.load_video_frames
                video_module.load_video_frames=lambda **kwargs:(BoundedOfficialFrames(),height,width)
                try:
                    state=model.init_state(str(temp),offload_video_to_cpu=True,offload_state_to_cpu=False)
                finally:
                    video_module.load_video_frames=original_loader
                for object_id,box in zip(ids,boxes):
                    xy=np.array([box['x1']*width,box['y1']*height,box['x2']*width,box['y2']*height],dtype=np.float32)
                    model.add_new_points_or_box(state,frame_idx=prompt_index,obj_id=object_id,box=xy)
                for reverse in (False,True):
                    for index,object_ids,logits in model.propagate_in_video(state,start_frame_idx=prompt_index,reverse=reverse):
                        binary=(logits[:,0]>0).cpu().numpy()
                        packed[index]=(list(object_ids),np.packbits(binary,axis=None))
                if set(packed)!=set(range(len(native))):
                    raise RuntimeError('SAM propagation did not return every native frame')
                with zipfile.ZipFile(archive_path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
                    for index in range(len(native)):
                        object_ids,bits=packed[index]
                        binary=np.unpackbits(bits,count=len(object_ids)*width*height).reshape(len(object_ids),height,width).astype(bool)
                        masks=[]
                        for object_id,mask in zip(object_ids,binary):
                            ys,xs=np.where(mask)
                            if len(xs):masks.append(dict(object_id=int(object_id),bbox=[int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1],pixels=int(mask.sum())))
                        rows.append(dict(frame_index=index,**native[index],masks=masks))
                        archive.writestr(f'{index:06d}.bits',bits.tobytes())
                result=dict(schema='sam2-native-interval-v1',source=str(path),start=start,end=end,
                    width=width,height=height,frames=rows,native_frame_count=len(native),
                    plan=plan_mask_framing(rows,width,height,required_ids=ids),
                    initial_boxes_normalized=boxes,prompt_time=native[prompt_index]['time'],
                    prompt_local_index=prompt_index,prompt_provenance=prompt_provenance,
                    weights=str(weights),sam2_config=sam2_config,sam2_source=str(Path(sam2.__file__).resolve()),
                    device=device,torch_version=torch.__version__,hard_roi_crop=False,
                    optional_cuda_connected_components=False,offload_video_to_cpu=True,offload_state_to_cpu=False,
                    input_loader='official eager JPEG transform; bounded two-frame float32 CPU cache',
                    mask_storage=dict(archive=str(archive_path),dtype='uint8 packed bits big endian',shape=[len(ids),height,width],object_ids=ids),
                    elapsed_seconds=time.perf_counter()-timer,
                    cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,
                    cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved() if device=='cuda' else None,
                    visual_review='pending')
                evidence_path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
                return result
    finally:
        del model,state
        gc.collect()
        if device=='cuda':torch.cuda.empty_cache()

"""Portable wrapper around the archived historical YOLO11 extractor; never run on import.

Requires approved original frames. Re-estimating on the supplied blurred videos
is a different experiment. This wrapper was CLI-checked, not used to regenerate
the supplied historical predictions. No training/fine-tuning is performed.
"""
import argparse
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-manifest',type=Path,required=True,help='Private CSV: original_video_name, source_video_path, participant_id, camera_view')
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.out.exists(): raise FileExistsError('Use a new output directory')
    expected='869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0'
    if hashlib.sha256(args.weights.read_bytes()).hexdigest()!=expected: raise ValueError('Weights differ from the historical run')
    import pandas as pd
    from ultralytics import YOLO
    path=Path(__file__).parent/'processing/historical_yolo_extractor.py'
    spec=importlib.util.spec_from_file_location('historical_extractor',path)
    legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
    legacy.OUT=args.out.resolve()
    rows=pd.read_csv(args.input_manifest)
    required={'original_video_name','source_video_path','participant_id','camera_view'}
    if not required.issubset(rows): raise ValueError('Input manifest is missing required columns')
    if rows.original_video_name.duplicated().any(): raise ValueError('Duplicate video IDs')
    for name in rows.original_video_name:
        if Path(str(name)).name!=str(name): raise ValueError('Video IDs must not contain path components')
    for sub in ('keypoints_yolo11','videos','qc_contact_sheets'): (legacy.OUT/sub).mkdir(parents=True,exist_ok=True)
    model=YOLO(str(args.weights.resolve()))
    for _,row in rows.iterrows(): legacy.process(model,row,SimpleNamespace(skip_video=True,overwrite=False))


if __name__=='__main__': main()

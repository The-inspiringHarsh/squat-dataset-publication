"""Verify file checksums, exact video/CSV matching, schema and paired roster codes."""
from pathlib import Path
from collections import defaultdict
import argparse
import csv
from fractions import Fraction
import hashlib
import json
import math
import shutil
import subprocess

JOINTS = ('nose','left_eye','right_eye','left_ear','right_ear','left_shoulder','right_shoulder',
          'left_elbow','right_elbow','left_wrist','right_wrist','left_hip','right_hip',
          'left_knee','right_knee','left_ankle','right_ankle')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as stream: return list(csv.DictReader(stream))


def verify(root, check_media=False, require_complete_keypoints=False):
    root=Path(root).resolve(); rows=read(root/'metadata/recordings.csv')
    def local(value):
        path=(root/value).resolve()
        if not path.is_relative_to(root): raise ValueError('Manifest path escapes dataset')
        return path
    seen=set(); views=defaultdict(set); csv_views=defaultdict(set); total_rows=0; media_checks=0
    for r in rows:
        if r['recording_id'] in seen: raise ValueError('Duplicate recording ID')
        seen.add(r['recording_id']); views[r['participant_id']].add(r['view'])
        video=local(r['video_path'])
        if not video.is_file(): raise ValueError(f'Missing video: {video}')
        if r['has_keypoints']=='1':
            csv_views[r['participant_id']].add(r['view'])
            table=read(local(r['csv_path']))
            required={'frame_number','timestamp_s'}|{f'{j}_{a}' for j in JOINTS for a in ('x','y','conf')}
            if not table or not required.issubset(table[0]): raise ValueError('Incomplete 17-keypoint schema')
            if len(table)!=int(r['frames']): raise ValueError('CSV/video frame-count mismatch')
            for i,point in enumerate(table):
                if float(point['frame_number'])!=i: raise ValueError('Invalid CSV frame index')
                t=float(point['timestamp_s'])
                if not math.isfinite(t) or abs(t-i/float(r['fps']))>.002: raise ValueError('CSV time mismatch')
            total_rows+=len(table)
        elif r['csv_path']: raise ValueError('Unavailable CSV must not have an invented path')
        if check_media:
            if not shutil.which('ffprobe'): raise RuntimeError('ffprobe is required for --check-media')
            info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(video)],text=True))
            streams=info['streams']; vs=[s for s in streams if s['codec_type']=='video']
            if len(vs)!=1 or any(s['codec_type']=='audio' for s in streams): raise ValueError('Unexpected streams/audio')
            v=vs[0]
            if (int(v['width']),int(v['height']),int(v['nb_frames']))!=(int(r['width']),int(r['height']),int(r['frames'])):
                raise ValueError('Packaged video geometry/frame-count mismatch')
            if abs(float(Fraction(v['avg_frame_rate']))-float(r['fps']))>.05:
                raise ValueError('Packaged video frame-rate mismatch')
            tags=[info.get('format',{}).get('tags',{})]+[s.get('tags',{}) for s in streams]
            if any(k.lower() in {'creation_time','timecode','location','artist','comment'} for d in tags for k in d):
                raise ValueError('Identifying container tag remains')
            media_checks+=1
    if not all(v=={'front','side'} for v in views.values()): raise ValueError('Unpaired video code in dataset')
    if require_complete_keypoints and (any(r['has_keypoints']!='1' for r in rows) or any(v!={'front','side'} for v in csv_views.values())):
        raise ValueError('Complete front/side keypoint pairs are required')
    checks=read(root/'checksums.csv')
    for r in checks:
        if sha(local(r['path']))!=r['sha256']: raise ValueError(f"Checksum mismatch: {r['path']}")
    return dict(verified=True,video_paired_roster_codes=len(views),videos=len(rows),keypoint_csvs=sum(r['has_keypoints']=='1' for r in rows),
                complete_csv_pairs=sum(v=={'front','side'} for v in csv_views.values()),csv_rows=total_rows,
                missing_csvs=[r['recording_id'] for r in rows if r['has_keypoints']!='1'],checksums_verified=len(checks),media_checks=media_checks)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dataset_root',type=Path);p.add_argument('--check-media',action='store_true')
    p.add_argument('--require-complete-keypoints',action='store_true')
    a=p.parse_args();print(json.dumps(verify(a.dataset_root,a.check_media,a.require_complete_keypoints),indent=2))

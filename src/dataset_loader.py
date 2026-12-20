"""Read the paired-squat draft using relative paths and the standard library."""
from pathlib import Path
import csv


def recordings(dataset_root):
    root = Path(dataset_root).resolve()
    with (root / 'metadata/recordings.csv').open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def keypoints(dataset_root, recording):
    if recording['has_keypoints'] != '1':
        raise FileNotFoundError(f"No keypoint table supplied for {recording['recording_id']}")
    root = Path(dataset_root).resolve()
    path = (root / recording['csv_path']).resolve()
    if not path.is_relative_to(root):
        raise ValueError('CSV path escapes dataset')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)

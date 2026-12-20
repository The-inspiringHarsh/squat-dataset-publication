# Paired squat dataset publication

Research code and documentation for the **36-pair front- and side-view squat dataset**. The accompanying dataset draft contains 72 video files and 72 matching YOLO11 Pose CSVs, with 29,784 frame rows in total. The pair count is based on the historical roster codes. The front and side recordings are separate bouts.

| Folder | Contents |
| --- | --- |
| [src](src/) | Dataset loader, file and frame verifier, and YOLO11 keypoint extraction |
| [docs](docs/) | Data dictionaries and processing workflow |
| [configs](configs/) | Inference settings for the two recorded runs |
| [data/raw](data/raw/) | 72 face-blurred MP4 files, split by view |
| [data/processed](data/processed/) | 72 matching YOLO11 CSVs, split by view |
| [metadata](metadata/) | Recording manifest for the paired files |
| [models](models/) | Historical model filename and provenance |
| [outputs](outputs/) | Aggregate package summary |

## Verify your dataset copy

The loader and verifier use the Python 3.10+ standard library. Media checks also require `ffprobe` on your PATH.

```sh
python src/verify_dataset.py . --require-complete-keypoints
python src/verify_dataset.py . --require-complete-keypoints --check-media
```

The verifier checks SHA-256 checksums, recording pairs, the 17-keypoint CSV schema, frame counts and timestamps. The media check additionally inspects the packaged streams and selected container tags. These checks describe file integrity and structure. The separate visual review of face-blurring coverage is pending.

```python
from src.dataset_loader import keypoints, recordings

root = "."
recording = recordings(root)[0]
first_frame = next(keypoints(root, recording))
print(first_frame["frame_number"], first_frame["left_knee_angle_deg"])
```

## Historical inference

The study used the pretrained YOLO11n Pose model on original RGB frames at 1920 × 1080 and 25 fps, retaining the person detection with the highest box confidence. Each row contains image-space coordinates and confidence for 17 COCO joints, plus the projected interior hip–knee–ankle angles. The angle calculation requires all three joint confidences to reach 0.50. The outputs are model estimates.

The original archive retained 68 previously generated CSVs. Four missing tables were generated from original frames in the supplementary run. The wrapper below uses the [archived extractor](src/processing/historical_yolo_extractor.py). The wrapper's command-line interface was checked. Reproduction of historical predictions requires the authorized original frames, the logged weights and a compatible environment.

```sh
python -m pip install -r requirements-inference.txt
python src/extract_keypoints.py --input-manifest originals.private.csv --weights yolo11n-pose.pt --out new_predictions
```

Use the [input manifest header](docs/input_manifest.template.csv) to prepare a local manifest. Inference on the face-blurred copies constitutes a separate run. See the [workflow](docs/workflow.md) for data layout and interpretation.

## Release status

This private GitHub repository stages the software, the 72 face-blurred recording copies and their per-frame keypoint tables. A public dataset DOI, approved access terms and software licence are pending. The [citation template](CITATION.cff.template) is ready for the confirmed author list and version citation.

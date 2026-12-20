# Squat recordings and keypoints

```text
data/
├── raw/
│   ├── front/person_XX_front.mp4
│   └── side/person_XX_side.mp4
└── processed/
    ├── front/person_XX_front.csv
    └── side/person_XX_side.csv
```

The `raw` folder contains the face-blurred, audio-free source copies for this repository. The CSVs are YOLO11 results generated from the original frames. Each view has 36 matching video–CSV pairs.

[The recording manifest](../metadata/recordings.csv) links each MP4 to its CSV. Both paths share the same filename stem and view. Participant IDs run from `person_01` through `person_36`. The [ID mapping](../metadata/participant_id_mapping.csv) links the previous roster codes to the current IDs. Keep both views of each participant in the same split for model evaluation.

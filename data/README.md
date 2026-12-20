# Companion data

The local package for this repository is named `zenodo_dataset` inside the 2026-12-12 publication draft. It contains one front and one side recording per roster code and a matching YOLO11 CSV per recording. Use the approved companion copy once access terms are finalized.

```text
zenodo_dataset/
├── data/person_XX/
│   ├── front/person_XX_front.mp4 and person_XX_front.csv
│   └── side/person_XX_side.mp4 and person_XX_side.csv
├── metadata/
│   ├── participants.csv
│   ├── recordings.csv
│   └── keypoint_data_dictionary.csv
└── checksums.csv
```

Point the repository's loader and verifier at the dataset root. The retained roster codes may have gaps. Keep both views of each code in the same split for model evaluation. The linkage was inherited from the organized source folders.

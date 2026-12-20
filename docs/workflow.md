# Recording and processing workflow

```mermaid
flowchart LR
    A["Original front and side squat recordings"] --> B["YOLO11 Pose on original frames"]
    A --> C["Face-blurred copies with audio removed"]
    B --> D["17 keypoints and projected knee angles"]
    C --> E["Match by participant ID, view and frame count"]
    D --> E
    E --> F["Verify the paired dataset package"]
```

- [Recording dictionary](recording_data_dictionary.csv) describes the manifest fields.
- [Participant ID mapping](../metadata/participant_id_mapping.csv) links the previous roster codes to the consecutive repository IDs.
- [Keypoint dictionary](keypoint_data_dictionary.csv) describes the frame-level table.
- [Inference settings](../configs/inference.json) identify the model and the archived run environments.

Coordinates are expressed in original-frame pixels, with the origin in the upper-left corner. In the front view, the projected hip–knee–ankle angle reflects apparent alignment. The side view supports studies of apparent flexion and depth. Each view shows a separate bout.

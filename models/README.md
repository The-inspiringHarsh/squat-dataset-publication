# YOLO11 pose model

The historical extraction used Ultralytics `yolo11n-pose.pt` with the COCO 17-keypoint layout. Bring a local copy of the exact authorized weights to run extraction. The wrapper verifies the file's SHA-256 before loading it.

Expected SHA-256: `869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0`.

See [the logged settings](../configs/inference.json) for model and inference parameters.

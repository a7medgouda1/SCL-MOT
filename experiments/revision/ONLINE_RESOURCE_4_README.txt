Online Resource 4
Data S14: complete systems (AdapTrack, ConfTrack) on halved MOT17 val-half scores, paired with SCL.
Data S15: post-hoc noisy-mode sensitivity on KITTI (mode boundary 0.4/0.6, tolerance cap 0.90/0.99).
Data S16: planned held-out evaluation on the DanceTrack validation split, with its exposure note.
Data S17: post-hoc window (5/20) and rescue-increment (0.0005/0.005) check on KITTI, run on one Google Colab VM (results in colab/result).
Data S18: ConfTrack on cubed MOT17 val-half scores on one Colab GPU, paired with stored ByteTrack records (results in colab/result).
Data S19: ConfTrack on halved MOT17 val-half scores with its four confidence thresholds multiplied by 0.5 (oracle retune), MPS FP32, paired with SCL.
Data S20: DanceTrack val with YOLOv8n and RT-DETR-L detections (computed on one Colab A100, colab/result) at original scores; tracking on Mac CPU.
Each folder holds its written plan and plan hash, the run and aggregation scripts, logs and RESULTS.json.
In these records V7f is the internal name of the frozen SCL configuration and NATIVE the unmodified host.
Raw detections, ground truth and per-frame tracks are not included; their sources and hashes are named in
each plan. Local paths are written as <REPO>, <PROJECTS>, <WORK> and <HOME>. INVENTORY.json lists every file with its sha256.

# Best RGB-D DINO checkpoint

This directory contains the exact FP32 weights for the best trained model,
split into sub-50 MB parts for ordinary Git storage.

Restore and verify the checkpoint:

```bash
cd artifacts/rgbd_dino_best
./restore_checkpoint.sh
```

Run inference from the repository root with left, front, and right HEIC views:

```bash
python infer_rgbd_dino.py left.HEIC front.HEIC right.HEIC
```

Model details:

- DINOv2-S RGB encoder with a separate metric-depth patch adapter
- Continued RGB-D self-supervision on 3,000 training-side images
- Final two DINO blocks fine-tuned
- One attention fusion block over left/front/right tokens
- 23.62M total parameters
- 5.11M trainable parameters during supervised fine-tuning
- Test MAE: 2.9656 mm
- Test challenge metric: 3.3393

`experiment.json` stores the split, target normalization, configuration, and
complete evaluation metrics needed to reproduce inference.

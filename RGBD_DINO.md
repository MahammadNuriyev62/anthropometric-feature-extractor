# RGB-D DINOv2 experiment

This experiment continues self-supervised DINOv2-S training on the available
RGB-D images, then uses the shared encoder to process left, front, and right
views for 11-value anthropometric regression.

## Architecture

The DINOv2-S patch embedding is split into:

- The original pretrained three-channel RGB projection.
- A zero-initialized, separately trainable one-channel depth projection.

The projected RGB and depth patches are added. This preserves the pretrained
RGB behavior at initialization while allowing depth to be learned without
modifying the RGB projection.

Each of the three views produces a 384-dimensional DINO CLS token. Learned
left/front/right role embeddings and metric-depth summary embeddings are added
to these tokens. A single six-head transformer block fuses the three views
with a learned regression token. Structured readouts predict:

- Head width from the fused and front tokens.
- Five left-ear measurements from the fused and left tokens.
- Five right-ear measurements from the fused and horizontally flipped right
  tokens, using the same ear readout as the left side.

The complete model has 23.6M parameters. With the last DINO block trainable,
3.6M parameters are updated; the task-specific/depth-adapter configuration
updates about 1.6M.

## RGB-D preprocessing

The HEIC auxiliary image stores uniform disparity. It is converted to metric
depth with:

```text
disparity = raw / 255 * (d_max - d_min) + d_min
depth_m = 1 / disparity
```

RGB and depth receive identical rotation, square crop, resize, and flip
operations. RGB uses ImageNet normalization. Absolute depth is clipped to
0.25–3.0 m, log transformed, and normalized with fixed constants rather than
per-image statistics, preserving scale information.

## Continued self-supervision

`pretrain_rgbd_dino.py` uses:

- Independent geometric views for the global EMA teacher-student objective.
- Aligned views for masked-patch consistency.
- RGB-only color and blur augmentation.
- Depth noise and sparse depth dropout.
- A variance floor to prevent representation collapse.
- An EMA teacher with momentum increasing from 0.99 to 0.999.

Validation and test subjects are excluded from self-supervised pretraining.
The pilot used 3,000 training-side images for two epochs.

```bash
python pretrain_rgbd_dino.py \
  --output-dir outputs/rgbd_dino_ssl_variance \
  --max-images 3000 \
  --epochs 2 \
  --batch-size 16

python train_rgbd_dino_regression.py \
  --encoder-checkpoint outputs/rgbd_dino_ssl_variance/encoder.pt \
  --output-dir outputs/dino_corrected_rgbd_ssl \
  --policy last_blocks \
  --last-blocks 2
```

## Results

All runs use the same 80-subject split: 56 train, 12 validation, and 12 test.

| Experiment | Test MAE (mm) | Challenge metric |
|---|---:|---:|
| Train-mean baseline | 3.183 | 3.636 |
| RGB-only DINO, last two blocks | 3.194 | 3.560 |
| Stock RGB-D DINO, last two blocks | 3.269 | 3.624 |
| Stock DINO + trainable depth adapter/readout | 3.135 | 3.533 |
| Frozen SSL encoder + trainable depth adapter/readout | 3.247 | 3.559 |
| **RGB-D SSL + last two blocks** | **2.966** | **3.339** |
| Best SmolVLM experiment | 2.974 | 3.401 |

The adapted RGB-D encoder with two trainable DINO blocks improves over the
train-mean baseline by 6.8% MAE and 8.2% on the challenge metric. It narrowly
outperforms the best VLM while using roughly one tenth as many total
parameters. The frozen SSL encoder performs poorly, indicating that continued
self-supervision creates a useful initialization but still requires supervised
adaptation of upper visual layers.

These results use one seed and 12 test subjects. Multiple seeds or grouped
cross-validation are required before treating the small difference between
RGB-D DINO and SmolVLM as significant.

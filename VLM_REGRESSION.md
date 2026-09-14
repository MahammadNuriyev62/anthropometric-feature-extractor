# RGB-only VLM regression experiment

This experiment replaces SmolVLM-256M's language-model head with an 11-value
regression head and jointly processes left-profile, frontal, and right-profile
RGB images. Targets are standardized using the training split only. Results
include MAE/RMSE in millimeters and the repository's standardized challenge
metric.

## Setup

```bash
python -m pip install -r requirements-vlm.txt
```

TRL is installed for follow-on VLM fine-tuning experiments. The current
continuous regression task uses Transformers' `Trainer`, because TRL trainers
target token-generation or preference objectives rather than vector-valued
regression.

## Single experiment

```bash
python train_vlm_regression.py \
  --images-root data \
  --policy full \
  --output-dir outputs/vlm_regression/full_e2e
```

The available policies are:

| Policy | Trainable components |
|---|---|
| `head_only` | Regression head |
| `connector` | Multimodal connector and regression head |
| `vision_last` | Last vision blocks, connector, and regression head |
| `language_last` | Last language blocks, connector, and regression head |
| `full` | Complete VLM and regression head |

Angle augmentation randomly replaces each canonical image with a nearby
5-degree view. Photometric augmentation adds small color and framing
perturbations:

```bash
python train_vlm_regression.py \
  --images-root data \
  --policy vision_last \
  --view-jitter-degrees 10 \
  --photometric-augmentation \
  --output-dir outputs/vlm_regression/vision_last_augmented
```

The pretrained backbone and randomly initialized regression head use separate
learning rates:

```bash
python train_vlm_regression.py \
  --learning-rate 3e-4 \
  --backbone-learning-rate 5e-5
```

## Ablation suite

```bash
python run_vlm_experiments.py --output-root outputs/vlm_ablation
```

The suite evaluates:

1. Full end-to-end training without augmentation.
2. End-to-end training with view jitter.
3. End-to-end training with photometric augmentation.
4. End-to-end training with both augmentations.
5. Head-only, connector, last-vision-block, and last-language-block tuning.
6. A random-feature control to distinguish pretrained VLM priors from model
   capacity.

All runs use one fixed subject manifest. Each run writes its split,
normalization, train-mean baseline, configuration, and validation/test metrics
to `experiment.json`. The suite updates `summary.json` and `summary.csv` after
every run.

## Initial 12-subject pilot

The shared Drive copy contained variable numbers of circularly ordered views
per subject. Twelve labelled subjects with the annotated frontal image and at
least 10 views were used. The fixed split contained 8 training, 2 validation,
and 2 test subjects.

| Experiment | Test MAE (mm) | Challenge metric |
|---|---:|---:|
| Train-mean baseline | 2.778 | **2.847** |
| Full end-to-end | 2.775 | 2.939 |
| Full + view jitter | 2.993 | 3.025 |
| Full + photometric augmentation | 2.780 | 2.933 |
| Full + combined augmentation | 2.812 | 2.908 |
| Frozen pretrained features | 2.809 | 2.850 |
| Head only + combined augmentation | 2.833 | 2.862 |
| Connector + combined augmentation | 2.859 | 2.906 |
| Last vision blocks + combined augmentation | **2.546** | 2.899 |
| Last language blocks + combined augmentation | 2.823 | 2.884 |
| Frozen random features | 2.716 | 2.925 |

Last-vision-block tuning improved test MAE by 8.3% relative to the train-mean
baseline, but no variant improved the challenge metric. Frozen pretrained
features did not beat frozen random features. With only two test subjects,
these rankings have high variance and do not establish that pretrained VLM
priors help; the experiment must be repeated on a larger subject split and
multiple seeds. Detailed results are in `outputs/vlm_12_subject/summary.csv`.

## Full 80-subject experiment

After downloading the complete shared Drive manifest, 80 of the 100 labelled
subjects had at least 10 usable circular views. Forty contained the exact
annotated frontal frame; for the other 40, the nearest numbered frame was used.
The fixed split contained 56 training, 12 validation, and 12 test subjects.

| Experiment | Test MAE (mm) | Challenge metric |
|---|---:|---:|
| Train-mean baseline | 3.183 | 3.636 |
| Full end-to-end | 3.232 | 3.731 |
| Full + view jitter | 3.334 | 3.777 |
| Full + photometric augmentation | 3.063 | 3.502 |
| Full + combined augmentation | 3.008 | 3.472 |
| Frozen pretrained features | 3.211 | 3.660 |
| Head only + combined augmentation | 3.217 | 3.666 |
| Connector + combined augmentation | 3.006 | 3.456 |
| Last vision blocks + combined augmentation | 3.192 | 3.598 |
| Last language blocks + combined augmentation | **2.974** | **3.401** |
| Frozen random features | 3.236 | 3.697 |

Last-language-block tuning improved MAE by 6.6% and the challenge metric by
6.5% relative to the train-mean baseline. Full end-to-end training without
augmentation overfit, view jitter alone hurt, and photometric augmentation was
helpful. Combined augmentation made full fine-tuning competitive, while
tuning only the language tail gave the strongest result. Frozen pretrained
features were only marginally better than frozen random features, suggesting
that adapting upper multimodal layers is important for this regression task.
Detailed results are in `outputs/vlm_full_80/summary.csv`.

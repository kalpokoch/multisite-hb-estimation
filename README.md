# Multi-site haemoglobin estimation

Code only. Data, images, trained models and results are not included.

## Directory

```
hbfusion/                    Python package
  config.py                  paths, constants, model/training configuration
  data.py                    session table, person-grouped folds, inner validation split
  preprocessing.py           image preprocessing, colour features, image cache
  dataset.py                 dataset, augmentation, sample weighting, data loaders
  model.py                   multi-site model with masked cross-attention fusion
  losses.py                  loss functions
  engine.py                  training, early stopping, test-time augmentation, cross-validation
  metrics.py                 metrics and statistical comparison
  variants.py                ablation configurations
  baselines.py               baseline models
  gradcam.py                 Grad-CAM

scripts/                     entry points
  build_cache.py             preprocess all photos once
  train_cv.py                train and evaluate the proposed model (5-fold cross-validation)
  evaluate.py                metrics from out-of-fold predictions
  run_ablations.py           architecture and hyperparameter ablations
  run_baselines.py           baseline models and comparison
  run_gradcam.py             Grad-CAM figures and checks
  verify_pipeline.py         pipeline checks

segmentation/                YOLOv8 segmentation (eyelid, fingertips, palm)
  common.py                  site settings and arguments
  eda.py                     dataset check
  train.py                   training
  evaluate.py                test-set evaluation
```

## Setup

```bash
pip install -r requirements.txt
export HB_CSV=/path/to/session_table.csv
export HB_IMAGE_ROOT=/path/to/images
export HB_CACHE_ROOT=/path/to/cache        # optional, default ./cache
export HB_OUTPUT_ROOT=/path/to/outputs     # optional, default ./outputs
```

## Run

```bash
python scripts/build_cache.py
python scripts/train_cv.py
python scripts/evaluate.py --oof outputs/cv/proposed/oof_predictions.csv
python scripts/run_ablations.py --suite architecture
python scripts/run_ablations.py --suite hyperparameters
python scripts/run_baselines.py
python scripts/run_gradcam.py --ckpt-dir outputs/cv/proposed --oof outputs/cv/proposed/oof_predictions.csv
python segmentation/train.py --site palm --data /path/to/palm_dataset
python segmentation/evaluate.py --site palm --data /path/to/palm_dataset
```

Each script lists its options with `--help`.

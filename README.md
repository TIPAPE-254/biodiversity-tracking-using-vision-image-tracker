# Biodiversity Tracking with Vision Transformer

This project is configured to train and run a wildlife biodiversity tracker using a Vision Transformer (ViT) and a Flask dashboard.

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Dataset format

Place images in class folders:

```text
dataset/
  buffalo/
  gazelle/
  wildebeest/
  zebra/
  ...
```

## 3. Train ViT biodiversity model

```bash
python train.py --dataset_dir dataset --epochs 30 --batch_size 16
```

Training outputs:
- `vit_biodiversity.h5` (best model)
- `class_names.json` (ordered class labels)
- `model_metadata.json` (input size + preprocessing policy)

## 4. Run Flask app

```bash
python app.py
```

Open: `http://127.0.0.1:5000`

Main features:
- Upload wildlife image
- Location validation (Africa-only, Kenya-prioritized)
- ViT prediction with uncertainty thresholding (`unknown_needs_label`)
- Logging to `predictions_log.csv`
- Biodiversity dashboard at `/dashboard`

## Detailed system analysis

For a full explanation of architecture, workflow, and competitive differentiators, see:

- `SYSTEM_DISTINGUISHING_FEATURES.md`

## 5. Optional smoke test

```bash
python vit_test.py --image path/to/image.jpg
```

## 6. Retraining loop

Low-confidence images are copied to `unknowns_for_review/`.
After human relabeling, move them into `dataset/<species>/` and retrain.
# biodiversity-tracking-using-vision-image-tracker

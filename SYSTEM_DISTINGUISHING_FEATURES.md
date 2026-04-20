# Wildlife Biodiversity Monitoring System: Detailed Solution and Unique Value

## 1) What Problem This System Solves

Most image classification demos stop at one output: a class label and confidence. That is not enough for conservation work.

This system solves a bigger field problem:
- Identify wildlife species from images.
- Require and validate capture location before prediction is accepted.
- Connect each detection to conservation intelligence (IUCN status, risk priority, trend).
- Track sightings over time and geography.
- Route uncertain detections into a human review loop for continuous model improvement.

In short, it turns raw wildlife photos into conservation-ready operational data.

## 2) Solution Overview

The solution is an end-to-end biodiversity monitoring workflow, built with Flask + TensorFlow:

1. Image upload with location confirmation UI.
2. Location search/suggest/resolve (Kenya prioritized, Africa bounded).
3. ML prediction with uncertainty gating.
4. Conservation enrichment (IUCN metadata + risk alerts).
5. Structured event logging (species, confidence, coordinates, timestamp).
6. Dashboard analytics (map, diversity metrics, daily trends, alerts).
7. Active-learning feedback loop via unknown sample collection.

## 3) How the System Works (Step by Step)

### 3.1 User Prediction Flow
- User uploads an image in `templates/index.html`.
- Before prediction submission, the UI forces location confirmation through a modal.
- It uses:
  - `GET /api/location_suggest` for type-ahead place suggestions.
  - `POST /api/location_resolve` to convert place text to coordinates.
- Hidden fields (`lat`, `lon`, `location_text`) are set only after valid selection.

### 3.2 Geospatial Quality Control
In `app.py`, coordinates are validated against strict geographic bounds:
- Africa bounds filter all production predictions.
- Kenya bounds are used for prioritization in location suggestions.

This prevents non-African noise and improves ecological relevance of stored records.

### 3.3 Model Selection and Inference Robustness
`app.py` loads the best available compatible model using fallback order:
- `vit_biodiversity.h5`
- `best_model.h5`
- `baseline_model.h5`
- `best_herbivore_model.h5`
- `model/herbivore_model.h5`

It also checks output units against `class_names` to avoid mismatched models.

### 3.4 Uncertainty-Aware Prediction (Not Blind Classification)
The system does not always force a class prediction.

In `app.py`, it evaluates:
- Absolute confidence threshold (`CONFIDENCE_THRESHOLD`)
- Margin between top-1 and top-2 predictions (`CONFIDENCE_GAP`)

If confidence is low or ambiguous:
- Prediction is marked as unknown (`unknown` or `unknown_needs_label`).
- Uploaded image is copied to `unknowns_for_review/`.

This reduces false certainty and creates clean data for retraining.

### 3.5 Conservation Intelligence Layer
`animal_info.py` enriches species with:
- Scientific name
- IUCN category/code
- Conservation priority
- Population trend
- Ecological role/functional group
- Typical habitats and parks

`get_conservation_alert()` triggers risk alerts for threatened classes (`CR`, `EN`, `VU`).

### 3.6 Data Logging and Traceability
All accepted predictions are logged to `predictions_log.csv` with:
- Species label
- Confidence
- Latitude/longitude
- Timestamp

This supports trend analysis, reporting, and auditability.

### 3.7 Biodiversity Dashboard Analytics
`/dashboard` in `app.py` computes and displays:
- Species richness (unique species in recent window)
- Shannon diversity index
- Daily species counts
- Geospatial sightings map (Leaflet)
- Conservation alerts
- Recent detections table

It also normalizes malformed/legacy CSV schema and enforces dtypes for stable analytics.

## 4) Model Training Pipeline

### 4.1 Main Training (`train.py`)
- Uses a Vision Transformer path:
  - `keras-cv` ViT preset if available.
  - Custom TensorFlow ViT fallback if not.
- Saves:
  - `vit_biodiversity.h5`
  - `class_names.json`
  - `model_metadata.json`
- Includes augmentation, early stopping, and best-checkpoint saving.

### 4.2 Data Preparation (`dataprep.py`)
- Reads class-folder dataset structure.
- Resizes and preprocesses images.
- Handles unreadable files safely.
- Produces train/validation NumPy arrays.
- Uses stratified split when class counts allow it.

### 4.3 Baseline Benchmark (`baseline_cnn.py`)
- Includes a conventional CNN baseline for comparison against ViT.

## 5) What Makes This System Distinguish and Unique

Below are implemented differentiators (not theoretical features):

1. Location-gated prediction workflow:
- Prediction is blocked until a location is provided/resolved.
- Many classifiers accept images without context; this system enforces ecological context.

2. Africa-bounded geospatial filtering with Kenya-prioritized suggestions:
- Reduces irrelevant coordinates and improves regional data quality.

3. Dual uncertainty control (confidence + confidence gap):
- Avoids overconfident wrong labels by detecting ambiguous outputs.

4. Built-in active learning capture:
- Uncertain samples are automatically stored for human relabeling and future retraining.

5. Conservation-aware inference output:
- Every prediction can be linked to IUCN risk and population trend, not only species name.

6. Operational biodiversity analytics, not just image inference:
- Dashboard includes ecological metrics (richness, Shannon index), temporal counts, and geospatial distribution.

7. Model compatibility and resilience strategy:
- Multi-model fallback order and output-unit compatibility checks improve runtime robustness.

8. API + UI parity:
- Web UI and `/api/predict` both support coordinates and conservation metadata, enabling future mobile/edge clients.

## 6) What This System Does That Typical Apps Usually Do Not

Compared with common "upload image -> get class" apps, this system combines all of the following in one workflow:
- Mandatory geolocation capture and validation before inference.
- Geographic policy enforcement (Africa bounds) at prediction time.
- Conservation threat interpretation integrated directly in responses.
- Automatic uncertain-sample routing for retraining data curation.
- Biodiversity-level analytics (diversity indices + trend dashboard) on prediction logs.

The unique strength is the integration of computer vision + geospatial governance + conservation intelligence + active-learning operations.

## 7) Practical Impact

For rangers, researchers, and conservation teams, this enables:
- Faster species reporting with ecological context.
- Better confidence management for uncertain detections.
- Early awareness of vulnerable/endangered sightings.
- Data-backed monitoring over time and location.
- A structured loop for continuous model improvement.

## 8) Current Limits and Recommended Upgrades

### Current limits
- Predictions depend on class balance and image quality.
- Unknown review workflow exists, but label correction endpoint is currently a placeholder.
- Logging uses CSV; large-scale deployments may require a database.

### Recommended upgrades
1. Replace CSV logging with PostgreSQL + PostGIS for robust geospatial queries.
2. Implement full `correct_label` pipeline to auto-move/reindex review images.
3. Add drift monitoring and periodic retraining triggers.
4. Add offline-capable edge client sync for field deployment.
5. Add species-specific confidence calibration and class-wise thresholds.

## 9) One-Line Positioning

This is not only an animal classifier; it is a conservation-oriented biodiversity intelligence workflow that operationalizes where, what, how certain, and how urgent each wildlife detection is.

import csv
import os
import json
import time
import shutil
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, jsonify
from PIL import Image
from werkzeug.utils import secure_filename
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess

import pandas as pd

from animal_info import animal_info, get_iucn_status, get_conservation_alert


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def project_path(*parts):
    return os.path.join(BASE_DIR, *parts)


# Strict Africa bounds (approximate): lat [-35, 38], lon [-20, 52]
AFRICA_BOUNDS = {
    "min_lat": -35.0,
    "max_lat": 38.0,
    "min_lon": -20.0,
    "max_lon": 52.0,
}

# Kenya bounds for stronger prioritization in suggestions and results.
KENYA_BOUNDS = {
    "min_lat": -5.0,
    "max_lat": 5.5,
    "min_lon": 33.5,
    "max_lon": 42.5,
}


def _is_within_bounds(lat, lon, bounds):
    return bounds["min_lat"] <= lat <= bounds["max_lat"] and bounds["min_lon"] <= lon <= bounds["max_lon"]


def _is_in_africa(lat, lon):
    return _is_within_bounds(lat, lon, AFRICA_BOUNDS)


def _is_in_kenya(lat, lon):
    return _is_within_bounds(lat, lon, KENYA_BOUNDS)


def _nominatim_get(endpoint, params):
    query = urlencode(params)
    url = f"https://nominatim.openstreetmap.org/{endpoint}?{query}"
    req = Request(
        url,
        headers={
            "User-Agent": "wildlife-biodiversity-monitor/1.0",
            "Accept": "application/json",
        },
    )
    with urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def log_prediction(species, confidence, lat, lon):
    file_path = project_path("predictions_log.csv")
    file_exists = os.path.exists(file_path)
    with open(file_path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["species", "confidence", "lat", "lon", "timestamp"])
        writer.writerow([species, confidence, lat, lon, int(time.time())])


def extract_gps_from_image(img_path):
    """
    Extract GPS coordinates from image EXIF data.
    Returns (lat, lon) tuple or None if not available.
    """
    try:
        from PIL import Image
        from PIL.ExifTags import TAGS, GPSTAGS
        
        image = Image.open(img_path)
        exif_data = image._getexif()
        
        if not exif_data:
            return None
            
        gps_info = {}
        for tag, value in exif_data.items():
            tag_name = TAGS.get(tag, tag)
            if tag_name == "GPSInfo":
                for gps_tag in value:
                    gps_tag_name = GPSTAGS.get(gps_tag, gps_tag)
                    gps_info[gps_tag_name] = value[gps_tag]
        
        # Parse GPS coordinates
        if "GPSLatitude" in gps_info and "GPSLongitude" in gps_info:
            def convert_to_degrees(value):
                d, m, s = value
                return d + (m / 60.0) + (s / 3600.0)
            
            lat = convert_to_degrees(gps_info["GPSLatitude"])
            lon = convert_to_degrees(gps_info["GPSLongitude"])
            
            if gps_info.get("GPSLatitudeRef") == "S":
                lat = -lat
            if gps_info.get("GPSLongitudeRef") == "W":
                lon = -lon
                
            return (lat, lon)
    except Exception as e:
        print(f"Could not extract GPS: {e}")
    
    return None


app = Flask(__name__)

UPLOAD_FOLDER = project_path("static", "uploads")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
DATASET_DIR = project_path("dataset")
UNKNOWNS_DIR = project_path("unknowns_for_review")
PREDICTIONS_LOG_PATH = project_path("predictions_log.csv")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(UNKNOWNS_DIR, exist_ok=True)

# Thresholds for robust predictions
CONFIDENCE_THRESHOLD = 0.30
CONFIDENCE_GAP = 0.20

MODEL_PATHS = [
    project_path("vit_biodiversity.h5"),
    project_path("best_model.h5"),
    project_path("baseline_model.h5"),
    project_path("best_herbivore_model.h5"),
    project_path("model", "herbivore_model.h5"),
]
model = None
MODEL_METADATA_PATH = project_path("model_metadata.json")
model_metadata = {
    "img_size": 224,
    "preprocess": "mobilenet_v2",
}

IMG_SIZE = 224


def get_class_names():
    """Get class names from saved JSON or dataset directory."""
    class_names_path = project_path("class_names.json")

    if os.path.exists(class_names_path):
        with open(class_names_path, "r", encoding="utf-8") as class_file:
            json_names = json.load(class_file)
        if isinstance(json_names, list) and json_names:
            return [str(name) for name in json_names]

    if os.path.isdir(DATASET_DIR):
        dataset_classes = sorted(
            class_name
            for class_name in os.listdir(DATASET_DIR)
            if os.path.isdir(os.path.join(DATASET_DIR, class_name))
        )
        if dataset_classes:
            return dataset_classes

    return ["buffalo", "gazelle", "wildebeest", "zebra"]


class_names = get_class_names()


def _load_model_metadata():
    if not os.path.exists(MODEL_METADATA_PATH):
        return

    try:
        with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as metadata_file:
            loaded = json.load(metadata_file)
        if isinstance(loaded, dict):
            model_metadata.update(loaded)
    except Exception as exc:
        print(f"Could not read model metadata: {exc}")


def _model_output_units(loaded_model):
    output_shape = getattr(loaded_model, "output_shape", None)
    if isinstance(output_shape, list) and output_shape:
        output_shape = output_shape[0]
    if not output_shape or not isinstance(output_shape, tuple):
        return None
    return output_shape[-1]


def get_model():
    """Load the best available model."""
    global model

    if model is not None:
        return model

    for model_path in MODEL_PATHS:
        if os.path.exists(model_path):
            try:
                candidate_model = tf.keras.models.load_model(model_path)
                output_units = _model_output_units(candidate_model)
                if output_units not in (None, len(class_names)):
                    print(
                        f"Skipping model {model_path}: expected {len(class_names)} output classes, got {output_units}"
                    )
                    continue

                model = candidate_model
                _load_model_metadata()
                print(f"Loaded model: {model_path}")
                return model
            except Exception as e:
                print(f"Could not load {model_path}: {e}")
                continue

    searched_paths = ", ".join(os.path.basename(path) for path in MODEL_PATHS)
    raise FileNotFoundError(f"No compatible model file found. Checked: {searched_paths}")


def preprocess(img_path):
    """Preprocess image using a model-aware normalization policy."""
    img_size = int(model_metadata.get("img_size", IMG_SIZE))
    preprocess_name = str(model_metadata.get("preprocess", "mobilenet_v2")).lower()

    img = Image.open(img_path).convert("RGB")
    img = img.resize((img_size, img_size))

    img = np.array(img, dtype=np.float32)
    img = np.expand_dims(img, axis=0)

    if preprocess_name == "rescale_0_1":
        img = img / 255.0
    else:
        img = mobilenet_preprocess(img)

    return img


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    info = None
    confidence = None
    img_path = None
    alert = None
    gps_coords = None
    location_error = None

    if request.method == "POST":
        file = request.files.get("file")
        location_text = (request.form.get("location_text") or "").strip()

        try:
            lat = float(request.form.get("lat", ""))
            lon = float(request.form.get("lon", ""))
        except ValueError:
            lat = None
            lon = None

        # Require location to be explicitly provided and geocoded before prediction.
        if not location_text or lat is None or lon is None:
            location_error = "Please provide where the image was taken and wait for location lookup before prediction."
        elif not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
            location_error = "Invalid coordinates. Please provide valid latitude and longitude."
        elif not _is_in_africa(lat, lon):
            location_error = "Location must be within Africa. Please choose a valid African location (Kenya preferred)."

        if not location_error and file and file.filename:
            gps_coords = {"lat": lat, "lon": lon, "location": location_text}

            filename = secure_filename(file.filename)
            save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(save_path)

            try:
                loaded_model = get_model()
                img = preprocess(save_path)
            except FileNotFoundError as exc:
                location_error = str(exc)
                return render_template(
                    "index.html",
                    prediction=prediction,
                    confidence=confidence,
                    info=info,
                    img_path=img_path,
                    alert=alert,
                    gps_coords=gps_coords,
                    location_error=location_error,
                )

            preds = loaded_model.predict(img, verbose=0)[0]
            top2 = preds.argsort()[-2:][::-1]
            best_index = top2[0]
            second_index = top2[1]
            best_conf = preds[best_index]
            second_conf = preds[second_index]
            confidence_gap = best_conf - second_conf

            # Active learning: handle low confidence predictions
            if best_conf < CONFIDENCE_THRESHOLD or confidence_gap < CONFIDENCE_GAP:
                raw_prediction = "unknown"
                prediction = "Unknown - Needs Review"
                # Save for human review (active learning)
                os.makedirs(UNKNOWNS_DIR, exist_ok=True)
                shutil.copy(save_path, os.path.join(UNKNOWNS_DIR, f"{int(time.time())}_{filename}"))
            else:
                raw_prediction = class_names[best_index] if best_index < len(class_names) else f"class_{best_index}"
                prediction = raw_prediction.replace("_", " ").title()

            confidence = round(best_conf * 100, 2)

            # Get IUCN status and conservation alerts
            status_info = get_iucn_status(raw_prediction)
            info = animal_info.get(
                raw_prediction.lower(),
                animal_info["unknown"]
            )
            # Check for conservation alerts
            alert = get_conservation_alert(raw_prediction)

            # Log prediction with resolved GPS coordinates from user location input.
            log_prediction(raw_prediction, confidence, lat, lon)
            img_path = os.path.join("static", "uploads", filename).replace(os.sep, "/")

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        info=info,
        img_path=img_path,
        alert=alert,
        gps_coords=gps_coords,
        location_error=location_error,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """API endpoint for predictions with full GPS and metadata support."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    filename = secure_filename(file.filename)
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    # Get GPS from request and require explicit values.
    try:
        lat = float(request.form.get("lat", ""))
        lon = float(request.form.get("lon", ""))
    except ValueError:
        return jsonify({"error": "Missing or invalid coordinates."}), 400

    if not _is_in_africa(lat, lon):
        return jsonify({"error": "Coordinates must be within Africa."}), 400

    device_id = request.headers.get("X-Device-ID", "web")

    try:
        loaded_model = get_model()
        img = preprocess(save_path)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503

    preds = loaded_model.predict(img, verbose=0)[0]
    top2 = preds.argsort()[-2:][::-1]
    best_index = top2[0]
    second_index = top2[1]
    best_conf = preds[best_index]
    second_conf = preds[second_index]
    confidence_gap = best_conf - second_conf

    # Active learning for low confidence
    if best_conf < CONFIDENCE_THRESHOLD or confidence_gap < CONFIDENCE_GAP:
        label = "unknown_needs_label"
        os.makedirs(UNKNOWNS_DIR, exist_ok=True)
        shutil.copy(save_path, os.path.join(UNKNOWNS_DIR, f"{int(time.time())}_{filename}"))
    else:
        label = class_names[best_index] if best_index < len(class_names) else f"class_{best_index}"

    # Get conservation status
    status_info = get_iucn_status(label)
    alert = get_conservation_alert(label)

    # Log prediction with resolved coordinates
    log_prediction(label, round(best_conf * 100, 2), lat, lon)

    return jsonify({
        "species": str(label),
        "confidence": round(float(best_conf), 3),
        "lat": float(lat),
        "lon": float(lon),
        "device_id": str(device_id),
        "timestamp": str(time.time()),
        "iucn_status": status_info.get("status", "UNK"),
        "conservation_alert": alert
    })


@app.route("/api/location_suggest", methods=["GET"])
def location_suggest():
    query = (request.args.get("q") or "").strip()
    if len(query) < 2:
        return jsonify({"suggestions": []})

    try:
        # Kenya-priority suggestions first.
        kenya_results = _nominatim_get(
            "search",
            {
                "q": query,
                "format": "jsonv2",
                "addressdetails": 1,
                "limit": 5,
                "countrycodes": "ke",
            },
        )

        # Africa-wide fallback suggestions.
        africa_results = _nominatim_get(
            "search",
            {
                "q": query,
                "format": "jsonv2",
                "addressdetails": 1,
                "limit": 10,
                "viewbox": f"{AFRICA_BOUNDS['min_lon']},{AFRICA_BOUNDS['max_lat']},{AFRICA_BOUNDS['max_lon']},{AFRICA_BOUNDS['min_lat']}",
                "bounded": 1,
            },
        )

        merged = []
        seen = set()
        for item in kenya_results + africa_results:
            display = item.get("display_name", "")
            if not display or display in seen:
                continue
            try:
                lat = float(item["lat"])
                lon = float(item["lon"])
            except (KeyError, ValueError, TypeError):
                continue
            if not _is_in_africa(lat, lon):
                continue
            seen.add(display)
            merged.append(
                {
                    "display_name": display,
                    "lat": lat,
                    "lon": lon,
                    "is_kenya": _is_in_kenya(lat, lon),
                }
            )

        # Keep Kenya matches on top.
        merged.sort(key=lambda x: (not x["is_kenya"], x["display_name"]))
        return jsonify({"suggestions": merged[:8]})
    except Exception as e:
        return jsonify({"suggestions": [], "error": str(e)}), 200


@app.route("/api/location_resolve", methods=["POST"])
def location_resolve():
    data = request.get_json(silent=True) or {}
    query = (data.get("q") or "").strip()
    if not query:
        return jsonify({"error": "Location query is required."}), 400

    try:
        results = _nominatim_get(
            "search",
            {
                "q": query,
                "format": "jsonv2",
                "addressdetails": 1,
                "limit": 1,
            },
        )
        if not results:
            return jsonify({"error": "Location not found."}), 404

        result = results[0]
        lat = float(result["lat"])
        lon = float(result["lon"])

        if not _is_in_africa(lat, lon):
            return jsonify({"error": "Location is outside Africa. Please provide an African location."}), 400

        return jsonify(
            {
                "lat": lat,
                "lon": lon,
                "display_name": result.get("display_name", query),
                "is_kenya": _is_in_kenya(lat, lon),
            }
        )
    except Exception as e:
        return jsonify({"error": f"Could not resolve location: {e}"}), 500


@app.route("/dashboard")
def biodiversity_dashboard():
    """Biodiversity analytics dashboard."""
    if not os.path.exists(PREDICTIONS_LOG_PATH):
        return render_template("dashboard_flask.html", 
                             predictions=[], 
                             richness=0,
                             shannon=0,
                             alerts=[],
                             geojson=[],
                             daily_counts=[])
    
    try:
        # Try to read with flexible column handling
        df = pd.read_csv(PREDICTIONS_LOG_PATH, on_bad_lines='skip')
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return render_template("dashboard_flask.html", 
                             predictions=[], 
                             richness=0,
                             shannon=0,
                             alerts=[],
                             geojson=[],
                             daily_counts=[])
    
    if df.empty:
        return render_template("dashboard_flask.html", 
                             predictions=[], 
                             richness=0,
                             shannon=0,
                             alerts=[],
                             geojson=[],
                             daily_counts=[])
    
    # Normalize schema for legacy or malformed CSV content.
    expected = ["species", "confidence", "lat", "lon", "timestamp"]
    if not set(expected).issubset(df.columns):
        if len(df.columns) >= 5:
            df = df.iloc[:, :5]
            df.columns = expected
        else:
            for col in expected:
                if col not in df.columns:
                    df[col] = None

    # Enforce consistent dtypes for analytics and visualization.
    df["species"] = df["species"].astype(str).str.strip().str.lower()
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", errors='coerce')
    df = df.dropna(subset=["species", "confidence", "lat", "lon", "timestamp"])

    if df.empty:
        return render_template("dashboard_flask.html",
                             predictions=[],
                             richness=0,
                             shannon=0,
                             alerts=[],
                             geojson=[],
                             daily_counts=[])
    
    # 1. Species sightings for map (GeoJSON format)
    sightings_geojson = []
    for _, row in df.iterrows():
        if row["lat"] != -1 and row["lon"] != -1:
            sightings_geojson.append({
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [row["lon"], row["lat"]]
                },
                "properties": {
                    "species": row["species"],
                    "confidence": row["confidence"],
                    "timestamp": str(row["timestamp"])
                }
            })
    
    # 2. Daily species counts
    df["date"] = df["timestamp"].dt.date
    daily_counts = df.groupby(["date", "species"]).size().unstack(fill_value=0)
    
    # 3. Biodiversity metrics (last 30 days)
    recent_df = df[df["timestamp"] > (pd.Timestamp.now() - pd.Timedelta(days=30))]
    species_richness = recent_df["species"].nunique()
    
    # Shannon Diversity Index
    species_counts = recent_df["species"].value_counts()
    total = len(recent_df)
    if total > 0:
        shannon_diversity = -sum((count/total) * np.log(count/total)
                               for count in species_counts if count > 0)
    else:
        shannon_diversity = 0
    
    # 4. Conservation Alerts
    alerts = []
    for species in df["species"].unique():
        alert = get_conservation_alert(species)
        if alert:
            alerts.append(alert)
    
    # Get predictions for display
    predictions = df.tail(20).copy()
    predictions["species"] = predictions["species"].str.title()
    predictions = predictions.to_dict(orient="records")
    for p in predictions:
        p["timestamp"] = str(p["timestamp"])
    
    return render_template("dashboard_flask.html",
                         predictions=predictions,
                         richness=species_richness,
                         shannon=round(shannon_diversity, 2),
                         alerts=alerts,
                         geojson=sightings_geojson,
                         daily_counts=daily_counts.to_html() if not daily_counts.empty else "No data")


@app.route("/correct_label", methods=["POST"])
def correct_label():
    """Allow users to correct labels for active learning."""
    data = request.form
    image_id = data.get("image_id")
    correct_species = data.get("correct_species")
    
    # In a full implementation, this would move the image to the correct
    # class folder and update the CSV for retraining
    return jsonify({"status": "success", "message": f"Label corrected to {correct_species}"})


if __name__ == "__main__":
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(UNKNOWNS_DIR, exist_ok=True)
    app.run(debug=False, host="0.0.0.0", port=5000)

import argparse
import json
import os

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess


def parse_args():
    parser = argparse.ArgumentParser(description="Smoke-test biodiversity ViT model with one image.")
    parser.add_argument("--image", required=True, help="Path to image for inference")
    parser.add_argument("--model", default="vit_biodiversity.h5", help="Path to trained model")
    parser.add_argument("--class_names", default="class_names.json", help="Path to class_names json")
    parser.add_argument("--metadata", default="model_metadata.json", help="Path to metadata json")
    return parser.parse_args()


def load_metadata(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as metadata_file:
            data = json.load(metadata_file)
        if isinstance(data, dict):
            return data
    return {"img_size": 224, "preprocess": "mobilenet_v2"}


def preprocess(image_path, metadata):
    img_size = int(metadata.get("img_size", 224))
    preprocess_name = str(metadata.get("preprocess", "mobilenet_v2")).lower()

    img = Image.open(image_path).convert("RGB")
    img = img.resize((img_size, img_size))
    arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)

    if preprocess_name == "rescale_0_1":
        arr = arr / 255.0
    else:
        arr = mobilenet_preprocess(arr)
    return arr


def main():
    args = parse_args()

    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")

    with open(args.class_names, "r", encoding="utf-8") as class_file:
        class_names = json.load(class_file)

    metadata = load_metadata(args.metadata)
    model = tf.keras.models.load_model(args.model)
    x = preprocess(args.image, metadata)
    probs = model.predict(x, verbose=0)[0]
    best = int(np.argmax(probs))
    print(f"Prediction: {class_names[best] if best < len(class_names) else best}")
    print(f"Confidence: {float(probs[best]) * 100:.2f}%")


if __name__ == "__main__":
    main()

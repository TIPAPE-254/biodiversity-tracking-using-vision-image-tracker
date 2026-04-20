import argparse
import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split


image_size = (224, 224)  # Standard size for Vision Transformers


def load_and_resize_image(path):
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, image_size)
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    image = preprocess_input(image)
    return image


def collect_file_paths_and_labels(data_dir):
    file_paths = []
    labels = []

    for label in os.listdir(data_dir):
        label_dir = os.path.join(data_dir, label)
        if os.path.isdir(label_dir):
            for fname in os.listdir(label_dir):
                full_path = os.path.join(label_dir, fname)
                if os.path.isfile(full_path):
                    file_paths.append(full_path)
                    labels.append(label)

    return file_paths, labels


def run_dataprep(data_dir, output_dir):
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}. "
            "Point to a folder structured as data_dir/class_name/image.jpg"
        )

    file_paths, labels = collect_file_paths_and_labels(data_dir)

    if not file_paths:
        raise ValueError(
            f"No files found in {data_dir}. "
            "Expected class subfolders containing JPEG images."
        )

    images = []
    valid_labels = []

    for path, label in zip(file_paths, labels):
        try:
            img = load_and_resize_image(path)
            images.append(img.numpy())
            valid_labels.append(label)
        except Exception as exc:
            print(f"Skipping unreadable image: {path} ({exc})")

    if not images:
        raise ValueError("No readable images were found.")

    label_to_index = {label: idx for idx, label in enumerate(sorted(set(valid_labels)))}
    label_indices = [label_to_index[label] for label in valid_labels]

    X = np.stack(images)  # Shape: (num_samples, 224, 224, 3)
    y = np.array(label_indices)

    # Ensure each class has enough samples for stratified split
    unique_labels, counts = np.unique(y, return_counts=True)
    if len(unique_labels) > 1 and np.all(counts >= 2):
        stratify = y
    else:
        stratify = None
        print("Warning: Not enough samples per class for stratified split; using random split.")

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify,
    )

    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(output_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(output_dir, 'X_val.npy'), X_val)
    np.save(os.path.join(output_dir, 'y_val.npy'), y_val)

    print(f"Saved arrays to: {output_dir}")
    print(f"Classes: {label_to_index}")
    print(f"Train samples: {len(X_train)}, Val samples: {len(X_val)}")


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare image dataset into NumPy arrays.")
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Path to dataset folder organized as class subfolders.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=".",
        help="Directory to save X_train.npy, y_train.npy, X_val.npy, y_val.npy",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_dataprep(args.data_dir, args.output_dir)

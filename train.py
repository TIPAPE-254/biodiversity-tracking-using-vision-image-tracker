import argparse
import json
import os

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.losses import CategoricalCrossentropy

try:
    import keras_cv

    USE_KERAS_CV = True
except ImportError:
    USE_KERAS_CV = False
    print("keras_cv not available, using custom TensorFlow ViT implementation")


def parse_args():
    parser = argparse.ArgumentParser(description="Train biodiversity classifier with Vision Transformer.")
    parser.add_argument("--dataset_dir", type=str, default="dataset")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--validation_split", type=float, default=0.2)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_out", type=str, default="vit_biodiversity.h5")
    parser.add_argument("--class_names_out", type=str, default="class_names.json")
    parser.add_argument("--metadata_out", type=str, default="model_metadata.json")
    return parser.parse_args()


def build_custom_vit(img_size, num_classes):
    patch_size = 16
    projection_dim = 64
    transformer_layers = 6
    num_heads = 4
    transformer_units = [projection_dim * 2, projection_dim]
    num_patches = (img_size // patch_size) * (img_size // patch_size)

    class Patches(layers.Layer):
        def __init__(self, patch_size):
            super().__init__()
            self.patch_size = patch_size

        def call(self, images):
            batch_size = tf.shape(images)[0]
            patches = tf.image.extract_patches(
                images=images,
                sizes=[1, self.patch_size, self.patch_size, 1],
                strides=[1, self.patch_size, self.patch_size, 1],
                rates=[1, 1, 1, 1],
                padding="VALID",
            )
            patch_dims = patches.shape[-1]
            return tf.reshape(patches, [batch_size, -1, patch_dims])

    class PatchEncoder(layers.Layer):
        def __init__(self, num_patches, projection_dim):
            super().__init__()
            self.projection = layers.Dense(units=projection_dim)
            self.position_embedding = layers.Embedding(input_dim=num_patches, output_dim=projection_dim)
            self.num_patches = num_patches

        def call(self, patch):
            positions = tf.range(start=0, limit=self.num_patches, delta=1)
            return self.projection(patch) + self.position_embedding(positions)

    inputs = layers.Input(shape=(img_size, img_size, 3))
    x = layers.Rescaling(1.0 / 255.0)(inputs)
    patches = Patches(patch_size)(x)
    encoded_patches = PatchEncoder(num_patches, projection_dim)(patches)

    for _ in range(transformer_layers):
        x1 = layers.LayerNormalization(epsilon=1e-6)(encoded_patches)
        attention_output = layers.MultiHeadAttention(num_heads=num_heads, key_dim=projection_dim, dropout=0.1)(x1, x1)
        x2 = layers.Add()([attention_output, encoded_patches])
        x3 = layers.LayerNormalization(epsilon=1e-6)(x2)
        x3 = layers.Dense(transformer_units[0], activation=tf.nn.gelu)(x3)
        x3 = layers.Dropout(0.1)(x3)
        x3 = layers.Dense(transformer_units[1], activation=tf.nn.gelu)(x3)
        x3 = layers.Dropout(0.1)(x3)
        encoded_patches = layers.Add()([x3, x2])

    representation = layers.LayerNormalization(epsilon=1e-6)(encoded_patches)
    representation = layers.Flatten()(representation)
    representation = layers.Dropout(0.5)(representation)
    features = layers.Dense(256, activation="relu")(representation)
    features = layers.Dropout(0.3)(features)
    outputs = layers.Dense(num_classes, activation="softmax")(features)
    return models.Model(inputs=inputs, outputs=outputs)


def build_model(img_size, num_classes):
    if USE_KERAS_CV:
        inputs = tf.keras.Input(shape=(img_size, img_size, 3))
        x = layers.Rescaling(1.0 / 255.0)(inputs)
        vit_backbone = keras_cv.models.ViTBackbone.from_preset("vit_base_patch16_imagenet21k")
        vit_backbone.trainable = False
        x = vit_backbone(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation="relu")(x)
        outputs = layers.Dense(num_classes, activation="softmax")(x)
        model = tf.keras.Model(inputs, outputs)
        return model, "keras_cv_vit_base_patch16_imagenet21k"

    return build_custom_vit(img_size, num_classes), "custom_vit"


def save_training_metadata(metadata_path, class_names, img_size, backbone, model_path):
    metadata = {
        "class_names": class_names,
        "img_size": int(img_size),
        "preprocess": "rescale_0_1",
        "backbone": backbone,
        "model_path": model_path,
    }
    with open(metadata_path, "w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)


def main():
    args = parse_args()

    if not os.path.isdir(args.dataset_dir):
        raise FileNotFoundError(f"Dataset directory not found: {args.dataset_dir}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        args.dataset_dir,
        validation_split=args.validation_split,
        subset="training",
        seed=args.seed,
        image_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        label_mode="categorical",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        args.dataset_dir,
        validation_split=args.validation_split,
        subset="validation",
        seed=args.seed,
        image_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        label_mode="categorical",
    )

    class_names = list(train_ds.class_names)
    with open(args.class_names_out, "w", encoding="utf-8") as class_file:
        json.dump(class_names, class_file, indent=2)

    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.1),
        ],
        name="augmentation",
    )

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y), num_parallel_calls=autotune)
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)

    model, backbone = build_model(args.img_size, num_classes=len(class_names))
    model.compile(
        optimizer=optimizers.AdamW(learning_rate=args.learning_rate, weight_decay=0.01),
        loss=CategoricalCrossentropy(from_logits=False, label_smoothing=0.1),
        metrics=["accuracy"],
    )

    callbacks = [
        ModelCheckpoint(args.model_out, monitor="val_accuracy", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True),
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
    best_val_acc = max(history.history.get("val_accuracy", [0.0]))
    print(f"Training complete. Best val_accuracy: {best_val_acc:.4f}")

    save_training_metadata(args.metadata_out, class_names, args.img_size, backbone, args.model_out)
    print(f"Saved class names: {args.class_names_out}")
    print(f"Saved metadata: {args.metadata_out}")


if __name__ == "__main__":
    main()

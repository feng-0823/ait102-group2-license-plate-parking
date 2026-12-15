import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from dataset import CLASS_NAMES, IMAGE_SIZE, load_data


NUM_CLASSES = len(CLASS_NAMES)
CHANNELS = 1
AUTOTUNE = tf.data.AUTOTUNE


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Train a 36-class license-plate character recognition CNN."
    )
    parser.add_argument("--output_dir", type=str, default="training_output")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def validate_data(data):
    required = (
        "X_train", "y_train", "X_val", "y_val",
        "X_test", "y_test", "CLASS_NAMES"
    )
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"load_data() is missing keys: {missing}")

    if list(data["CLASS_NAMES"]) != CLASS_NAMES:
        raise ValueError("Class order does not match the agreed 0-9, A-Z order.")

    checked = {}
    expected_shape = (IMAGE_SIZE, IMAGE_SIZE, CHANNELS)

    for split in ("train", "val", "test"):
        images = np.asarray(data[f"X_{split}"])
        labels = np.asarray(data[f"y_{split}"])

        if images.ndim != 4 or images.shape[1:] != expected_shape:
            raise ValueError(
                f"X_{split} must have shape (N, {IMAGE_SIZE}, {IMAGE_SIZE}, 1); "
                f"received {images.shape}."
            )
        if labels.ndim != 1:
            raise ValueError(f"y_{split} must be one-dimensional; received {labels.shape}.")
        if len(images) == 0:
            raise ValueError(f"{split} split is empty.")
        if len(images) != len(labels):
            raise ValueError(f"{split}: image count and label count do not match.")
        if not np.issubdtype(labels.dtype, np.integer):
            raise TypeError(f"y_{split} must contain integer class indices.")
        if labels.min() < 0 or labels.max() >= NUM_CLASSES:
            raise ValueError(f"y_{split} labels must be between 0 and {NUM_CLASSES - 1}.")
        if not np.issubdtype(images.dtype, np.number):
            raise TypeError(f"X_{split} must contain numeric pixel values.")
        if not np.isfinite(images).all():
            raise ValueError(f"X_{split} contains NaN or infinite values.")
        if images.min() < 0 or images.max() > 255:
            raise ValueError(f"X_{split} pixel values must be in [0, 255].")

        present_classes = set(np.unique(labels).tolist())
        if present_classes != set(range(NUM_CLASSES)):
            missing_classes = sorted(set(range(NUM_CLASSES)) - present_classes)
            missing_names = [CLASS_NAMES[index] for index in missing_classes]
            raise ValueError(f"{split} split is missing classes: {missing_names}")

        checked[f"X_{split}"] = images.astype(np.float32, copy=False)
        checked[f"y_{split}"] = labels.astype(np.int64, copy=False)

    return checked


def make_dataset(images, labels, batch_size, shuffle=False, seed=42):
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(images),
            seed=seed,
            reshuffle_each_iteration=True
        )
    return dataset.batch(batch_size).prefetch(AUTOTUNE)


def build_model():
    inputs = tf.keras.Input(
        shape=(IMAGE_SIZE, IMAGE_SIZE, CHANNELS),
        name="character_image"
    )
    x = tf.keras.layers.Rescaling(1.0 / 255.0, name="normalization")(inputs)
    x = tf.keras.layers.RandomRotation(0.035, name="random_rotation")(x)
    x = tf.keras.layers.RandomTranslation(
        height_factor=0.04,
        width_factor=0.04,
        name="random_translation"
    )(x)
    x = tf.keras.layers.RandomZoom(0.04, name="random_zoom")(x)

    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    outputs = tf.keras.layers.Dense(
        NUM_CLASSES, activation="softmax", name="character_probabilities"
    )(x)

    model = tf.keras.Model(inputs, outputs, name="license_plate_character_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def save_training_curves(history, output_dir):
    epochs = range(1, len(history.history["accuracy"]) + 1)

    plt.figure()
    plt.plot(epochs, history.history["accuracy"], label="Training accuracy")
    plt.plot(epochs, history.history["val_accuracy"], label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and validation accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "training_accuracy.png", dpi=160)
    plt.close()

    plt.figure()
    plt.plot(epochs, history.history["loss"], label="Training loss")
    plt.plot(epochs, history.history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and validation loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "training_loss.png", dpi=160)
    plt.close()


def save_history_csv(history, output_path):
    keys = list(history.history.keys())
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch"] + keys)
        for index in range(len(history.history[keys[0]])):
            writer.writerow(
                [index + 1] + [history.history[key][index] for key in keys]
            )


def evaluate_and_save(model, test_dataset, output_dir):
    loss, accuracy = model.evaluate(test_dataset, verbose=1)
    true_labels = []
    predicted_labels = []

    for images, labels in test_dataset:
        probabilities = model.predict(images, verbose=0)
        true_labels.extend(labels.numpy().tolist())
        predicted_labels.extend(np.argmax(probabilities, axis=1).tolist())

    matrix = tf.math.confusion_matrix(
        true_labels, predicted_labels, num_classes=NUM_CLASSES
    ).numpy()

    with (output_dir / "confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["Actual/Predicted"] + CLASS_NAMES)
        for index, row in enumerate(matrix):
            writer.writerow([CLASS_NAMES[index]] + row.tolist())

    per_class = {}
    for index, name in enumerate(CLASS_NAMES):
        total = int(matrix[index].sum())
        correct = int(matrix[index, index])
        per_class[name] = {
            "correct": correct,
            "total": total,
            "accuracy": correct / total if total else None
        }

    metrics = {
        "test_loss": float(loss),
        "test_accuracy": float(accuracy),
        "number_of_test_images": len(true_labels),
        "class_names": CLASS_NAMES,
        "per_class_accuracy": per_class
    }
    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)

    print(f"\nTest loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy:.2%}")
    return metrics


def main():
    args = parse_arguments()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("--epochs and --batch_size must be positive.")

    tf.keras.utils.set_random_seed(args.seed)
    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    raw_data = load_data(seed=args.seed)
    data = validate_data(raw_data)

    for split in ("train", "val", "test"):
        print(
            f"{split}: X={data[f'X_{split}'].shape}, "
            f"y={data[f'y_{split}'].shape}"
        )

    train_dataset = make_dataset(
        data["X_train"], data["y_train"], args.batch_size,
        shuffle=True, seed=args.seed
    )
    val_dataset = make_dataset(
        data["X_val"], data["y_val"], args.batch_size
    )
    test_dataset = make_dataset(
        data["X_test"], data["y_test"], args.batch_size
    )

    model = build_model()
    model.summary()

    model_path = output_dir / "character_model.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1
        )
    ]

    print("\nStarting model training...")
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=args.epochs,
        callbacks=callbacks
    )

    model.save(model_path)
    save_training_curves(history, output_dir)
    save_history_csv(history, output_dir / "training_history.csv")
    evaluate_and_save(model, test_dataset, output_dir)

    interface = {
        "model_file": "character_model.keras",
        "input_shape": [IMAGE_SIZE, IMAGE_SIZE, CHANNELS],
        "input_color_mode": "grayscale",
        "input_background": "black",
        "input_character": "white",
        "input_pixel_range": [0, 255],
        "preprocessing": "grayscale; aspect-ratio-preserving resize; centered black padding",
        "class_names": CLASS_NAMES,
        "output_shape": [NUM_CLASSES],
        "output": "softmax probabilities in class_names order",
        "decode_rule": "character = class_names[argmax(probabilities)]"
    }
    with (output_dir / "model_interface.json").open("w", encoding="utf-8") as file:
        json.dump(interface, file, indent=4, ensure_ascii=False)

    print("\nTraining completed.")
    print(f"Model: {model_path.resolve()}")
    print(f"Results: {output_dir.resolve()}")


if __name__ == "__main__":
    main()

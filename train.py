import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from dataset import load_data


CLASS_NAMES = [
    "0", "1", "2", "3", "4",
    "5", "6", "7", "8", "9",
    "A", "B", "C", "D", "E",
    "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O",
    "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y",
    "Z"
]

IMAGE_HEIGHT = 32
IMAGE_WIDTH = 32
CHANNELS = 1
NUM_CLASSES = len(CLASS_NAMES)
AUTOTUNE = tf.data.AUTOTUNE


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="training_output")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def validate_data(data):
    required_keys = [
        "X_train", "y_train",
        "X_val", "y_val",
        "X_test", "y_test",
        "CLASS_NAMES"
    ]

    missing_keys = [key for key in required_keys if key not in data]
    if missing_keys:
        raise KeyError(f"dataset.load_data() is missing required keys: {missing_keys}")

    class_names = list(data["CLASS_NAMES"])
    if class_names != CLASS_NAMES:
        raise ValueError(
            f"Invalid class order. Expected {CLASS_NAMES}, but received {class_names}"
        )

    checked = {}

    for split in ("train", "val", "test"):
        images = np.asarray(data[f"X_{split}"])
        labels = np.asarray(data[f"y_{split}"])

        if images.ndim != 4 or images.shape[1:] != (
            IMAGE_HEIGHT, IMAGE_WIDTH, CHANNELS
        ):
            raise ValueError(
                f"X_{split} must have shape (N, 32, 32, 1), but received {images.shape}"
            )

        if labels.ndim != 1:
            raise ValueError(
                f"y_{split} must have shape (N,), but received {labels.shape}"
            )

        if len(images) == 0:
            raise ValueError(f"The {split} dataset is empty.")

        if len(images) != len(labels):
            raise ValueError(
                f"{split} image and label counts do not match: "
                f"{len(images)} != {len(labels)}"
            )

        if not np.issubdtype(labels.dtype, np.integer):
            raise TypeError(
                f"y_{split} must contain integer labels, received {labels.dtype}"
            )

        if np.min(labels) < 0 or np.max(labels) >= NUM_CLASSES:
            raise ValueError(f"y_{split} labels must be in the range 0 to 35.")

        if np.min(images) < 0 or np.max(images) > 255:
            raise ValueError(
                f"X_{split} pixel values must be in the range 0 to 255."
            )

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
        shape=(IMAGE_HEIGHT, IMAGE_WIDTH, CHANNELS),
        name="character_image"
    )

    x = tf.keras.layers.Rescaling(1.0 / 255.0, name="normalization")(inputs)
    x = tf.keras.layers.RandomRotation(0.04, name="random_rotation")(x)
    x = tf.keras.layers.RandomTranslation(
        height_factor=0.05,
        width_factor=0.05,
        name="random_translation"
    )(x)
    x = tf.keras.layers.RandomZoom(0.05, name="random_zoom")(x)

    x = tf.keras.layers.Conv2D(
        32, (3, 3), padding="same", activation="relu"
    )(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    x = tf.keras.layers.Conv2D(
        64, (3, 3), padding="same", activation="relu"
    )(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    x = tf.keras.layers.Conv2D(
        128, (3, 3), padding="same", activation="relu"
    )(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.30)(x)

    outputs = tf.keras.layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="character_probabilities"
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="license_plate_character_cnn"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def save_training_curves(history, output_dir):
    epochs = range(1, len(history.history["accuracy"]) + 1)

    plt.figure()
    plt.plot(epochs, history.history["accuracy"], label="Training Accuracy")
    plt.plot(epochs, history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "training_accuracy.png", dpi=150)
    plt.close()

    plt.figure()
    plt.plot(epochs, history.history["loss"], label="Training Loss")
    plt.plot(epochs, history.history["val_loss"], label="Validation Loss")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "training_loss.png", dpi=150)
    plt.close()


def save_history_csv(history, output_path):
    keys = list(history.history.keys())

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch"] + keys)

        for index in range(len(history.history[keys[0]])):
            writer.writerow(
                [index + 1] + [
                    history.history[key][index] for key in keys
                ]
            )


def evaluate_and_save(model, test_ds, output_dir):
    loss, accuracy = model.evaluate(test_ds, verbose=1)

    true_labels = []
    predicted_labels = []

    for images, labels in test_ds:
        probabilities = model.predict(images, verbose=0)
        predictions = np.argmax(probabilities, axis=1)
        true_labels.extend(labels.numpy().tolist())
        predicted_labels.extend(predictions.tolist())

    matrix = tf.math.confusion_matrix(
        true_labels,
        predicted_labels,
        num_classes=NUM_CLASSES
    ).numpy()

    with open(
        output_dir / "confusion_matrix.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["Actual/Predicted"] + CLASS_NAMES)

        for index, row in enumerate(matrix):
            writer.writerow([CLASS_NAMES[index]] + row.tolist())

    per_class = {}

    for index, character in enumerate(CLASS_NAMES):
        total = int(np.sum(matrix[index]))
        correct = int(matrix[index, index])
        per_class[character] = {
            "correct": correct,
            "total": total,
            "accuracy": (correct / total) if total else None
        }

    metrics = {
        "test_loss": float(loss),
        "test_accuracy": float(accuracy),
        "number_of_test_images": len(true_labels),
        "class_names": CLASS_NAMES,
        "per_class_accuracy": per_class
    }

    with open(
        output_dir / "test_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)

    print("\n===== Test Set Evaluation =====")
    print(f"Test loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy:.4%}")
    print(f"Test images: {len(true_labels)}")
    print("Detailed per-class results: test_metrics.json")

    return metrics


def main():
    args = parse_arguments()

    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive integers.")

    tf.keras.utils.set_random_seed(args.seed)
    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data from dataset.py...")
    raw_data = load_data()
    data = validate_data(raw_data)

    print("===== Dataset Information =====")
    print("X_train:", data["X_train"].shape, data["X_train"].dtype)
    print("y_train:", data["y_train"].shape, data["y_train"].dtype)
    print("X_val:", data["X_val"].shape, data["X_val"].dtype)
    print("y_val:", data["y_val"].shape, data["y_val"].dtype)
    print("X_test:", data["X_test"].shape, data["X_test"].dtype)
    print("y_test:", data["y_test"].shape, data["y_test"].dtype)
    print("CLASS_NAMES:", CLASS_NAMES)

    train_ds = make_dataset(
        data["X_train"],
        data["y_train"],
        args.batch_size,
        shuffle=True,
        seed=args.seed
    )

    validation_ds = make_dataset(
        data["X_val"],
        data["y_val"],
        args.batch_size
    )

    test_ds = make_dataset(
        data["X_test"],
        data["y_test"],
        args.batch_size
    )

    model = build_model()
    model.summary()

    model_path = output_dir / "character_model.keras"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6
        )
    ]

    print("\n===== Model Training =====")

    history = model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=args.epochs,
        callbacks=callbacks
    )

    model.save(model_path)

    save_training_curves(history, output_dir)
    save_history_csv(history, output_dir / "training_history.csv")

    interface = {
        "model_file": "character_model.keras",
        "input_shape": [IMAGE_HEIGHT, IMAGE_WIDTH, CHANNELS],
        "input_color_mode": "grayscale",
        "input_pixel_range": [0, 255],
        "class_names": CLASS_NAMES,
        "output": "36 softmax probabilities in class_names order",
        "decode_rule": (
            "predicted_index = argmax(probabilities); "
            "character = class_names[predicted_index]"
        )
    }

    with open(
        output_dir / "model_interface.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(interface, file, indent=4, ensure_ascii=False)

    evaluate_and_save(model, test_ds, output_dir)

    print("\nTraining completed.")
    print(f"Model saved to: {model_path.resolve()}")


if __name__ == "__main__":
    main()

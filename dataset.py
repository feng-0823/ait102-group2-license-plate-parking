from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import train_test_split


CLASS_NAMES = [str(i) for i in range(10)] + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
CHAR_TO_LABEL = {name: index for index, name in enumerate(CLASS_NAMES)}

IMAGE_SIZE = 32
CHANNELS = 1
RANDOM_STATE = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

BASE_DIR = Path(__file__).resolve().parent
RAW_ROOT = BASE_DIR / "raw_data"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def preprocess_image(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None

    height, width = image.shape
    if height == 0 or width == 0:
        return None

    scale = min(IMAGE_SIZE / width, IMAGE_SIZE / height)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    )

    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    x_offset = (IMAGE_SIZE - new_width) // 2
    y_offset = (IMAGE_SIZE - new_height) // 2
    canvas[y_offset:y_offset + new_height, x_offset:x_offset + new_width] = resized

    if int(canvas.max()) == int(canvas.min()):
        return None

    return canvas[..., np.newaxis]


def augment_image(image, rng):
    image_float = image.astype(np.float32)
    brightness = rng.uniform(0.85, 1.15)
    augmented = np.clip(image_float * brightness, 0, 255)
    return augmented.astype(np.uint8)


def load_raw_data(raw_root=RAW_ROOT):
    raw_root = Path(raw_root)
    if not raw_root.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {raw_root}\n"
            "Create raw_data and place one folder for each of the 36 classes."
        )

    images = []
    labels = []
    class_counts = {}

    for class_name in CLASS_NAMES:
        class_dir = raw_root / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")

        valid_count = 0
        files = sorted(
            path for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        for image_path in files:
            image = preprocess_image(image_path)
            if image is None:
                print(f"[Warning] Skipped unreadable or blank image: {image_path}")
                continue

            images.append(image)
            labels.append(CHAR_TO_LABEL[class_name])
            valid_count += 1

        class_counts[class_name] = valid_count

    insufficient = {
        name: count for name, count in class_counts.items() if count < 7
    }
    if insufficient:
        details = ", ".join(f"{name}: {count}" for name, count in insufficient.items())
        raise ValueError(
            "Each class needs at least 7 valid images for stratified "
            f"70/15/15 splitting. Insufficient classes: {details}"
        )

    X = np.asarray(images, dtype=np.uint8)
    y = np.asarray(labels, dtype=np.int64)
    return X, y, class_counts


def split_data(images, labels):
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        images,
        labels,
        test_size=TEST_RATIO,
        stratify=labels,
        random_state=RANDOM_STATE
    )

    validation_fraction = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=validation_fraction,
        stratify=y_train_val,
        random_state=RANDOM_STATE
    )

    return X_train, y_train, X_val, y_val, X_test, y_test


def augment_training_data(images, labels, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    augmented_images = np.stack(
        [augment_image(image, rng) for image in images],
        axis=0
    )
    augmented_labels = labels.copy()

    X_train = np.concatenate((images, augmented_images), axis=0)
    y_train = np.concatenate((labels, augmented_labels), axis=0)
    return X_train, y_train


def load_data(seed=RANDOM_STATE):
    images, labels, class_counts = load_raw_data()
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(images, labels)
    X_train, y_train = augment_training_data(X_train, y_train, seed=seed)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "CLASS_NAMES": CLASS_NAMES.copy(),
        "class_counts": class_counts
    }


if __name__ == "__main__":
    data = load_data()
    print("\n===== Dataset Summary =====")
    for split in ("train", "val", "test"):
        X = data[f"X_{split}"]
        y = data[f"y_{split}"]
        print(
            f"{split:>5}: X={X.shape}, y={y.shape}, "
            f"image_dtype={X.dtype}, label_dtype={y.dtype}"
        )
    print("\nOriginal valid image counts:")
    for name, count in data["class_counts"].items():
        print(f"{name}: {count}")

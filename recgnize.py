import numpy as np
import tensorflow as tf

# ========== FROM train.py / model_interface.json 成员2输出接口 ==========
IMAGE_HEIGHT = 32
IMAGE_WIDTH = 32
CHANNELS = 1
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
CONFIDENCE_THRESHOLD = 0.75  # 低于该置信度标记为需要人工复核
MODEL_PATH = "training_output/character_model.keras"
# ========================================================================

_model = None


def load_recognize_model():
    """Load trained keras character model, call once at startup."""
    global _model
    if _model is None:
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model


def recognize_char_image(char_image: np.ndarray):
    """
    Recognize single cropped character image from member‑3 preprocess.py
    :param char_image: np.ndarray shape (32,32) grayscale, pixel range 0‑255
    :return: predicted_char(str), confidence(float 0~1)
    """
    model = load_recognize_model()
    # reshape to model input shape (1, H, W, C)
    img_input = char_image.astype(np.float32).reshape((1, IMAGE_HEIGHT, IMAGE_WIDTH, CHANNELS))
    prob_array = model.predict(img_input, verbose=0)[0]
    pred_idx = int(np.argmax(prob_array))
    pred_char = CLASS_NAMES[pred_idx]
    confidence = float(prob_array[pred_idx])
    return pred_char, confidence


def recognize_plate(char_image_list: list[np.ndarray]):
    """
    Main entry point: receive list of cropped single‑char images from preprocess.py
    :param char_image_list: list of np.ndarray(32,32), left‑to‑right character tiles
    :return:
        plate_str: complete license‑plate string
        confidences: list[float], confidence for each character
        review_indices: list[int], positions needing human review (conf < threshold)
    """
    plate_chars = []
    confidences = []
    review_indices = []

    for idx, one_char_img in enumerate(char_image_list):
        char, conf = recognize_char_image(one_char_img)
        plate_chars.append(char)
        confidences.append(conf)
        if conf < CONFIDENCE_THRESHOLD:
            review_indices.append(idx)

    plate_str = "".join(plate_chars)
    return plate_str, confidences, review_indices


if __name__ == "__main__":
    # Skeleton test placeholder, no real test images now
    print("recognize.py skeleton loaded.")
    print("Interface: recognize_plate(char_image_list) -> plate_str, confidences, review_indices")
    print(f"Expect input char image shape=({IMAGE_HEIGHT},{IMAGE_WIDTH}), grayscale 0‑255")
    print(f"Class count: {len(CLASS_NAMES)}, threshold={CONFIDENCE_THRESHOLD}")

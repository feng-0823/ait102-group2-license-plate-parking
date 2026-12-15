# -*- coding: utf-8 -*-
"""
成员 04 —— AI 字符识别 (Character Recognition)
职责：加载成员2的模型 → 成员3分割的字符逐个预测 → 拼接车牌号给成员5
对外主接口：recognize_plate(char_images) -> (车牌字符串, [(字符, 置信度), ...])
"""
import os
import json
import numpy as np

# 兜底默认值（与成员2 train.py 一致），找不到 model_interface.json 时才用
_DEFAULT_CLASS_NAMES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")  # 数字在前
_DEFAULT_INPUT_SHAPE = [32, 32, 1]
_DEFAULT_PIXEL_RANGE = [0, 255]

_HERE = os.path.dirname(os.path.abspath(__file__))
_CANDIDATE_DIRS = [os.path.join(_HERE, "training_output"), _HERE]

def _find_file(name):
    for d in _CANDIDATE_DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return None

_model = None
_interface = None

def load_interface(interface_path=None):
    """读成员2导出的 model_interface.json 作为唯一真源，避免训练-推理漂移。"""
    global _interface
    if _interface is not None:
        return _interface
    path = interface_path or _find_file("model_interface.json")
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            _interface = json.load(f)
    else:
        _interface = {
            "model_file": "character_model.keras",
            "input_shape": list(_DEFAULT_INPUT_SHAPE),
            "input_pixel_range": list(_DEFAULT_PIXEL_RANGE),
            "class_names": list(_DEFAULT_CLASS_NAMES),
        }
    return _interface

# 模块级配置：全部由契约派生
_interface = load_interface()
CLASS_NAMES = "".join(_interface["class_names"])
IMAGE_HEIGHT, IMAGE_WIDTH, CHANNELS = _interface["input_shape"]
NUM_CLASSES = len(_interface["class_names"])
PIXEL_RANGE = tuple(_interface.get("input_pixel_range", _DEFAULT_PIXEL_RANGE))

def _get_keras():
    try:
        from tensorflow import keras          # 正式环境（成员2已装TensorFlow）
        return keras
    except ImportError:
        import keras                          # 回退：独立keras
        return keras

def load_model(model_path=None):
    """加载Keras模型，带缓存。"""
    global _model
    if _model is not None:
        return _model
    if model_path is None:
        model_file = load_interface().get("model_file", "character_model.keras")
        model_path = _find_file(model_file)
        if model_path is None:
            raise FileNotFoundError(
                f"找不到模型文件：{model_file}\n"
                f"请确认成员2已运行 train.py 并在 training_output/ 下生成了模型。")
    keras = _get_keras()
    _model = keras.models.load_model(model_path)
    return _model

def _restore_to_255(gray):
    """容错：成员3若传了已归一化[0,1]的浮点图，自动还原回[0,255]。"""
    if gray.dtype.kind == "f" and gray.size > 0:
        if float(gray.max()) <= 1.0:
            gray = gray * 255.0
    return gray

def preprocess_char_image(img):
    """
    成员3只需传原始分割图，归一化和通道维度都由这里统一处理。
    兼容：灰度/彩色、(H,W)/(H,W,3)/(1,H,W,1)等、[0,255]或[0,1]
    输出：(1, 32, 32, 1) float32
    注意：成员2模型内部已有 Rescaling(1/255)，这里**不除以255**，避免二次缩放。
    """
    if img is None:
        raise ValueError("收到空的字符图像 (None)。")
    if not isinstance(img, np.ndarray):
        raise TypeError(f"字符图像应为 numpy.ndarray，实际收到 {type(img)}。")
    import cv2

    arr = np.squeeze(img)                      # 清掉多余的1维
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)

    if arr.ndim == 3:                          # 统一转灰度
        if arr.shape[-1] == 1:
            gray = arr[..., 0]
        elif arr.shape[-1] == 3:
            gray = cv2.cvtColor(arr.astype(np.float32), cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError(f"通道数异常：{arr.shape[-1]}")
    elif arr.ndim == 2:
        gray = arr
    else:
        raise ValueError(f"维度异常：{arr.shape}")

    if gray.size == 0:
        gray = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.uint8)

    gray = _restore_to_255(gray)               # [0,1] → 还原 [0,255]
    gray = cv2.resize(gray, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)

    lo, hi = float(PIXEL_RANGE[0]), float(PIXEL_RANGE[1])
    arr = gray.astype(np.float32)
    if (lo, hi) != (0.0, 255.0):
        arr = arr / 255.0 * (hi - lo) + lo

    if CHANNELS == 1:
        arr = arr[..., np.newaxis]             # 加通道维
    else:
        arr = np.stack([arr] * CHANNELS, axis=-1)
    arr = arr[np.newaxis, ...]                 # 加batch维 → (1,H,W,C)
    return arr

def predict_char(img, model=None):
    """识别单个字符 → (字符, 置信度)"""
    if model is None:
        model = load_model()
    x = preprocess_char_image(img)
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    char = CLASS_NAMES[idx] if 0 <= idx < NUM_CLASSES else "?"
    return char, conf

def recognize_plate(char_images, model=None):
    """
    识别整张车牌（成员3已分割好的字符列表，从左到右）。
    返回：(车牌字符串, [(字符, 置信度), ...])
    """
    if model is None:
        model = load_model()
    if not char_images:
        return "", []
    plate_chars, details = [], []
    for img in char_images:
        try:
            char, conf = predict_char(img, model=model)
        except Exception as e:
            char, conf = "?", 0.0
            print(f"[recognize] 单字符识别异常，已用'?'占位：{e}")
        plate_chars.append(char)
        details.append((char, conf))
    return "".join(plate_chars), details

"""
AI 车牌识别与停车管理系统 - 软件图形界面原型 (gui_v1.py)
课程: XMUM AIT102 Python and TensorFlow Programming
负责模块: 成员 05 - 软件图形界面 (GUI Development)

全组统一数据与模型接口标准:
1. 字符范围: A-Z 和 0-9，共 36 类
2. 图片尺寸: 32 x 32 pixels
3. 图片颜色: Grayscale (灰度图)
4. 数据集划分: Training 70%、Validation 15%、Testing 15%
5. 标签顺序: 0-9，然后 A-Z (索引 0..9 -> '0'..'9', 索引 10..35 -> 'A'..'Z')
6. 模型输入: 32 x 32 x 1 (模型文件: character_model.keras)
7. 模型输出: 36 个类别的 Softmax 概率

说明:
本文件为成员 05 的 v1 可运行界面模型。当同目录下已存在成员 03 (preprocess.py)、
成员 04 (recognize.py) 和成员 06 (parking.py) 时自动优先接入真实模块；
若队友模块尚未放入目录，则自动启用符合上述 7 条统一标准的内置模拟后端 (Mock)，
支持直接上传本地图片或一键生成测试样图跑通完整业务闭环。
"""

import csv
import os
import re
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageTk

# ==============================================================================
# 1. 全组统一数据与模型接口常量 (成员 1、2、3、4、5 共同对齐标准)
# ==============================================================================
CLASS_LABELS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"  # 标签顺序: 0-9，然后 A-Z
NUM_CLASSES = len(CLASS_LABELS)                        # 36 类
CHAR_IMAGE_SIZE = (32, 32)                             # 32 x 32 pixels
MODEL_INPUT_SHAPE = (32, 32, 1)                        # 32 x 32 x 1 Grayscale
MODEL_FILENAME = "character_model.keras"               # 成员 2 导出的 Keras 模型文件名

LOW_CONFIDENCE_THRESHOLD = 0.85                        # 低置信度复核阈值 (85.0%)
CONFUSABLE_CHARS = {                                   # 易混字符对照提示表
    "0": "O",
    "O": "0",
    "1": "I",
    "I": "1",
    "8": "B",
    "B": "8",
    "2": "Z",
    "Z": "2",
    "5": "S",
    "S": "5",
}

PREVIEW_BOX_SIZE = (380, 120)                          # 原始车牌预览框尺寸
DEMO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_plates")
MOCK_CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "records_mock.csv")


# ==============================================================================
# 2. 尝试接入成员 03、04、06 的真实模块（未就绪时自动回退至内置标准 Mock）
# ==============================================================================
try:
    from preprocess import preprocess_plate as real_preprocess_plate
except ImportError:
    real_preprocess_plate = None

try:
    from recognize import recognize_plate as real_recognize_plate
except ImportError:
    real_recognize_plate = None

try:
    from parking import ParkingSystem as RealParkingSystem
except ImportError:
    RealParkingSystem = None


# ==============================================================================
# 3. 符合全组统一接口标准的辅助解码函数与内置 Mock 模拟后端
# ==============================================================================
def decode_softmax_vector(softmax_probs):
    """
    按照全组统一标签顺序 (0-9, 然后 A-Z) 解码单个字符的 36 维 Softmax 概率向量。
    返回: (预测字符, 最大概率置信度, 类别索引)
    """
    if len(softmax_probs) != NUM_CLASSES:
        raise ValueError(f"模型输出长度应为 {NUM_CLASSES}，实际收到 {len(softmax_probs)}")

    best_index = 0
    best_prob = float(softmax_probs[0])
    for idx in range(1, NUM_CLASSES):
        prob = float(softmax_probs[idx])
        if prob > best_prob:
            best_prob = prob
            best_index = idx

    predicted_char = CLASS_LABELS[best_index]
    return predicted_char, best_prob, best_index


def normalize_plate_text(raw_text):
    """清洗用户输入的车牌字符串：去除空格与常见分隔符，并统一转为大写。"""
    cleaned = raw_text.strip().upper()
    for sep in (" ", "-", "_", "·", "."):
        cleaned = cleaned.replace(sep, "")
    return cleaned


def is_valid_plate_text(plate_text):
    """校验车牌是否非空且仅由统一标准的 36 类字符 (0-9, A-Z) 组成。"""
    if not plate_text or len(plate_text) < 2 or len(plate_text) > 10:
        return False
    for ch in plate_text:
        if ch not in CLASS_LABELS:
            return False
    return True


def convert_char_item_to_pil(char_item):
    """
    将成员 03 分割出的 (32, 32, 1) 灰度字符数据统一转为 32x32 Pillow 'L' 灰度图，方便界面可视化。
    兼容 Pillow Image、NumPy ndarray (32,32,1)/(32,32) 以及三维嵌套 Python list。
    """
    if isinstance(char_item, Image.Image):
        return char_item.convert("L").resize(CHAR_IMAGE_SIZE)

    # 兼容 NumPy 数组（无需在未安装 numpy 的环境下强依赖导入）
    if hasattr(char_item, "shape") and hasattr(char_item, "tolist"):
        nested = char_item.tolist()
    elif isinstance(char_item, list):
        nested = char_item
    else:
        return None

    height = len(nested)
    width = len(nested[0]) if height > 0 else 0
    if height == 0 or width == 0:
        return None

    flat_pixels = []
    max_val = 0.0
    for r in range(height):
        for c in range(width):
            cell = nested[r][c]
            val = float(cell[0]) if isinstance(cell, (list, tuple)) else float(cell)
            if val > max_val:
                max_val = val
            flat_pixels.append(val)

    # 若数据已归一化至 0.0 ~ 1.0，则还原到 0 ~ 255 灰度显示
    scale = 255.0 if max_val <= 1.0 else 1.0
    byte_pixels = [max(0, min(255, int(round(v * scale)))) for v in flat_pixels]

    gray_img = Image.new("L", (width, height))
    gray_img.putdata(byte_pixels)
    if (width, height) != CHAR_IMAGE_SIZE:
        gray_img = gray_img.resize(CHAR_IMAGE_SIZE)
    return gray_img


def pil_gray_to_32x32x1_list(gray_pil_img):
    """将 32x32 的灰度图转换为 (32, 32, 1) 归一化浮点数组结构 (0.0~1.0)，模拟模型标准输入。"""
    resized = gray_pil_img.convert("L").resize(CHAR_IMAGE_SIZE)
    pixels = list(resized.getdata())
    tensor_32x32x1 = []
    for row_idx in range(CHAR_IMAGE_SIZE[1]):
        row_data = []
        for col_idx in range(CHAR_IMAGE_SIZE[0]):
            norm_val = pixels[row_idx * CHAR_IMAGE_SIZE[0] + col_idx] / 255.0
            row_data.append([norm_val])
        tensor_32x32x1.append(row_data)
    return tensor_32x32x1


def mock_preprocess_plate(image_path):
    """
    模拟成员 03 (preprocess.py):
    读取单行车牌图片 -> 转为 Grayscale -> 按横向顺序切出若干张 32x32x1 灰度字符图。
    """
    filename = os.path.basename(image_path).upper()
    if "FAIL" in filename or "BLUR" in filename:
        return {
            "success": False,
            "char_images": [],
            "error_message": "未检测到清晰字符轮廓，或字符严重粘连无法切分。请更换清晰的单行车牌图片重试。",
        }

    with Image.open(image_path) as raw_img:
        gray_plate = raw_img.convert("L")
        width, height = gray_plate.size

        # 根据文件名推断模拟切分字符数量（默认切 7 个字符位）
        stem = os.path.splitext(filename)[0]
        matched_tokens = re.findall(r"[A-Z0-9]{4,8}", stem.replace("DEMO_", "").replace("PLATE_", ""))
        target_plate = matched_tokens[0] if matched_tokens else "VAB1234"
        num_chars = len(target_plate)

        margin_x = int(width * 0.06)
        margin_y = int(height * 0.14)
        usable_w = max(num_chars * 8, width - 2 * margin_x)
        step_w = usable_w / num_chars

        char_tensors = []
        for i in range(num_chars):
            left = int(margin_x + i * step_w + step_w * 0.06)
            right = int(margin_x + (i + 1) * step_w - step_w * 0.06)
            top = margin_y
            bottom = max(top + 8, height - margin_y)
            crop_char = gray_plate.crop((left, top, right, bottom))
            # 保持比例嵌入 32x32 灰度画布，再转为 (32, 32, 1) 模型输入格式
            fitted_32 = ImageOps.pad(crop_char, CHAR_IMAGE_SIZE, color=20)
            char_tensors.append(pil_gray_to_32x32x1_list(fitted_32))

    return {
        "success": True,
        "char_images": char_tensors,
        "error_message": "",
        "_mock_hint_plate": target_plate,
    }


def mock_recognize_plate(char_images, hint_plate="VAB1234"):
    """
    模拟成员 04 (recognize.py):
    接收成员 03 传来的 (32, 32, 1) 灰度字符列表 -> 模拟 36 类 Softmax 概率输出 ->
    严格按 CLASS_LABELS ("0-9", 然后 "A-Z") 解码并生成置信度与易混/低置信度复核提示。
    """
    if not char_images:
        return {
            "success": False,
            "plate_text": "",
            "confidence": 0.0,
            "char_confidences": [],
            "needs_review": True,
            "review_notes": ["未收到有效的 32×32×1 字符图像数据"],
        }

    # 为每个 (32, 32, 1) 字符构造长度 36 的模拟 Softmax 概率分布（概率之和为 1.0）
    softmax_outputs = []
    for idx in range(len(char_images)):
        ch = hint_plate[idx] if idx < len(hint_plate) and hint_plate[idx] in CLASS_LABELS else "A"
        target_cls = CLASS_LABELS.index(ch)

        # 若属于易混字符，模拟稍低置信度（0.78~0.84），其余常规字符模拟高置信度（0.96~0.99）
        if ch in ("0", "O", "I"):
            main_prob = 0.79
        elif ch in ("1", "8", "B"):
            main_prob = 0.88
        else:
            main_prob = 0.985

        probs = [(1.0 - main_prob) / (NUM_CLASSES - 1)] * NUM_CLASSES
        probs[target_cls] = main_prob
        softmax_outputs.append(probs)

    # 使用统一的 0-9, A-Z 解码器逐字符解码
    decoded_chars = []
    char_confidences = []
    review_notes = []

    for pos, prob_vec in enumerate(softmax_outputs, start=1):
        pred_ch, conf, _ = decode_softmax_vector(prob_vec)
        decoded_chars.append(pred_ch)
        char_confidences.append(conf)

        reasons = []
        if conf < LOW_CONFIDENCE_THRESHOLD:
            reasons.append(f"置信度偏低 ({conf * 100:.1f}%)")
        if pred_ch in CONFUSABLE_CHARS:
            reasons.append(f"易与 '{CONFUSABLE_CHARS[pred_ch]}' 混淆")

        if reasons:
            review_notes.append(f"第 {pos} 位 '{pred_ch}': " + "，".join(reasons))

    plate_text = "".join(decoded_chars)
    avg_conf = sum(char_confidences) / len(char_confidences)

    return {
        "success": True,
        "plate_text": plate_text,
        "confidence": avg_conf,
        "char_confidences": char_confidences,
        "needs_review": len(review_notes) > 0,
        "review_notes": review_notes,
    }


class MockParkingSystem:
    """
    模拟成员 06 (parking.py):
    提供车辆入场、重复入场拦截、离场时长计算及 CSV 持久化恢复，供 GUI 独立运行测试。
    """

    TIME_FMT = "%Y-%m-%d %H:%M:%S"
    FIELDNAMES = ["plate", "entry_time", "exit_time", "duration", "status"]

    def __init__(self, csv_path=MOCK_CSV_PATH):
        self.csv_path = csv_path
        self.records = []
        self._load_from_csv()

    def _load_from_csv(self):
        self.records = []
        if not os.path.exists(self.csv_path):
            return
        try:
            with open(self.csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row.get("plate"):
                        self.records.append(
                            {
                                "plate": row.get("plate", ""),
                                "entry_time": row.get("entry_time", ""),
                                "exit_time": row.get("exit_time", ""),
                                "duration": row.get("duration", ""),
                                "status": row.get("status", "在场"),
                            }
                        )
        except OSError:
            self.records = []

    def _save_to_csv(self):
        with open(self.csv_path, mode="w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
            writer.writeheader()
            for rec in self.records:
                writer.writerow(rec)

    @staticmethod
    def _format_duration(seconds):
        total_sec = max(0, int(seconds))
        hours = total_sec // 3600
        minutes = (total_sec % 3600) // 60
        secs = total_sec % 60
        if hours > 0:
            return f"{hours}小时{minutes}分{secs}秒"
        if minutes > 0:
            return f"{minutes}分{secs}秒"
        return f"{secs}秒"

    def register_entry(self, plate_number):
        for rec in self.records:
            if rec["plate"] == plate_number and rec["status"] == "在场":
                return {
                    "success": False,
                    "message": f"登记拦截：车牌 {plate_number} 已于 {rec['entry_time']} 入场且尚未离场，请勿重复入场！",
                }

        now_str = datetime.now().strftime(self.TIME_FMT)
        new_record = {
            "plate": plate_number,
            "entry_time": now_str,
            "exit_time": "-",
            "duration": "-",
            "status": "在场",
        }
        self.records.insert(0, new_record)
        self._save_to_csv()
        return {
            "success": True,
            "message": f"入场成功：车牌 {plate_number} 已登记入场（时间：{now_str}）",
            "entry_time": now_str,
        }

    def register_exit(self, plate_number):
        target_rec = None
        for rec in self.records:
            if rec["plate"] == plate_number and rec["status"] == "在场":
                target_rec = rec
                break

        if target_rec is None:
            return {
                "success": False,
                "message": f"离场失败：当前场内未找到车牌 {plate_number} 的在场记录，请核对车牌号。",
            }

        now_dt = datetime.now()
        now_str = now_dt.strftime(self.TIME_FMT)
        try:
            entry_dt = datetime.strptime(target_rec["entry_time"], self.TIME_FMT)
            duration_str = self._format_duration((now_dt - entry_dt).total_seconds())
        except ValueError:
            duration_str = "计算异常"

        target_rec["exit_time"] = now_str
        target_rec["duration"] = duration_str
        target_rec["status"] = "已离场"
        self._save_to_csv()
        return {
            "success": True,
            "message": f"离场成功：车牌 {plate_number} 已离场，本次停车时长 {duration_str}",
            "exit_time": now_str,
            "duration": duration_str,
        }

    def query_records(self, plate_number=""):
        keyword = normalize_plate_text(plate_number)
        if not keyword:
            return list(self.records)
        matched = []
        for rec in self.records:
            if keyword in rec["plate"]:
                matched.append(rec)
        return matched

    def get_current_count(self):
        count = 0
        for rec in self.records:
            if rec["status"] == "在场":
                count += 1
        return count


def generate_demo_plate_image(sample_key):
    """
    在 demo_plates/ 目录下动态绘制单行裁剪车牌样图，方便无现成图片时立即测试界面全部流程。
    """
    os.makedirs(DEMO_DIR, exist_ok=True)
    presets = {
        "标准清晰车牌 (VAB1234)": ("DEMO_VAB1234.png", "VAB1234", False),
        "含前导零与易混字 (WXY0482)": ("DEMO_WXY0482.png", "WXY0482", False),
        "多处易混需复核 (JKL8I10)": ("DEMO_JKL8I10.png", "JKL8I10", False),
        "污损粘连分割失败样例": ("DEMO_FAIL_BLUR.png", "BLURRED", True),
    }
    filename, text_to_draw, is_failed = presets[sample_key]
    save_path = os.path.join(DEMO_DIR, filename)

    img = Image.new("RGB", (420, 120), color=(22, 30, 46))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((8, 8, 411, 111), radius=10, outline=(235, 240, 245), width=4, fill=(28, 38, 56))

    try:
        font = ImageFont.truetype("consolab.ttf", 58)
    except OSError:
        try:
            font = ImageFont.truetype("arialbd.ttf", 56)
        except OSError:
            font = ImageFont.load_default()

    if is_failed:
        # 绘制严重干扰横线与粘连块，直观展示失败样例
        draw.text((42, 32), "###??###", fill=(150, 155, 160), font=font)
        draw.line((20, 58, 400, 64), fill=(210, 210, 210), width=14)
        draw.line((35, 35, 385, 90), fill=(180, 180, 180), width=10)
    else:
        spaced = " ".join(list(text_to_draw))
        draw.text((34, 30), spaced, fill=(248, 250, 252), font=font)

    img.save(save_path)
    return save_path


# ==============================================================================
# 4. 成员 05 主界面类 (ParkingGUI)
# ==============================================================================
class ParkingGUI:
    """AI 车牌识别与停车管理系统 Tkinter 图形界面 (v1)"""

    COLOR_BG = "#F4F6F9"
    COLOR_CARD = "#FFFFFF"
    COLOR_PRIMARY = "#1E40AF"
    COLOR_SUCCESS = "#15803D"
    COLOR_WARNING = "#B45309"
    COLOR_ERROR = "#B91C1C"
    COLOR_MUTED = "#475569"

    def __init__(self, root):
        self.root = root
        self.root.title("AI 车牌识别与停车管理系统 (GUI v1)")
        self.root.geometry("1040x730")
        self.root.minsize(940, 670)
        self.root.configure(bg=self.COLOR_BG)

        # 运行状态与图像引用（必须保留 PhotoImage 引用防止被垃圾回收）
        self.current_image_path = None
        self.preview_photo = None
        self.char_thumb_photos = []
        self.last_mock_hint = "VAB1234"

        # 初始化停车管理后端（优先使用成员 06 的真实模块，否则使用内置 Mock CSV 模块）
        if RealParkingSystem is not None:
            self.parking_backend = RealParkingSystem()
            self.parking_mode_label = "parking.py"
        else:
            self.parking_backend = MockParkingSystem()
            self.parking_mode_label = "内置Mock(records_mock.csv)"

        self.vision_mode_label = (
            "preprocess.py + recognize.py"
            if (real_preprocess_plate is not None and real_recognize_plate is not None)
            else "内置36类Softmax模拟"
        )

        # Tkinter 绑定变量
        self.var_parked_count = tk.StringVar(value="当前在场车辆: 0 辆")
        self.var_file_name = tk.StringVar(value="当前文件: 未选择图片")
        self.var_raw_plate = tk.StringVar(value="-")
        self.var_confidence = tk.StringVar(value="-")
        self.var_confirmed_plate = tk.StringVar(value="")
        self.var_search_plate = tk.StringVar(value="")
        self.var_demo_choice = tk.StringVar(value="标准清晰车牌 (VAB1234)")
        self.var_status = tk.StringVar(
            value=f"就绪 | 识别管线: {self.vision_mode_label} | 停车模块: {self.parking_mode_label}"
        )

        self._setup_styles()
        self._build_layout()
        self._refresh_parking_views()

    def _setup_styles(self):
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        style.configure("Card.TLabelframe", background=self.COLOR_CARD, padding=10)
        style.configure(
            "Card.TLabelframe.Label",
            background=self.COLOR_CARD,
            foreground="#0F172A",
            font=("Microsoft YaHei UI", 10, "bold"),
        )
        style.configure("Primary.TButton", font=("Microsoft YaHei UI", 10, "bold"), padding=(10, 5))
        style.configure("Normal.TButton", font=("Microsoft YaHei UI", 9), padding=(8, 4))
        style.configure("Treeview", font=("Microsoft YaHei UI", 9), rowheight=26)
        style.configure("Treeview.Heading", font=("Microsoft YaHei UI", 9, "bold"))

    def _build_layout(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(2, weight=1)

        self._build_header_bar()
        self._build_middle_workspace()
        self._build_history_section()
        self._build_status_bar()

    def _build_header_bar(self):
        header = tk.Frame(self.root, bg=self.COLOR_PRIMARY, padx=18, pady=12)
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)

        title_box = tk.Frame(header, bg=self.COLOR_PRIMARY)
        title_box.grid(row=0, column=0, sticky="w")

        tk.Label(
            title_box,
            text="AI 车牌识别与停车管理系统",
            bg=self.COLOR_PRIMARY,
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 15, "bold"),
        ).pack(anchor="w")

        tk.Label(
            title_box,
            text="统一接口标准: 输入 32×32×1 Grayscale | 36 类 Softmax (0–9, 然后 A–Z) | 模型: character_model.keras",
            bg=self.COLOR_PRIMARY,
            fg="#DBEAFE",
            font=("Microsoft YaHei UI", 9),
        ).pack(anchor="w", pady=(2, 0))

        badge = tk.Label(
            header,
            textvariable=self.var_parked_count,
            bg="#EFF6FF",
            fg=self.COLOR_PRIMARY,
            font=("Microsoft YaHei UI", 12, "bold"),
            padx=14,
            pady=6,
        )
        badge.grid(row=0, column=1, sticky="e")

    def _build_middle_workspace(self):
        mid = tk.Frame(self.root, bg=self.COLOR_BG, padx=14, pady=10)
        mid.grid(row=1, column=0, sticky="ew")
        mid.columnconfigure(0, weight=11)
        mid.columnconfigure(1, weight=12)

        # ---------------- 左侧: 1. 车牌图片上传与分割预览 ----------------
        left_card = ttk.LabelFrame(mid, text=" 1. 车牌图片上传与 32×32 灰度字符预览 ", style="Card.TLabelframe")
        left_card.grid(row=0, column=0, rowspan=2, sticky="nsew", padx=(0, 8))
        left_card.columnconfigure(0, weight=1)

        preview_container = tk.Frame(
            left_card,
            bg="#E2E8F0",
            width=PREVIEW_BOX_SIZE[0],
            height=PREVIEW_BOX_SIZE[1],
            highlightbackground="#CBD5E1",
            highlightthickness=1,
        )
        preview_container.grid(row=0, column=0, pady=(2, 6))
        preview_container.grid_propagate(False)
        preview_container.columnconfigure(0, weight=1)
        preview_container.rowconfigure(0, weight=1)

        self.lbl_image_preview = tk.Label(
            preview_container,
            text="请点击下方【上传车牌图片】\n或选择【测试样图】加载已裁剪的单行车牌",
            bg="#E2E8F0",
            fg=self.COLOR_MUTED,
            font=("Microsoft YaHei UI", 9),
            justify="center",
        )
        self.lbl_image_preview.grid(row=0, column=0, sticky="nsew")

        tk.Label(
            left_card,
            textvariable=self.var_file_name,
            bg=self.COLOR_CARD,
            fg=self.COLOR_MUTED,
            font=("Microsoft YaHei UI", 9),
            anchor="w",
        ).grid(row=1, column=0, sticky="ew", pady=(0, 6))

        btn_row = tk.Frame(left_card, bg=self.COLOR_CARD)
        btn_row.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        ttk.Button(btn_row, text="上传车牌图片", style="Primary.TButton", command=self.on_upload_image).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(btn_row, text="清除 / 重置", style="Normal.TButton", command=self.on_clear_reset).pack(
            side="left"
        )

        # 快速演示样图加载栏（方便当前无数据集图片时一键自测正常/易混/失败场景）
        demo_bar = tk.Frame(left_card, bg="#F8FAFC", padx=8, pady=6, highlightbackground="#E2E8F0", highlightthickness=1)
        demo_bar.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        tk.Label(demo_bar, text="快速测试样图:", bg="#F8FAFC", fg=self.COLOR_MUTED, font=("Microsoft YaHei UI", 9)).pack(
            side="left", padx=(0, 6)
        )
        demo_combo = ttk.Combobox(
            demo_bar,
            textvariable=self.var_demo_choice,
            state="readonly",
            width=22,
            values=[
                "标准清晰车牌 (VAB1234)",
                "含前导零与易混字 (WXY0482)",
                "多处易混需复核 (JKL8I10)",
                "污损粘连分割失败样例",
            ],
        )
        demo_combo.pack(side="left", padx=(0, 6))
        ttk.Button(demo_bar, text="加载样图", style="Normal.TButton", command=self.on_load_demo_plate).pack(side="left")

        # 32x32 灰度字符切分可视化条
        tk.Label(
            left_card,
            text="分割字符小图预览 (统一规格 32×32 Grayscale，从左到右排序):",
            bg=self.COLOR_CARD,
            fg="#1E293B",
            font=("Microsoft YaHei UI", 9),
            anchor="w",
        ).grid(row=4, column=0, sticky="ew", pady=(2, 4))

        self.char_strip_frame = tk.Frame(
            left_card, bg="#F8FAFC", height=62, padx=6, pady=6, highlightbackground="#E2E8F0", highlightthickness=1
        )
        self.char_strip_frame.grid(row=5, column=0, sticky="ew")
        self._render_empty_char_strip()

        # ---------------- 右上: 2. AI 识别与人工校对 ----------------
        rec_card = ttk.LabelFrame(mid, text=" 2. AI 字符识别与人工校对 ", style="Card.TLabelframe")
        rec_card.grid(row=0, column=1, sticky="nsew", pady=(0, 8))
        rec_card.columnconfigure(1, weight=1)

        rec_btn_row = tk.Frame(rec_card, bg=self.COLOR_CARD)
        rec_btn_row.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        ttk.Button(rec_btn_row, text="开始识别", style="Primary.TButton", command=self.on_recognize).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(rec_btn_row, text="重新识别", style="Normal.TButton", command=self.on_re_recognize).pack(
            side="left"
        )

        tk.Label(rec_card, text="模型识别结果:", bg=self.COLOR_CARD, font=("Microsoft YaHei UI", 10)).grid(
            row=1, column=0, sticky="w", pady=2
        )
        tk.Label(
            rec_card,
            textvariable=self.var_raw_plate,
            bg=self.COLOR_CARD,
            fg="#0F172A",
            font=("Consolas", 13, "bold"),
        ).grid(row=1, column=1, sticky="w", padx=8, pady=2)

        tk.Label(rec_card, text="平均置信度:", bg=self.COLOR_CARD, font=("Microsoft YaHei UI", 10)).grid(
            row=2, column=0, sticky="w", pady=2
        )
        tk.Label(
            rec_card,
            textvariable=self.var_confidence,
            bg=self.COLOR_CARD,
            fg="#0F172A",
            font=("Consolas", 11, "bold"),
        ).grid(row=2, column=1, sticky="w", padx=8, pady=2)

        tk.Label(rec_card, text="复核提醒:", bg=self.COLOR_CARD, font=("Microsoft YaHei UI", 10)).grid(
            row=3, column=0, sticky="nw", pady=4
        )
        self.lbl_review_notice = tk.Label(
            rec_card,
            text="等待识别...",
            bg="#F8FAFC",
            fg=self.COLOR_MUTED,
            font=("Microsoft YaHei UI", 9),
            justify="left",
            anchor="w",
            wraplength=360,
            padx=8,
            pady=5,
        )
        self.lbl_review_notice.grid(row=3, column=1, sticky="ew", padx=8, pady=4)

        tk.Label(
            rec_card,
            text="确认车牌号码:",
            bg=self.COLOR_CARD,
            fg="#0F172A",
            font=("Microsoft YaHei UI", 10, "bold"),
        ).grid(row=4, column=0, sticky="w", pady=(8, 2))

        entry_box = tk.Frame(rec_card, bg=self.COLOR_CARD)
        entry_box.grid(row=4, column=1, sticky="ew", padx=8, pady=(8, 2))
        self.entry_confirmed_plate = tk.Entry(
            entry_box,
            textvariable=self.var_confirmed_plate,
            font=("Consolas", 15, "bold"),
            width=16,
            fg="#0F172A",
            bg="#FFFBEB",
            relief="solid",
            bd=1,
        )
        self.entry_confirmed_plate.pack(side="left", padx=(0, 8))
        tk.Label(
            entry_box,
            text="(可手动修改，仅限 0–9 与 A–Z)",
            bg=self.COLOR_CARD,
            fg=self.COLOR_MUTED,
            font=("Microsoft YaHei UI", 8),
        ).pack(side="left")

        # ---------------- 右下: 3. 车辆进出登记 ----------------
        park_card = ttk.LabelFrame(mid, text=" 3. 车辆进出登记 ", style="Card.TLabelframe")
        park_card.grid(row=1, column=1, sticky="nsew")
        park_card.columnconfigure(0, weight=1)

        park_btns = tk.Frame(park_card, bg=self.COLOR_CARD)
        park_btns.grid(row=0, column=0, sticky="w", pady=(2, 8))

        tk.Button(
            park_btns,
            text="车辆进入 (入场登记)",
            command=self.on_vehicle_entry,
            bg="#15803D",
            fg="#FFFFFF",
            activebackground="#166534",
            activeforeground="#FFFFFF",
            font=("Microsoft YaHei UI", 10, "bold"),
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="left", padx=(0, 12))

        tk.Button(
            park_btns,
            text="车辆离开 (离场结算)",
            command=self.on_vehicle_exit,
            bg="#0369A1",
            fg="#FFFFFF",
            activebackground="#075985",
            activeforeground="#FFFFFF",
            font=("Microsoft YaHei UI", 10, "bold"),
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="left")

        self.lbl_parking_feedback = tk.Label(
            park_card,
            text="操作反馈: 请先确认车牌号码，再选择【车辆进入】或【车辆离开】。",
            bg="#F8FAFC",
            fg=self.COLOR_MUTED,
            font=("Microsoft YaHei UI", 9),
            anchor="w",
            justify="left",
            wraplength=450,
            padx=8,
            pady=6,
        )
        self.lbl_parking_feedback.grid(row=1, column=0, sticky="ew")

    def _build_history_section(self):
        hist_outer = tk.Frame(self.root, bg=self.COLOR_BG, padx=14)
        hist_outer.grid(row=2, column=0, sticky="nsew", pady=(0, 8))
        hist_outer.columnconfigure(0, weight=1)
        hist_outer.rowconfigure(0, weight=1)

        hist_card = ttk.LabelFrame(hist_outer, text=" 4. 停车历史记录查询 ", style="Card.TLabelframe")
        hist_card.grid(row=0, column=0, sticky="nsew")
        hist_card.columnconfigure(0, weight=1)
        hist_card.rowconfigure(1, weight=1)

        search_bar = tk.Frame(hist_card, bg=self.COLOR_CARD)
        search_bar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))

        tk.Label(search_bar, text="按车牌号查询:", bg=self.COLOR_CARD, font=("Microsoft YaHei UI", 9)).pack(
            side="left", padx=(0, 6)
        )
        search_entry = ttk.Entry(search_bar, textvariable=self.var_search_plate, width=18, font=("Consolas", 11))
        search_entry.pack(side="left", padx=(0, 8))
        search_entry.bind("<Return>", lambda _event: self.on_search_records())

        ttk.Button(search_bar, text="查询记录", style="Normal.TButton", command=self.on_search_records).pack(
            side="left", padx=(0, 6)
        )
        ttk.Button(search_bar, text="显示全部", style="Normal.TButton", command=self.on_show_all_records).pack(
            side="left"
        )

        columns = ("plate", "entry_time", "exit_time", "duration", "status")
        self.tree_records = ttk.Treeview(hist_card, columns=columns, show="headings", height=7)

        headings = [
            ("plate", "车牌号", 130),
            ("entry_time", "入场时间", 200),
            ("exit_time", "离场时间", 200),
            ("duration", "停车时长", 160),
            ("status", "当前状态", 110),
        ]
        for col_id, col_title, col_width in headings:
            self.tree_records.heading(col_id, text=col_title)
            self.tree_records.column(col_id, width=col_width, anchor="center")

        self.tree_records.tag_configure("parked", foreground="#15803D")
        self.tree_records.tag_configure("exited", foreground="#475569")

        scrollbar = ttk.Scrollbar(hist_card, orient="vertical", command=self.tree_records.yview)
        self.tree_records.configure(yscrollcommand=scrollbar.set)

        self.tree_records.grid(row=1, column=0, sticky="nsew")
        scrollbar.grid(row=1, column=1, sticky="ns")

    def _build_status_bar(self):
        status_frame = tk.Frame(self.root, bg="#E2E8F0", padx=14, pady=5)
        status_frame.grid(row=3, column=0, sticky="ew")
        self.lbl_status_bar = tk.Label(
            status_frame,
            textvariable=self.var_status,
            bg="#E2E8F0",
            fg="#1E293B",
            font=("Microsoft YaHei UI", 9),
            anchor="w",
        )
        self.lbl_status_bar.pack(fill="x")

    # ==========================================================================
    # 5. 界面刷新与通用辅助方法
    # ==========================================================================
    def _set_status(self, message):
        self.var_status.set(message)

    def _render_empty_char_strip(self):
        for child in self.char_strip_frame.winfo_children():
            child.destroy()
        self.char_thumb_photos = []
        tk.Label(
            self.char_strip_frame,
            text="尚未执行字符分割（点击【开始识别】后在此展示 32×32 灰度字符切图）",
            bg="#F8FAFC",
            fg=self.COLOR_MUTED,
            font=("Microsoft YaHei UI", 8),
        ).pack(anchor="w", pady=10)

    def _render_char_thumbnails(self, char_images):
        for child in self.char_strip_frame.winfo_children():
            child.destroy()
        self.char_thumb_photos = []

        for idx, item in enumerate(char_images, start=1):
            pil_gray = convert_char_item_to_pil(item)
            if pil_gray is None:
                continue
            # 保持像素边缘清晰放大至 36x36 供肉眼核对 32x32 灰度输入质量
            enlarged = pil_gray.resize((36, 36), Image.Resampling.NEAREST)
            photo = ImageTk.PhotoImage(enlarged)
            self.char_thumb_photos.append(photo)

            cell = tk.Frame(self.char_strip_frame, bg="#F8FAFC", padx=3)
            cell.pack(side="left")
            tk.Label(cell, image=photo, bg="#000000", bd=1, relief="solid").pack()
            tk.Label(cell, text=f"#{idx}", bg="#F8FAFC", fg=self.COLOR_MUTED, font=("Consolas", 8)).pack()

    def _load_image_into_preview(self, file_path):
        try:
            with Image.open(file_path) as img:
                contained = ImageOps.contain(img.convert("RGB"), PREVIEW_BOX_SIZE)
                self.preview_photo = ImageTk.PhotoImage(contained)
        except Exception as exc:
            messagebox.showerror("图片读取失败", f"无法打开所选图片文件，请选择有效的 PNG / JPG / BMP 图片。\n\n详情: {exc}")
            return False

        self.current_image_path = file_path
        self.lbl_image_preview.configure(image=self.preview_photo, text="")
        self.var_file_name.set(f"当前文件: {os.path.basename(file_path)}")
        self._reset_recognition_fields()
        self._set_status(f"已加载车牌图片: {os.path.basename(file_path)}，请点击【开始识别】。")
        return True

    def _reset_recognition_fields(self):
        self.var_raw_plate.set("-")
        self.var_confidence.set("-")
        self.var_confirmed_plate.set("")
        self.lbl_review_notice.configure(text="等待识别...", fg=self.COLOR_MUTED, bg="#F8FAFC")
        self._render_empty_char_strip()

    def _get_validated_plate(self):
        cleaned = normalize_plate_text(self.var_confirmed_plate.get())
        self.var_confirmed_plate.set(cleaned)
        if not is_valid_plate_text(cleaned):
            messagebox.showwarning(
                "车牌号格式无效",
                "请先完成识别或手动输入有效的车牌号！\n\n要求：长度为 2–10 位，且仅包含数字 0–9 与大写英文字母 A–Z。",
            )
            self.entry_confirmed_plate.focus_set()
            return None
        return cleaned

    def _refresh_parking_views(self, filter_plate=""):
        parked_count = self.parking_backend.get_current_count()
        self.var_parked_count.set(f"当前在场车辆: {parked_count} 辆")

        for row_id in self.tree_records.get_children():
            self.tree_records.delete(row_id)

        records = self.parking_backend.query_records(filter_plate)
        for rec in records:
            status = rec.get("status", "")
            tag = "parked" if status == "在场" else "exited"
            self.tree_records.insert(
                "",
                "end",
                values=(
                    rec.get("plate", ""),
                    rec.get("entry_time", "-"),
                    rec.get("exit_time", "-") or "-",
                    rec.get("duration", "-") or "-",
                    status,
                ),
                tags=(tag,),
            )

    # ==========================================================================
    # 6. 按钮事件回调函数
    # ==========================================================================
    def on_upload_image(self):
        file_path = filedialog.askopenfilename(
            title="选择已裁剪的单行车牌图片",
            filetypes=[
                ("图片文件", "*.png *.jpg *.jpeg *.bmp"),
                ("所有文件", "*.*"),
            ],
        )
        if not file_path:
            return
        self._load_image_into_preview(file_path)

    def on_load_demo_plate(self):
        choice = self.var_demo_choice.get()
        demo_path = generate_demo_plate_image(choice)
        self._load_image_into_preview(demo_path)

    def on_clear_reset(self):
        self.current_image_path = None
        self.preview_photo = None
        self.lbl_image_preview.configure(
            image="",
            text="请点击下方【上传车牌图片】\n或选择【测试样图】加载已裁剪的单行车牌",
        )
        self.var_file_name.set("当前文件: 未选择图片")
        self._reset_recognition_fields()
        self.lbl_parking_feedback.configure(
            text="操作反馈: 已重置当前图片与识别结果。",
            fg=self.COLOR_MUTED,
            bg="#F8FAFC",
        )
        self._set_status("界面已清除重置，请重新上传单行车牌图片。")

    def on_recognize(self):
        if not self.current_image_path:
            messagebox.showwarning("尚未上传图片", "请先上传一张已裁剪的单行车牌图片（或点击加载样图），再开始识别！")
            return

        # 第一步: 调用成员 03 的图像预处理与 32x32x1 灰度字符分割
        try:
            if real_preprocess_plate is not None:
                prep_result = real_preprocess_plate(self.current_image_path)
            else:
                prep_result = mock_preprocess_plate(self.current_image_path)
        except Exception as exc:
            messagebox.showerror("图像预处理异常", f"调用字符分割模块时发生错误:\n{exc}")
            return

        if not prep_result.get("success", False):
            err_msg = prep_result.get("error_message", "字符分割失败，请更换清晰图片重试。")
            self._reset_recognition_fields()
            self.lbl_review_notice.configure(
                text=f"分割失败: {err_msg}（也可在下方输入框手动填写车牌应急登记）",
                fg=self.COLOR_ERROR,
                bg="#FEF2F2",
            )
            self._set_status(f"识别中止: {err_msg}")
            messagebox.showerror("字符分割失败", f"{err_msg}\n\n提示：您也可以直接在【确认车牌号码】框中手动输入车牌。")
            self.entry_confirmed_plate.focus_set()
            return

        char_images = prep_result.get("char_images", [])
        self._render_char_thumbnails(char_images)

        # 第二步: 调用成员 04 的 CNN 模型预测与 36 类 (0-9, A-Z) Softmax 解码
        try:
            if real_recognize_plate is not None:
                rec_result = real_recognize_plate(char_images)
            else:
                hint_plate = prep_result.get("_mock_hint_plate", "VAB1234")
                rec_result = mock_recognize_plate(char_images, hint_plate=hint_plate)
        except FileNotFoundError:
            messagebox.showerror(
                "缺少模型文件",
                f"未找到模型文件 {MODEL_FILENAME}，请确认成员 02 训练好的模型已放入项目目录。",
            )
            return
        except Exception as exc:
            messagebox.showerror("字符识别异常", f"调用字符识别模块时发生错误:\n{exc}")
            return

        if not rec_result.get("success", True):
            messagebox.showerror("识别失败", "模型未能完成字符预测，请检查输入字符图像规格是否为 32×32×1。")
            return

        plate_text = normalize_plate_text(rec_result.get("plate_text", ""))
        confidence = float(rec_result.get("confidence", 0.0))
        needs_review = bool(rec_result.get("needs_review", False))
        review_notes = rec_result.get("review_notes", [])

        self.var_raw_plate.set(plate_text if plate_text else "-")
        self.var_confidence.set(f"{confidence * 100:.1f}%")
        self.var_confirmed_plate.set(plate_text)

        if needs_review or review_notes:
            joined_notes = "；".join(review_notes) if review_notes else "存在低置信度或易混字符，请人工核对！"
            self.lbl_review_notice.configure(
                text=f"请人工复核：{joined_notes}",
                fg=self.COLOR_WARNING,
                bg="#FFFBEB",
            )
            self._set_status(f"识别完成: {plate_text} ({confidence * 100:.1f}%) — 检测到易混或低置信度字符，请核对输入框。")
        else:
            self.lbl_review_notice.configure(
                text="各字符置信度良好，无明显易混字符；请确认下方车牌无误后办理进出登记。",
                fg=self.COLOR_SUCCESS,
                bg="#F0FDF4",
            )
            self._set_status(f"识别完成: {plate_text} (平均置信度 {confidence * 100:.1f}%)，请核对后执行入场或离场。")

        self.entry_confirmed_plate.focus_set()
        self.entry_confirmed_plate.icursor(tk.END)

    def on_re_recognize(self):
        if not self.current_image_path:
            messagebox.showwarning("尚未上传图片", "当前没有已加载的车牌图片，无法重新识别。请先上传图片！")
            return
        self.on_recognize()

    def on_vehicle_entry(self):
        plate = self._get_validated_plate()
        if plate is None:
            return

        result = self.parking_backend.register_entry(plate)
        msg = result.get("message", "")
        if result.get("success", False):
            self.lbl_parking_feedback.configure(text=f"操作反馈: {msg}", fg=self.COLOR_SUCCESS, bg="#F0FDF4")
            self._set_status(msg)
            self._refresh_parking_views()
        else:
            self.lbl_parking_feedback.configure(text=f"操作反馈: {msg}", fg=self.COLOR_ERROR, bg="#FEF2F2")
            self._set_status(msg)
            messagebox.showwarning("入场登记提醒", msg)

    def on_vehicle_exit(self):
        plate = self._get_validated_plate()
        if plate is None:
            return

        result = self.parking_backend.register_exit(plate)
        msg = result.get("message", "")
        if result.get("success", False):
            self.lbl_parking_feedback.configure(text=f"操作反馈: {msg}", fg=self.COLOR_SUCCESS, bg="#F0FDF4")
            self._set_status(msg)
            self._refresh_parking_views()
        else:
            self.lbl_parking_feedback.configure(text=f"操作反馈: {msg}", fg=self.COLOR_ERROR, bg="#FEF2F2")
            self._set_status(msg)
            messagebox.showwarning("离场结算提醒", msg)

    def on_search_records(self):
        keyword = normalize_plate_text(self.var_search_plate.get())
        self.var_search_plate.set(keyword)
        self._refresh_parking_views(filter_plate=keyword)
        matched_count = len(self.tree_records.get_children())
        if keyword:
            self._set_status(f"查询完成: 关键字 '{keyword}' 共匹配到 {matched_count} 条停车记录。")
        else:
            self._set_status(f"已显示全部 {matched_count} 条停车记录。")

    def on_show_all_records(self):
        self.var_search_plate.set("")
        self._refresh_parking_views(filter_plate="")
        total_count = len(self.tree_records.get_children())
        self._set_status(f"已刷新并显示全部 {total_count} 条历史停车记录。")


def run_app():
    """启动 AI 车牌识别与停车管理系统图形界面 (供 main.py 或直接运行调用)"""
    root = tk.Tk()
    ParkingGUI(root)
    root.mainloop()


if __name__ == "__main__":
    run_app()

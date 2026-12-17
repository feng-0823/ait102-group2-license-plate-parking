# AI 车牌识别与停车管理系统

[English](README.md) | **简体中文**

厦门大学马来西亚分校 **AIT102《Python and TensorFlow Programming》** 六人小组项目。本桌面应用结合 **OpenCV** 图像处理与自定义 36 类 **TensorFlow / Keras 卷积神经网络（CNN）**，用于从已裁剪的单行车牌图片中分割并识别大写英文字母（`A–Z`）与数字（`0–9`），支持低置信度/易混字符人工校对、车辆入场与离场登记、停车时长计算及 CSV 历史记录持久化查询。

> **项目状态：端到端完整版本已跑通（可直接运行演示）。** 在根目录执行 `python main.py` 即可启动集成 OpenCV 分割、Keras 模型识别与 CSV 停车管理的完整桌面系统。

---

## 核心功能

- **图片上传与手动裁剪（`Tkinter` + `Pillow`）**：支持上传常见图片格式（`.png`、`.jpg`、`.jpeg`、`.bmp`），并提供鼠标拖拽框选车牌区域与恢复原图功能。
- **OpenCV 字符分割（`preprocess.py`）**：依次执行灰度化、高斯滤波、Otsu 二值化、自动反色、多阶段轮廓过滤（高度、宽高比、纵向对齐、去嵌套框）及从左到右排序，统一输出 `32×32` 黑底白字灰度字符图。
- **36 类 CNN 字符识别（`recgnize.py` + `character_model.keras`）**：加载已训练的 36 类（`0–9`、`A–Z`）Keras 模型逐字符预测，拼接完整车牌号并返回逐字符置信度。
- **人工核对与复核提醒（`main.py`）**：展示平均识别置信度，自动高亮提示低置信度字符（`< 80%`）及视觉易混字符（`O/0`、`I/1`、`B/8`、`S/5`、`Z/2`），允许人工修改确认后再登记。
- **停车进出管理与持久化（`parking.py`）**：支持车牌规范化与长度校验（`4–10` 位）、防重复入场、离场自动计算停车时长、实时显示在场车辆数与关键词查询；记录保存在运行目录自动生成的 `records.csv` 中，重启后自动恢复。

---

## 系统处理流程

```text
上传 / 手动裁剪车牌图片 (main.py)
        │
        ▼
OpenCV 字符分割 (preprocess.py -> segment_characters)
        │  输出按从左到右排序的 32×32 灰度字符图列表
        ▼
TensorFlow/Keras 36 类 CNN 识别 (recgnize.py + character_model.keras)
        │  输出拼接车牌号 + 逐字符置信度
        ▼
人工复核与确认 (main.py)
        │  低置信度与易混字符提醒、支持手动修正
        ▼
车辆入场 / 离场登记与 CSV 持久化查询 (parking.py -> records.csv)
```

---

## 快速开始

### 1. 环境与依赖安装

- Python **3.9+**（需包含标准库 `tkinter`）

```bash
pip install -r requirements.txt
```

### 2. 启动端到端完整系统（推荐）

```bash
python main.py
```

1. 点击 **Upload Image**，可直接使用 `test_plates/` 中的样例图（如 `penang_PLA2968.jpg`、`malacca_plate.jpg`、`taxi_white_bg.jpg`）。
2. 若图片包含较多车身背景，点击 **Crop Plate** 紧贴单行车牌框选裁剪。
3. 点击 **Recognize / Retry** 执行字符分割与 CNN 识别。
4. 核对或修改识别结果，点击 **Confirm** 后选择 **Vehicle Entry（入场）** 或 **Vehicle Exit（离场）**。
5. 可在搜索框输入车牌关键词筛选历史记录；数据会自动持久化到本地 `records.csv`。

### 3. 其他常用命令

```bash
# 运行自动化单元与端到端测试
python -m unittest discover -s tests -v

# 运行独立精简版 GUI MVP 演示（不含真实识别与 CSV 后端）
python gui.py

# 检查数据集或离线重新训练 36 类 CNN 模型
# （需在根目录准备 raw_data/，内含 0-9、A-Z 共 36 个类别子文件夹）
python dataset.py
python main.py --train --output_dir training_output --epochs 30 --batch_size 32
```

---

## 样例测试结果（`test_plates/`）

使用 `main.run_recognition_pipeline()` 在仓库自带的清晰单行马来西亚车牌样本上实测（同时覆盖黑底白字与白底黑字出租车牌）：

| 测试图片 | 实际车牌 | 识别结果 | 平均置信度 | 结论 |
| --- | --- | --- | --- | --- |
| `test_plates/kl_plate_01.jpg` | `HWD 378` | `HWD378` | 99.1% | 整牌完全命中 |
| `test_plates/malacca_plate.jpg` | `MAR 5052` | `MAR5052` | 100.0% | 整牌完全命中 |
| `test_plates/penang_PLA2968.jpg` | `PLA 2968` | `PLA2968` | 100.0% | 整牌完全命中 |
| `test_plates/penang_front.jpg` | `PFQ 5217` | `PFQ5217` | 100.0% | 整牌完全命中 |
| `test_plates/perak_plate.jpg` | `AFL 163` | `AFL163` | 100.0% | 整牌完全命中 |
| `test_plates/taxi_white_bg.jpg` | `H 6245` | `H6245` | 100.0% | 整牌完全命中 |

### 适用范围与已知局限

- **适用输入**：已裁剪、基本正置的清晰单行车牌（`A–Z`、`0–9`）。
- **已知边界案例**（`test_plates/` 中同时保留了部分困难样本用于分析）：
  - **局部强反光 / 光照不均**（`kl_plate_02.jpg`）：全局 Otsu 阈值可能吞掉强反光处的字符。
  - **未紧裁的亮色车身或边框**（`sarawak_QAB4838E.jpg`、`sarawak_QBD7436.jpg`）：大面积白色背景可能导致全局反色误判或边界杂框，使用界面 **Crop Plate** 紧贴裁剪可明显改善。
  - **双行方形车牌**（`sarawak_QAF6229.jpg`）：当前轮廓行对齐逻辑仅面向单行车牌。
- **后续改进方向**：引入 CLAHE 与局部自适应阈值抗反光、增加倾斜纠偏/透视矫正，以及支持双行车牌分行聚类排序。

---

## 小组分工与模块说明

| 模块 | 仓库文件 | 核心实现与接口 |
| --- | --- | --- |
| 集成总入口 | `main.py` | 串联 `preprocess.py`、`recgnize.py`、`character_model.keras` 与 `parking.py` 的完整 Tkinter 应用（`python main.py`）及离线训练入口（`--train`） |
| 训练数据处理 | `dataset.py` | 读取本地 `raw_data/`（36 类：`0–9`、`A–Z`），等比缩放居中为 `32×32` 灰度图，按 70% / 15% / 15% 分层划分并对训练集做亮度增强（`load_data()`） |
| 模型训练 | `train.py`、`character_model.keras` | 构建并训练 36 类 CNN（内置 `Rescaling(1/255)`、轻量随机旋转/平移/缩放、3 层 Conv2D/MaxPool、Dense 128 与 Dropout 0.30）；导出模型、曲线、混淆矩阵、`test_metrics.json` 与 `model_interface.json` |
| 车牌图片处理 | `preprocess.py` | `segment_characters(image)` 接收 `uint8` BGR 图像，返回从左到右排序的 `32×32` 黑底灰度字符图列表 |
| 字符识别 | `recgnize.py` | 提供 `load_interface()`、`load_model()`、`predict_char()`、`recognize_plate(char_images)`，返回 `(plate_str, [(char, confidence), ...])` |
| 独立 GUI 原型 | `gui.py` | 面向入门展示的精简 MVP Tkinter 界面（上传、裁剪、模拟识别与内存内进出登记） |
| 停车管理 | `parking.py` | `ParkingManager`（`check_in()`、`check_out()`、`query()`、`list_in_parking()`、`current_count()`、`format_duration()`），运行时自动读写 `records.csv` |

---

## 目录结构

```text
.
├── main.py                     # 端到端集成主入口（推荐使用）
├── gui.py                      # 独立精简版 GUI MVP 演示
├── dataset.py                  # 36 类字符数据集预处理与划分
├── train.py                    # CNN 字符分类模型训练与评估脚本
├── character_model.keras       # 已训练的 36 类 TensorFlow/Keras CNN 模型
├── preprocess.py               # OpenCV 单行车牌字符分割模块
├── recgnize.py                 # Keras 模型加载与整牌识别模块
├── parking.py                  # 停车进出管理与 CSV 持久化模块
├── requirements.txt            # Python 依赖清单
├── test_plates/                # 测试车牌样例图（正常样本与边界困难样本）
├── tests/                      # 自动化单元与端到端回归测试
├── docs/                       # 六人分工方案、GUI 设计文档与代码逐行讲解
├── archive/
│   ├── gui_versions/           # GUI 历史归档版本（gui_v1.py、gui_v2.py）
│   └── 废稿/                   # 早期项目初稿与分工草稿
├── 作业说明/                    # AIT102 课程代码、演讲说明与封面模板
├── README.md                   # 英文说明文档（GitHub 默认展示页）
└── README.zh.md                # 中文说明文档
```

> 运行时生成的本地停车记录（`records.csv`）、IDE 配置（`.idea/`）、本地原始数据集（`raw_data/`）和训练输出（`training_output/`）均已通过 `.gitignore` 忽略，不提交至仓库。

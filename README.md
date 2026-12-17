# AI 车牌识别与停车管理系统

[English README](README.en.md)

厦门大学马来西亚分校 AIT102《Python and TensorFlow Programming》六人小组项目。本项目旨在开发一个 Python 桌面应用，用于从单行车牌图片中分割并识别车牌号（大写英文字母 `A–Z` 与数字 `0–9`），在人工核对后登记车辆入场/离场，并支持停车时长统计与历史记录查询。

> **项目状态：核心模块已实现，待端到端联调。** 六个核心模块代码与预训练模型 `character_model.keras` 已提交至仓库；根目录 `gui.py` 当前为精简版 MVP 演示界面（含图片上传、手动框选裁剪、模拟识别与内存内进出登记），下一步将与 `preprocess.py`、`recgnize.py`、`parking.py` 完成端到端集成。

## 核心功能

- **图像上传与车牌裁剪**：在 Tkinter 界面上传车牌图片，支持鼠标拖拽框选车牌区域并转换为 BGR 图像数组。
- **字符分割（OpenCV）**：对已裁剪的单行车牌图执行灰度化、高斯滤波、Otsu 二值化、自动反色、多阶段轮廓过滤（高度/宽高比/纵向对齐/去嵌套框）和从左到右排序，统一输出 `32×32` 黑底白字灰度字符图。
- **字符识别（TensorFlow / Keras）**：基于 36 类（`0–9`、`A–Z`）卷积神经网络模型逐字符预测，拼接车牌号并返回逐字符置信度。
- **人工核对与停车管理**：允许人工复核并确认车牌号；`ParkingManager` 支持车牌格式规范化与长度校验（4–10 位）、防重复入场、离场计时、在场车辆统计，以及基于 CSV（`records.csv`）的持久化存储与重启恢复。

## 处理流程

1. **上传与裁剪（`gui.py`）**：用户在 Tkinter 界面选择车牌图片，可按需拖拽裁剪出单行车牌区域。
2. **字符分割（`preprocess.py`）**：调用 `segment_characters(image)` 提取排序后的 `32×32` 单字符灰度图列表。
3. **模型识别（`recgnize.py` + `character_model.keras`）**：调用 `recognize_plate(char_images)` 逐个预测字符并输出车牌号与置信度列表。
4. **人工确认与登记（`gui.py` + `parking.py`）**：用户核对或修正车牌号后执行入场/离场登记，由停车管理模块写入记录并支持按车牌查询历史。

## 小组分工与模块说明

| 成员模块 | 仓库文件 | 核心接口与实现内容 | 当前状态 |
| --- | --- | --- | --- |
| 训练数据处理 | `dataset.py` | 读取本地 `raw_data/`（36 类：`0–9`, `A–Z`），缩放居中为 `32×32` 灰度图，按 70% / 15% / 15% 分层划分并对训练集做亮度增强（`load_data()`） | 已实现 |
| 模型训练 | `train.py`、`character_model.keras` | 构建并训练 36 类 CNN 分类器（内置 `Rescaling(1/255)` 与轻量随机几何增强），导出模型、训练曲线、混淆矩阵、`test_metrics.json` 与 `model_interface.json` | 已实现（已含训练模型） |
| 车牌图片处理 | `preprocess.py` | 提供 `segment_characters(image)`，输入非空 `uint8` BGR 图像，输出按从左到右排序的 `32×32` 黑底灰度字符列表 | 已实现 |
| 字符识别 | `recgnize.py` | 提供 `load_interface()`、`load_model()`、`predict_char()`、`recognize_plate(char_images)`，自动读取模型与接口配置并返回 `(plate, [(char, conf), ...])` | 已实现（文件名当前为 `recgnize.py`） |
| 图形界面 | `gui.py` | Tkinter + Pillow + NumPy 精简 MVP 界面：上传图片、手动裁剪、模拟识别（`VAB1234`）、车牌确认、进出登记和记录搜索 | 独立演示版已实现，待接入后端 |
| 停车管理 | `parking.py`、`records.csv` | `ParkingManager` 提供 `check_in()`、`check_out()`、`query()`、`list_in_parking()`、`current_count()` 及 `format_duration()`，使用 CSV 持久化 | 已实现 |

## 环境与依赖

- Python 3.9+（需包含标准库 `tkinter`）
- 仅运行当前 `gui.py` 演示：

```bash
pip install pillow numpy
```

- 运行完整图像处理、模型推理与训练流程：

```bash
pip install pillow numpy opencv-python tensorflow scikit-learn matplotlib
```

## 快速开始

### 1. 启动图形界面（当前 MVP 演示版）

```bash
python gui.py
```

当前根目录 `gui.py` 为轻量演示版，支持上传图片、框选裁剪、模拟识别、确认车牌、进出登记及按关键词筛选记录（记录保存在内存中，关闭窗口后清空）。

### 2. 检查数据集与重新训练模型（可选）

仓库根目录已包含训练好的 `character_model.keras`。如需重新训练，请在项目根目录准备 `raw_data/` 文件夹，并按 `0`–`9`、`A`–`Z` 建好 36 个子文件夹（每类至少 7 张有效图像）：

```bash
python dataset.py
python train.py --output_dir training_output --epochs 30 --batch_size 32
```

训练产物将输出至 `training_output/`，包括 `character_model.keras`、`model_interface.json`、`test_metrics.json`、`confusion_matrix.csv`、`training_history.csv` 及准确率/损失曲线图。

### 3. 运行单元测试

```bash
python -m unittest discover -s tests -v
```

> 说明：`tests/test_archive_layout.py` 用于检查归档 GUI 源码完整性；`tests/test_gui.py` 针对较早版本的 GUI 接口编写，在 `gui.py` 精简为 MVP 后需同步更新或按联调版本调整。

## 目录结构

```text
.
├── gui.py                      # 图形界面入口（当前为精简 MVP 演示版）
├── dataset.py                  # 36 类字符数据集预处理与划分
├── train.py                    # CNN 字符分类模型训练与评估脚本
├── character_model.keras       # 已训练的 Keras 36 类字符分类模型
├── preprocess.py               # OpenCV 车牌字符分割模块
├── recgnize.py                 # Keras 模型加载与整牌识别模块
├── parking.py                  # 停车进出管理与 CSV 持久化模块
├── records.csv                 # 停车记录文件（本地运行记录不应提交）
├── docs/                       # 六人分工方案与 GUI 设计文档
├── tests/                      # 归档检查与 GUI 单元测试
├── archive/
│   ├── gui_versions/           # GUI 历史归档版本（gui_v1.py、gui_v2.py）
│   └── 废稿/                   # 早期项目初稿与分工草稿
├── 作业说明/                    # AIT102 课程代码、演讲说明与封面模板
├── README.md                   # 中文说明文档
└── README.en.md                # 英文说明文档
```

## 下一步联调目标

- 将 `preprocess.py`、`recgnize.py`、`character_model.keras` 与 `parking.py` 正式接入图形界面或统一启动入口，跑通“上传 → 裁剪 → 分割 → 识别 → 人工校对 → 入场/离场 → CSV 持久化查询”全链路。
- 核对分割字符边距/尺寸与训练数据分布的一致性，补充低置信度及易混字符（如 `O/0`、`I/1`、`B/8`）复核提示。
- 回归测试异常场景：字符分割失败、低置信度识别、非法车牌长度、重复入场、未入场离场及重启恢复 CSV 记录。
- 使用独立测试集记录单字符识别准确率与整牌完全匹配准确率，并按课程提交要求整理最终 `README.txt`。

---

本 README 用于小组 GitHub 协作与进度同步；课程提交所需的 `README.txt` 将在联调定版后由组员根据最终实现编写。

"""成员 05 图形界面（gui_v1.py，含手动框选裁剪）。先读 1、5，再按按钮顺序读 2、3、4。
识别使用固定模拟结果，停车记录仅保存在内存，关闭窗口后清空。"""
import os
import tempfile
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageOps

ALLOWED = set("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
PREVIEW_SIZE = (510, 145)
CROP_MAX_SIZE = (800, 520)
MIN_CROP_BOX = 10

# 1. 窗口和状态。联调前用内置状态演示数据流，联调时对接成员 3、4、6。
root = tk.Tk()
root.title("AI 车牌识别与停车管理系统")
root.geometry("650x560")
image_path = ""
active_image_path = ""
temp_crop_path = ""
original_image = None
cropped_image = None
photo = None
confirmed = ""
parked = set()
records = []
plate = tk.StringVar()
query = tk.StringVar()
status = tk.StringVar(value="请先上传汽车或车牌图片。")


# 2. 上传、手动框选裁剪与清除图片。把图片保存在 photo 中，避免函数结束后图片消失。
def _cleanup_temp_crop():
    global temp_crop_path
    if temp_crop_path and os.path.exists(temp_crop_path):
        try:
            os.remove(temp_crop_path)
        except OSError:
            pass
    temp_crop_path = ""


def _show_preview(img):
    global photo
    thumb = img.copy()
    thumb.thumbnail(PREVIEW_SIZE)
    photo = ImageTk.PhotoImage(thumb)
    preview.configure(image=photo, text="")


def clear():
    global image_path, active_image_path, original_image, cropped_image, photo, confirmed
    _cleanup_temp_crop()
    preview.configure(image="", text="暂无车牌图片")
    image_path = ""
    active_image_path = ""
    original_image = None
    cropped_image = None
    photo = None
    confirmed = ""
    plate.set("")
    status.set("已清除，请重新上传图片。")


def choose():
    global image_path, active_image_path, original_image, cropped_image
    path = filedialog.askopenfilename(
        title="选择汽车或车牌图片",
        filetypes=[("图片文件", "*.png *.jpg *.jpeg *.bmp"), ("所有文件", "*.*")],
    )
    if not path:
        return
    try:
        with Image.open(path) as img:
            loaded = ImageOps.exif_transpose(img).convert("RGB")
    except (OSError, ValueError):
        messagebox.showwarning("无法打开", "请选择有效的图片文件。")
        return
    clear()
    image_path = path
    active_image_path = path
    original_image = loaded
    cropped_image = loaded
    _show_preview(loaded)
    status.set("图片已加载：若是整车照请点“框选裁剪”，若已裁剪可直接“开始识别 / 重试”。")


def compute_crop_box(start_xy, end_xy, display_size, original_size):
    """将画布拖拽坐标换算为原图像素区域 (left, top, right, bottom)，过小则返回 None。"""
    disp_w, disp_h = display_size
    orig_w, orig_h = original_size
    if disp_w <= 0 or disp_h <= 0 or orig_w <= 0 or orig_h <= 0:
        return None
    x1 = max(0, min(disp_w, start_xy[0]))
    y1 = max(0, min(disp_h, start_xy[1]))
    x2 = max(0, min(disp_w, end_xy[0]))
    y2 = max(0, min(disp_h, end_xy[1]))
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    if (right - left) < MIN_CROP_BOX or (bottom - top) < MIN_CROP_BOX:
        return None
    scale_x = orig_w / disp_w
    scale_y = orig_h / disp_h
    orig_left = max(0, min(orig_w - 1, int(round(left * scale_x))))
    orig_top = max(0, min(orig_h - 1, int(round(top * scale_y))))
    orig_right = max(orig_left + 1, min(orig_w, int(round(right * scale_x))))
    orig_bottom = max(orig_top + 1, min(orig_h, int(round(bottom * scale_y))))
    return (orig_left, orig_top, orig_right, orig_bottom)


def apply_crop(box):
    """按原图像素区域裁剪车牌、刷新预览并生成供成员 3 读取的临时文件。"""
    global cropped_image, active_image_path, temp_crop_path, confirmed
    if original_image is None:
        return
    cropped = original_image.crop(box)
    fd, new_temp = tempfile.mkstemp(prefix="plate_crop_", suffix=".png")
    os.close(fd)
    cropped.save(new_temp, format="PNG")
    _cleanup_temp_crop()
    temp_crop_path = new_temp
    active_image_path = new_temp
    cropped_image = cropped
    confirmed = ""
    plate.set("")
    _show_preview(cropped)
    status.set(f"已裁剪车牌区域（{cropped.width}×{cropped.height}），请点击“开始识别 / 重试”。")


def reset_crop():
    """取消裁剪，恢复为刚上传的完整原图。"""
    global cropped_image, active_image_path, confirmed
    if original_image is None:
        return
    _cleanup_temp_crop()
    cropped_image = original_image
    active_image_path = image_path
    confirmed = ""
    plate.set("")
    _show_preview(original_image)
    status.set("已恢复原图，可重新框选裁剪或直接识别。")


def crop_image():
    """弹出独立大画布窗口，用鼠标左键拖拽框选车牌区域。"""
    if original_image is None:
        messagebox.showinfo("提示", "请先上传图片，再进行框选裁剪。")
        return

    orig_w, orig_h = original_image.size
    scale = min(CROP_MAX_SIZE[0] / orig_w, CROP_MAX_SIZE[1] / orig_h, 1.0)
    disp_size = (max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale))))
    display_img = original_image.resize(disp_size, Image.Resampling.LANCZOS) if scale < 1.0 else original_image

    dialog = tk.Toplevel(root)
    dialog.title("手动框选车牌区域（按住鼠标左键拖拽）")
    dialog.transient(root)
    dialog.grab_set()
    dialog.resizable(False, False)

    ttk.Label(dialog, text="请在下方图片上按住鼠标左键拖出车牌矩形框，再点击“确认裁剪”。").pack(pady=(10, 6))
    canvas = tk.Canvas(dialog, width=disp_size[0], height=disp_size[1], cursor="cross", highlightthickness=1)
    canvas.pack(padx=12)
    dialog.crop_photo = ImageTk.PhotoImage(display_img)
    canvas.create_image(0, 0, anchor="nw", image=dialog.crop_photo)

    drag = {"start": None, "end": None, "rect": None}

    def on_press(event):
        drag["start"] = (event.x, event.y)
        drag["end"] = (event.x, event.y)
        if drag["rect"] is not None:
            canvas.delete(drag["rect"])
        drag["rect"] = canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="#ef4444", width=2
        )

    def on_move(event):
        if drag["start"] is None or drag["rect"] is None:
            return
        cur_x = max(0, min(disp_size[0], event.x))
        cur_y = max(0, min(disp_size[1], event.y))
        drag["end"] = (cur_x, cur_y)
        canvas.coords(drag["rect"], drag["start"][0], drag["start"][1], cur_x, cur_y)

    def on_confirm_crop():
        if drag["start"] is None or drag["end"] is None:
            messagebox.showinfo("提示", "请先在图片上拖拽框选车牌区域。", parent=dialog)
            return
        box = compute_crop_box(drag["start"], drag["end"], disp_size, original_image.size)
        if box is None:
            messagebox.showinfo("提示", "框选区域过小，请重新拖拽框选完整车牌。", parent=dialog)
            return
        apply_crop(box)
        dialog.destroy()

    def on_restore():
        reset_crop()
        dialog.destroy()

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_move)

    action_bar = ttk.Frame(dialog, padding=10)
    action_bar.pack()
    ttk.Button(action_bar, text="确认裁剪", command=on_confirm_crop).pack(side="left", padx=4)
    ttk.Button(action_bar, text="恢复原图", command=on_restore).pack(side="left", padx=4)
    ttk.Button(action_bar, text="取消", command=dialog.destroy).pack(side="left", padx=4)


# 3. 识别与人工校对。联调时在此处将 active_image_path / cropped_image 交给成员 3 和成员 4。
def recognize():
    global confirmed
    if photo is None:
        messagebox.showinfo("提示", "请先上传车牌图片。")
        return
    confirmed = ""
    plate.set("VAB1234")
    status.set("模拟置信度 98.5% · 请核对易混字符（O/0、I/1），可修改后点击确认。")


def confirm():
    global confirmed
    value = plate.get().strip().replace(" ", "").replace("-", "").upper()
    plate.set(value)
    if not value or not set(value).issubset(ALLOWED):
        messagebox.showinfo("提示", "请输入有效车牌号（仅限大写字母 A-Z 和数字 0-9）。")
        return
    confirmed = value
    status.set(f"已确认车牌 {confirmed}，请选择车辆进入或车辆离开。")


# 4. 车辆进出登记与查询。联调时在此处调用成员 6 (parking)。
def register(action):
    current = plate.get().strip().replace(" ", "").replace("-", "").upper()
    if not confirmed or confirmed != current:
        messagebox.showinfo("提示", "修改或识别后，请先点击“确认”核对车牌号。")
        return
    if action == "车辆进入":
        if confirmed in parked:
            messagebox.showwarning("重复入场", f"车牌 {confirmed} 已在场内，不能重复进入。")
            status.set(f"{confirmed} 已在场内 · 当前在场：{len(parked)} 辆")
            return
        parked.add(confirmed)
    else:
        if confirmed not in parked:
            messagebox.showwarning("无法离场", f"未找到车牌 {confirmed} 的在场记录。")
            status.set(f"{confirmed} 当前不在场内 · 当前在场：{len(parked)} 辆")
            return
        parked.remove(confirmed)
    records.append((confirmed, action))
    query.set("")
    refresh()
    status.set(f"{confirmed} 已登记{action} · 当前在场：{len(parked)} 辆")


def refresh():
    table.delete(*table.get_children())
    keyword = query.get().strip().upper()
    for car, action in records:
        if keyword in car:
            table.insert("", "end", values=(car, action))


# 5. 界面布局。command=choose 表示点击时才调用 choose。
page = ttk.Frame(root, padding=16)
page.pack(fill="both", expand=True)
ttk.Label(page, text="AI 车牌识别与停车管理系统", font=("Microsoft YaHei", 16)).pack()
preview = ttk.Label(page, text="暂无车牌图片", anchor="center")
preview.pack(fill="x", expand=True)
buttons = ttk.Frame(page)
buttons.pack(pady=6)
ttk.Button(buttons, text="上传图片", command=choose).pack(side="left", padx=3)
ttk.Button(buttons, text="框选裁剪", command=crop_image).pack(side="left", padx=3)
ttk.Button(buttons, text="开始识别 / 重试", command=recognize).pack(side="left", padx=3)
ttk.Button(buttons, text="清除图片", command=clear).pack(side="left", padx=3)
ttk.Label(page, textvariable=status, foreground="#165e82").pack(pady=6)
row = ttk.Frame(page)
row.pack(pady=5)
ttk.Label(row, text="车牌号码 ").pack(side="left")
ttk.Entry(row, textvariable=plate, width=14).pack(side="left", padx=3)
ttk.Button(row, text="确认", command=confirm).pack(side="left", padx=3)
# lambda 让点击事件可以向同一个函数传递不同参数。
ttk.Button(row, text="车辆进入", command=lambda: register("车辆进入")).pack(side="left", padx=3)
ttk.Button(row, text="车辆离开", command=lambda: register("车辆离开")).pack(side="left", padx=3)
search = ttk.Frame(page)
search.pack(pady=8)
ttk.Entry(search, textvariable=query, width=18).pack(side="left", padx=3)
ttk.Button(search, text="查询记录（留空显示全部）", command=refresh).pack(side="left")
table = ttk.Treeview(page, columns=("plate", "action"), show="headings", height=6)
table.heading("plate", text="车牌号码")
table.heading("action", text="进出操作")
table.pack(fill="x")


def _on_close():
    _cleanup_temp_crop()
    root.destroy()


root.protocol("WM_DELETE_WINDOW", _on_close)

# 6. 等待用户点击。导入本文件做测试时跳过主循环。
if __name__ == "__main__":
    root.mainloop()

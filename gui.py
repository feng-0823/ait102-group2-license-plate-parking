"""成员 05 图形界面（gui.py）：上传图片、手动框选裁剪、RGB 转 BGR 数组、人工核对与进出查询。"""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from PIL import Image, ImageTk, ImageOps

# 1. 窗口与全局状态（bgr_image 供成员 3 OpenCV 使用；confirmed 供成员 6 停车模块使用）
ALLOWED = set("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
root = tk.Tk()
root.title("AI 车牌识别与停车管理系统")
root.geometry("650x560")
image_path, confirmed, parked, records = "", "", set(), []
original_image = cropped_image = bgr_image = photo = None
plate, query, status = tk.StringVar(), tk.StringVar(), tk.StringVar(value="请先上传汽车或车牌图片。")

# 2. 图片预览、上传、清除与弹窗框选裁剪（保留 photo 引用防回收；始终基于原图重裁保清晰度）
def _set_image(img, tip):
    global cropped_image, bgr_image, photo, confirmed
    cropped_image, bgr_image, confirmed = img, None, ""
    plate.set("")
    photo = ImageTk.PhotoImage(ImageOps.contain(img, (510, 145))) if img else None
    preview.configure(image=photo or "", text="" if photo else "暂无车牌图片")
    status.set(tip)
def clear():
    global image_path, original_image
    image_path, original_image = "", None
    _set_image(None, "已清除，请重新上传图片。")
def choose():
    global image_path, original_image
    path = filedialog.askopenfilename(filetypes=[("图片文件", "*.png *.jpg *.jpeg *.bmp"), ("所有文件", "*.*")])
    if path:
        try:
            with Image.open(path) as img:
                image_path, original_image = path, ImageOps.exif_transpose(img).convert("RGB")  # 扶正 EXIF 并转 RGB
            _set_image(original_image, "图片已加载：整车照请点“框选裁剪”，已裁好车牌可直接识别。")
        except (OSError, ValueError):
            messagebox.showwarning("无法打开", "请选择有效的图片文件。")
def compute_crop_box(p1, p2, disp, orig):
    if min(*disp, *orig) <= 0:
        return None
    x1, x2 = sorted((max(0, min(disp[0], p1[0])), max(0, min(disp[0], p2[0]))))
    y1, y2 = sorted((max(0, min(disp[1], p1[1])), max(0, min(disp[1], p2[1]))))
    return None if (x2 - x1 < 10 or y2 - y1 < 10) else tuple(  # 过滤小于 10px 的误触选框并映射回原图坐标
        round(v * o / d) for v, d, o in zip((x1, y1, x2, y2), disp * 2, orig * 2))
def apply_crop(box):
    if original_image:
        c = original_image.crop(box)
        _set_image(c, f"已裁剪车牌（{c.width}×{c.height}），请点击开始识别。")
def reset_crop():
    if original_image:
        _set_image(original_image, "已恢复完整原图，可重新框选或直接识别。")
def crop_image():
    if not original_image:
        return messagebox.showinfo("提示", "请先上传图片，再进行框选裁剪。")
    dimg = original_image.copy()
    dimg.thumbnail((800, 520))  # 仅缩小不放大，便于在大画布精准框选
    win, disp, sel = tk.Toplevel(root), dimg.size, [None, None, None]  # sel=[起点, 终点, 红框ID]
    win.title("按住鼠标左键拖拽框选车牌")
    win.grab_set()
    cv = tk.Canvas(win, width=disp[0], height=disp[1], cursor="cross")
    cv.pack(padx=10, pady=8)
    win.img = ImageTk.PhotoImage(dimg)
    cv.create_image(0, 0, anchor="nw", image=win.img)
    def press(e):
        cv.delete(sel[2]) if sel[2] else None
        sel[:] = [(e.x, e.y), (e.x, e.y), cv.create_rectangle(e.x, e.y, e.x, e.y, outline="#ef4444", width=2)]
    def drag(e):
        if sel[2]:
            sel[1] = (max(0, min(disp[0], e.x)), max(0, min(disp[1], e.y)))
            cv.coords(sel[2], *sel[0], *sel[1])
    def finish():
        box = sel[0] and compute_crop_box(sel[0], sel[1], disp, original_image.size)
        (apply_crop(box), win.destroy()) if box else messagebox.showinfo("提示", "请拖出有效车牌区域。", parent=win)
    cv.bind("<ButtonPress-1>", press)
    cv.bind("<B1-Motion>", drag)
    bar = ttk.Frame(win, padding=6)
    bar.pack()
    for t, fn in (("确认裁剪", finish), ("恢复原图", lambda: (reset_crop(), win.destroy())), ("取消", win.destroy)):
        ttk.Button(bar, text=t, command=fn).pack(side="left", padx=4)

# 3. 格式对接与识别校对：RGB PIL 图 -> OpenCV 标准连续 BGR NumPy 数组（避开中文路径报错与红蓝颠倒）
def to_bgr_array(pil_img):
    return np.ascontiguousarray(np.asarray(pil_img.convert("RGB"), dtype=np.uint8)[:, :, ::-1])
def recognize():
    global confirmed, bgr_image
    if not cropped_image:
        return messagebox.showinfo("提示", "请先上传车牌图片。")
    bgr_image = to_bgr_array(cropped_image)  # 联调时传给成员 3：preprocess_plate(bgr_image)
    confirmed = ""
    plate.set("VAB1234")
    status.set("模拟置信度 98.5% · 已转 BGR 数组，请核对易混字符（O/0、I/1）后点击确认。")
def confirm():
    global confirmed
    val = plate.get().strip().replace(" ", "").replace("-", "").upper()
    plate.set(val)
    if not val or not set(val).issubset(ALLOWED):
        return messagebox.showinfo("提示", "请输入有效车牌号（仅限 A-Z 和 0-9）。")
    confirmed = val
    status.set(f"已确认车牌 {confirmed}，请选择车辆进入或车辆离开。")

# 4. 车辆进出登记与历史查询（联调时对接成员 6 parking.py）
def register(action):
    if not confirmed or confirmed != plate.get().strip().replace(" ", "").replace("-", "").upper():
        return messagebox.showinfo("提示", "修改或识别后，请先点击“确认”核对车牌号。")
    if action == "车辆进入" and confirmed in parked:
        return messagebox.showwarning("重复入场", f"车牌 {confirmed} 已在场内，不能重复进入。")
    if action == "车辆离开" and confirmed not in parked:
        return messagebox.showwarning("无法离场", f"未找到车牌 {confirmed} 的在场记录。")
    parked.add(confirmed) if action == "车辆进入" else parked.remove(confirmed)
    records.append((confirmed, action))
    query.set("")
    refresh()
    status.set(f"{confirmed} 已登记{action} · 当前在场：{len(parked)} 辆")
def refresh():
    table.delete(*table.get_children())
    for car, act in records:
        if query.get().strip().upper() in car:
            table.insert("", "end", values=(car, act))

# 5. 界面布局与主循环（被测试文件 import 时跳过 mainloop）
page = ttk.Frame(root, padding=16)
page.pack(fill="both", expand=True)
ttk.Label(page, text="AI 车牌识别与停车管理系统", font=("Microsoft YaHei", 16)).pack()
preview = ttk.Label(page, text="暂无车牌图片", anchor="center")
preview.pack(fill="x", expand=True)
btns, row, search = (ttk.Frame(page) for _ in range(3))
btns.pack(pady=6)
for t, fn in (("上传图片", choose), ("框选裁剪", crop_image), ("开始识别 / 重试", recognize), ("清除图片", clear)):
    ttk.Button(btns, text=t, command=fn).pack(side="left", padx=3)
ttk.Label(page, textvariable=status, foreground="#165e82").pack(pady=6)
row.pack(pady=5)
ttk.Label(row, text="车牌号码 ").pack(side="left")
ttk.Entry(row, textvariable=plate, width=14).pack(side="left", padx=3)
for t, fn in (("确认", confirm), ("车辆进入", lambda: register("车辆进入")), ("车辆离开", lambda: register("车辆离开"))):
    ttk.Button(row, text=t, command=fn).pack(side="left", padx=3)
search.pack(pady=8)
ttk.Entry(search, textvariable=query, width=18).pack(side="left", padx=3)
ttk.Button(search, text="查询记录（留空显示全部）", command=refresh).pack(side="left")
table = ttk.Treeview(page, columns=("plate", "action"), show="headings", height=6)
table.heading("plate", text="车牌号码")
table.heading("action", text="进出操作")
table.pack(fill="x")
if __name__ == "__main__":
    root.mainloop()

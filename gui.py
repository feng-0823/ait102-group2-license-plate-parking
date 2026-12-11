"""停车场 GUI 学习演示（基于 v2）。先读 1、5，再按按钮顺序读 2、3、4。
识别使用固定模拟结果，停车记录仅保存在内存，关闭窗口后清空。"""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageOps

ALLOWED = set("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# 1. 窗口和状态。联调前用内置状态演示数据流，联调时对接成员 3、4、6。
root = tk.Tk()
root.title("AI 车牌识别与停车管理系统")
root.geometry("650x560")
image_path = ""
photo = None
confirmed = ""
parked = set()
records = []
plate = tk.StringVar()
query = tk.StringVar()
status = tk.StringVar(value="请先上传一张已裁剪的单行车牌图片。")


# 2. 上传与清除图片。把图片保存在 photo 中，避免函数结束后图片消失。
def clear():
    global image_path, photo, confirmed
    preview.configure(image="", text="暂无车牌图片")
    image_path = ""
    photo = None
    confirmed = ""
    plate.set("")
    status.set("已清除，请重新上传车牌图片。")


def choose():
    global image_path, photo
    path = filedialog.askopenfilename(
        title="选择车牌图片",
        filetypes=[("图片文件", "*.png *.jpg *.jpeg *.bmp"), ("所有文件", "*.*")],
    )
    if not path:
        return
    try:
        with Image.open(path) as img:
            small = ImageOps.exif_transpose(img)
            small.thumbnail((510, 145))
            new_photo = ImageTk.PhotoImage(small)
    except (OSError, ValueError):
        messagebox.showwarning("无法打开", "请选择有效的车牌图片文件。")
        return
    clear()
    image_path = path
    photo = new_photo
    preview.configure(image=photo, text="")
    status.set("图片已加载，请点击“模拟识别 / 重试”。")


# 3. 识别与人工校对。联调时在此处调用成员 3 (preprocess) 和成员 4 (recognize)。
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
ttk.Button(buttons, text="模拟识别 / 重试", command=recognize).pack(side="left", padx=3)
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

# 6. 等待用户点击。导入本文件做测试时跳过主循环。
if __name__ == "__main__":
    root.mainloop()

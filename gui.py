"""图书馆借还学习示例（参考 gui_v2.py）。先读 1、5，再按按钮顺序读 2、3、4。"""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageOps

ALLOWED = set("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# 1. 窗口和状态。用内置状态演示图书借还数据流；识别是模拟结果，记录仅保存在内存，关闭后清空。
root = tk.Tk()
root.title("图书馆借还管理 · 模拟识别")
root.geometry("650x560")
image_path = ""
photo = None
confirmed = ""
borrowed = set()
records = []
number = tk.StringVar()
query = tk.StringVar()
status = tk.StringVar(value="请先上传一张图书编号图片。")


# 2. 上传与清除图片。把图片保存在 photo 中，避免函数结束后图片消失。
def clear():
    global image_path, photo, confirmed
    preview.configure(image="", text="暂无图书图片")
    image_path = ""
    photo = None
    confirmed = ""
    number.set("")
    status.set("已清除，请重新上传图书图片。")


def choose():
    global image_path, photo
    path = filedialog.askopenfilename(
        title="选择图书图片",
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
        messagebox.showwarning("无法打开", "请选择有效的图书图片文件。")
        return
    clear()
    image_path = path
    photo = new_photo
    preview.configure(image=photo, text="")
    status.set("图片已加载，请点击“模拟识别 / 重试”。")


# 3. 模拟识别与人工校对。固定结果用于学习数据流，并未调用 OCR 或 AI 模型。
def recognize():
    global confirmed
    if photo is None:
        messagebox.showinfo("提示", "请先上传图书图片。")
        return
    confirmed = ""
    number.set("BK001")
    status.set("模拟置信度 82% · 请核对易混字符（O/0、I/1），可修改后点击确认。")


def confirm():
    global confirmed
    value = number.get().strip().replace(" ", "").replace("-", "").upper()
    number.set(value)
    if not value or not set(value).issubset(ALLOWED):
        messagebox.showinfo("提示", "请输入有效图书编号（仅限大写字母 A-Z 和数字 0-9）。")
        return
    confirmed = value
    status.set(f"已确认图书 {confirmed}，请选择借出或归还。")


# 4. 图书借出、归还与查询。集合保存当前借出的图书，列表保存操作历史。
def register(action):
    current = number.get().strip().replace(" ", "").replace("-", "").upper()
    if not confirmed or confirmed != current:
        messagebox.showinfo("提示", "修改或识别后，请先点击“确认”核对图书编号。")
        return
    if action == "借出":
        if confirmed in borrowed:
            messagebox.showwarning("重复借出", f"图书 {confirmed} 已借出，不能重复借出。")
            status.set(f"{confirmed} 已借出 · 当前借出：{len(borrowed)} 本")
            return
        borrowed.add(confirmed)
    elif action == "归还":
        if confirmed not in borrowed:
            messagebox.showwarning("无法归还", f"未找到图书 {confirmed} 的借出记录。")
            status.set(f"{confirmed} 当前未借出 · 当前借出：{len(borrowed)} 本")
            return
        borrowed.remove(confirmed)
    else:
        messagebox.showwarning("无效操作", "请选择借出或归还。")
        return
    records.append((confirmed, action))
    query.set("")
    refresh()
    status.set(f"{confirmed} 已登记{action} · 当前借出：{len(borrowed)} 本")


def refresh():
    table.delete(*table.get_children())
    keyword = query.get().strip().upper()
    for book, action in records:
        if keyword in book:
            table.insert("", "end", values=(book, action))


# 5. 界面布局。command=choose 表示点击时才调用 choose。
page = ttk.Frame(root, padding=16)
page.pack(fill="both", expand=True)
ttk.Label(page, text="图书馆借还管理 · 模拟识别", font=("Microsoft YaHei", 16)).pack()
preview = ttk.Label(page, text="暂无图书图片", anchor="center")
preview.pack(fill="x", expand=True)
buttons = ttk.Frame(page)
buttons.pack(pady=6)
ttk.Button(buttons, text="上传图片", command=choose).pack(side="left", padx=3)
ttk.Button(buttons, text="模拟识别 / 重试", command=recognize).pack(side="left", padx=3)
ttk.Button(buttons, text="清除图片", command=clear).pack(side="left", padx=3)
ttk.Label(page, textvariable=status, foreground="#165e82").pack(pady=6)
row = ttk.Frame(page)
row.pack(pady=5)
ttk.Label(row, text="图书编号 ").pack(side="left")
ttk.Entry(row, textvariable=number, width=14).pack(side="left", padx=3)
ttk.Button(row, text="确认", command=confirm).pack(side="left", padx=3)
# lambda 让点击事件可以向同一个函数传递不同参数。
ttk.Button(row, text="借出", command=lambda: register("借出")).pack(side="left", padx=3)
ttk.Button(row, text="归还", command=lambda: register("归还")).pack(side="left", padx=3)
search = ttk.Frame(page)
search.pack(pady=8)
ttk.Entry(search, textvariable=query, width=18).pack(side="left", padx=3)
ttk.Button(search, text="查询记录（留空显示全部）", command=refresh).pack(side="left")
table = ttk.Treeview(page, columns=("number", "action"), show="headings", height=6)
table.heading("number", text="图书编号")
table.heading("action", text="借还操作")
table.pack(fill="x")

# 6. 等待用户点击。导入本文件做测试时跳过主循环。
if __name__ == "__main__":
    root.mainloop()

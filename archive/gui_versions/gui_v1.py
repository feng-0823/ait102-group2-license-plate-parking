"""成员 05 图形界面（gui_v1.py）学习注释版。先读状态、函数，再读布局。"""
# tkinter 是界面库；as tk 是给模块起简称，后面通过 tk.Tk() 等调用。
import tkinter as tk
# 三个独立工具：ttk 提供控件，filedialog 选择文件，messagebox 弹出提示。
from tkinter import ttk, filedialog, messagebox
# Pillow 使用 PIL 作为导入名：Image 打开图片，ImageTk 转换显示对象，ImageOps 处理方向等。
from PIL import Image, ImageTk, ImageOps

# set 把字符串变成不重复的字符集合；全大写变量名表示常量约定，并非不能修改。
ALLOWED = set("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# 1. 窗口和状态。联调前用内置状态演示数据流，联调时对接成员 3、4、6。
# 创建主窗口；root 是自定义变量名，Tk 是库提供的类名。
root = tk.Tk()
# 设置窗口标题栏的文字。
root.title("AI 车牌识别与停车管理系统")
# 初始大小：宽 650、高 560 像素；中间是小写字母 x。
root.geometry("650x560")
# 图片文件的路径；空字符串表示尚未选择图片。
image_path = ""
# 保存 Tkinter 图片对象的引用；None 表示目前没有图片。
photo = None
# 人工确认后的车牌号；空字符串表示尚未确认。
confirmed = ""
# 集合：保存当前在场车牌，不重复；空集合写 set()，{} 是空字典。
parked = set()
# 列表：按顺序保存进出历史；每条是 (车牌, 操作) 元组，允许重复。
# 对比：字典用键查值，如 {"VAB1234": "09:30"}；元组如 ("VAB1234", "车辆进入") 的元素不能重新赋值。
# parked 和 records 仅保存在内存里，关闭程序后不会自动保存到文件。
records = []
# Tkinter 字符串变量：get() 读取、set() 修改；绑定输入框后双方自动同步。
plate = tk.StringVar()
# 查询框专用变量，与待确认车牌 plate 分开。
query = tk.StringVar()
# value 指定初始提示；后面 status.set(...) 会同步更新绑定的标签。
status = tk.StringVar(value="请先上传一张已裁剪的单行车牌图片。")


# 2. 上传与清除图片。把图片保存在 photo 中，避免函数结束后图片消失。
# def 只定义函数，调用 clear() 时才执行函数体；缩进表示函数内的代码。
# 清除图片和本次识别信息，不清除停车历史或在场车辆。
def clear():
    # 函数内要重新赋值外部变量，需用 global；只读取外部变量通常不需要。
    global image_path, photo, confirmed
    # preview 是自定义控件变量名；configure/config 和 image、text 是库规定的名称。
    # 这里只清除界面图片；下面几行再重置程序保存的路径、对象和确认信息。
    preview.configure(image="", text="暂无车牌图片")
    image_path = ""
    photo = None
    confirmed = ""
    # 清空绑定输入框；不能用 plate = "" 替代，否则会把变量改成普通字符串。
    plate.set("")
    status.set("已清除，请重新上传车牌图片。")


# 选择文件并加载预览；只有新图片处理成功，才清除旧图片。
def choose():
    global image_path, photo
    # 返回选中文件的路径；取消时返回空字符串。title 是标题，filetypes 是文件筛选项。
    path = filedialog.askopenfilename(
        title="选择车牌图片",
        filetypes=[("图片文件", "*.png *.jpg *.jpeg *.bmp"), ("所有文件", "*.*")],
    )
    # 空字符串为假；用户取消就返回，结束本次函数调用，不关闭主窗口。
    if not path:
        return
    # 尝试打开和处理图片；出现下面列出的异常时转到 except。
    try:
        # img 是打开的 Pillow 图片；离开 with 代码块后自动关闭文件。
        with Image.open(path) as img:
            # 根据 EXIF 方向信息纠正手机图片的旋转；这一步还没有缩小图片。
            small = ImageOps.exif_transpose(img)
            # 原地等比例缩小到宽不超过 510、高不超过 145；不放大小图，不返回新图片。
            small.thumbnail((510, 145))
            # PhotoImage 是类名（注意大小写）；创建 Tkinter 可显示的图片对象。
            new_photo = ImageTk.PhotoImage(small)
    # 捕获这两类错误（如图片损坏），弹窗后结束函数；其他类型异常不会在此捕获。
    except (OSError, ValueError):
        messagebox.showwarning("无法打开", "请选择有效的车牌图片文件。")
        return
    # 到这里说明新图片处理成功；先清旧状态，再保存新路径和新对象。
    clear()
    image_path = path
    # 保存全局引用：函数结束后仍保留图片对象，避免 Tkinter 图片消失；不是复制图片。
    photo = new_photo
    # 显示新图片，清空原来的占位文字。
    preview.configure(image=photo, text="")
    status.set("图片已加载，请点击“开始识别 / 重试”。")


# 3. 识别与人工校对。联调时在此处调用成员 3 (preprocess) 和成员 4 (recognize)。
# 当前是模拟识别：固定车牌和置信度，不会分析图片内容。
def recognize():
    global confirmed
    # 没有加载图片时，提示用户并提前返回。
    if photo is None:
        messagebox.showinfo("提示", "请先上传车牌图片。")
        return
    confirmed = ""
    # 重新识别会清空旧确认；填入的车牌和下方 98.5% 都是演示数据。
    plate.set("VAB1234")
    status.set("模拟置信度 98.5% · 请核对易混字符（O/0、I/1），可修改后点击确认。")


# 整理输入并确认；这里只检查非空和允许字符，没有验证具体车牌格式或长度。
def confirm():
    global confirmed
    # 从左到右：读取 → 去首尾空白 → 去所有普通空格 → 去连字符 → 转大写。
    value = plate.get().strip().replace(" ", "").replace("-", "").upper()
    plate.set(value)
    # or 表示任一条件成立：内容为空，或含有允许范围以外的字符。
    # issubset 检查子集，即每个输入字符都在 ALLOWED 中。
    if not value or not set(value).issubset(ALLOWED):
        messagebox.showinfo("提示", "请输入有效车牌号（仅限大写字母 A-Z 和数字 0-9）。")
        return
    # 校验通过后，才保存人工确认的车牌。
    confirmed = value
    status.set(f"已确认车牌 {confirmed}，请选择车辆进入或车辆离开。")


# 4. 车辆进出登记与查询。联调时在此处调用成员 6 (parking)。
# action 是参数：按钮传入“车辆进入”或“车辆离开”，共用一个函数。
# 修改集合/列表内容用 add、remove、append，不是给变量重新赋值，因此无需 global。
def register(action):
    current = plate.get().strip().replace(" ", "").replace("-", "").upper()
    # 未确认，或修改后的输入与已确认值不同，都必须先重新确认。
    if not confirmed or confirmed != current:
        messagebox.showinfo("提示", "修改或识别后，请先点击“确认”核对车牌号。")
        return
    if action == "车辆进入":
        # in 判断是否已在场内；重复入场只提示，不增加记录。
        if confirmed in parked:
            messagebox.showwarning("重复入场", f"车牌 {confirmed} 已在场内，不能重复进入。")
            status.set(f"{confirmed} 已在场内 · 当前在场：{len(parked)} 辆")
            return
        # 入场成功：把车牌加入在场集合。
        parked.add(confirmed)
    # 此分支将所有非“车辆进入”的 action 当作离场；调用方必须使用约定的参数。
    else:
        if confirmed not in parked:
            messagebox.showwarning("无法离场", f"未找到车牌 {confirmed} 的在场记录。")
            status.set(f"{confirmed} 当前不在场内 · 当前在场：{len(parked)} 辆")
            return
        # 已确认在集合内后再移除，表示离场成功。
        parked.remove(confirmed)
    # append 在列表末尾追加一个元组，保存本次成功登记。
    records.append((confirmed, action))
    # 清空查询条件，随后刷新时显示全部历史。
    query.set("")
    refresh()
    # f 字符串把花括号中的表达式替换成实际值；len(parked) 是在场车辆数。
    status.set(f"{confirmed} 已登记{action} · 当前在场：{len(parked)} 辆")


# 查询只改变显示内容，不会删除 records 里的历史。
def refresh():
    # get_children() 返回表格行的内部编号；* 将编号展开传给 delete，清空当前显示。
    table.delete(*table.get_children())
    keyword = query.get().strip().upper()
    # 每次取一条元组，拆成 car（车牌）和 action（操作）；这两个循环变量在此赋值。
    for car, action in records:
        # 字符串 in 检查包含关系，支持部分车牌查询；空字符串包含于任意字符串，所以留空显示全部。
        if keyword in car:
            # "" 表示表格最外层，"end" 表示追加到末尾；values 按列顺序填入数据。
            table.insert("", "end", values=(car, action))


# 5. 界面布局。command=choose 表示点击时才调用 choose。
# Frame 是容器；page 放在 root 中，padding 是容器内部边缘的留白。
page = ttk.Frame(root, padding=16)
# pack 安排布局；expand 分配多余空间，fill="both" 让控件横纵填充所分配的空间。
page.pack(fill="both", expand=True)
# Label 显示文字或图片；font 元组指定字体和字号；创建后直接 pack。
ttk.Label(page, text="AI 车牌识别与停车管理系统", font=("Microsoft YaHei", 16)).pack()
# 保存预览控件供函数修改；anchor 控制内容在控件内部的位置，不是控件本身的位置。
preview = ttk.Label(page, text="暂无车牌图片", anchor="center")
# 横向填满；即使获得额外垂直空间，也不纵向拉伸控件（未设 fill="y"）。
preview.pack(fill="x", expand=True)
# 独立按钮容器，便于将多个按钮作为一组排列。
buttons = ttk.Frame(page)
# pady：上下外部间距；padx：左右外部间距；与内部 padding 不同。
buttons.pack(pady=6)
# command=choose 传入函数，等点击再调用；写 choose() 会立即执行。
# side="left" 让同一容器的按钮依次横向排列，padx=3 是左右各 3 像素。
ttk.Button(buttons, text="上传图片", command=choose).pack(side="left", padx=3)
ttk.Button(buttons, text="开始识别 / 重试", command=recognize).pack(side="left", padx=3)
ttk.Button(buttons, text="清除图片", command=clear).pack(side="left", padx=3)
# textvariable 绑定动态文字；foreground 设置文字颜色，#165e82 是十六进制颜色值。
ttk.Label(page, textvariable=status, foreground="#165e82").pack(pady=6)
# 车牌操作行；Frame 本身不会自动横向排列，需由内部控件的 pack(side="left") 决定。
row = ttk.Frame(page)
row.pack(pady=5)
ttk.Label(row, text="车牌号码 ").pack(side="left")
# Entry 是单行输入框；width=14 约为 14 个字符宽度，不是像素。
ttk.Entry(row, textvariable=plate, width=14).pack(side="left", padx=3)
ttk.Button(row, text="确认", command=confirm).pack(side="left", padx=3)
# lambda 让点击事件可以向同一个函数传递不同参数。
# lambda: 创建一个无参数的小函数，等点击时再执行 register("车辆进入")。
# 不带参数可用 command=confirm；要带参数时这里用 lambda 包起来，避免创建按钮时立刻调用。
ttk.Button(row, text="车辆进入", command=lambda: register("车辆进入")).pack(side="left", padx=3)
ttk.Button(row, text="车辆离开", command=lambda: register("车辆离开")).pack(side="left", padx=3)
# 查询区独立容器；输入框绑定 query，查询按钮调用 refresh。
search = ttk.Frame(page)
search.pack(pady=8)
ttk.Entry(search, textvariable=query, width=18).pack(side="left", padx=3)
ttk.Button(search, text="查询记录（留空显示全部）", command=refresh).pack(side="left")
# Treeview 在此用作表格；columns 是列的字符串标识，与同名 Python 变量无关。
# show="headings" 隐藏默认树形列，显示数据列表头；height=6 是可见行数，不是记录上限。
table = ttk.Treeview(page, columns=("plate", "action"), show="headings", height=6)
# heading 根据内部列标识设置用户看到的标题。
table.heading("plate", text="车牌号码")
table.heading("action", text="进出操作")
# 表格横向填满分配空间。
table.pack(fill="x")

# 6. 等待用户点击。导入本文件做测试时跳过主循环。
# 直接运行文件时条件成立；import 时只跳过此代码块，前面创建窗口的代码仍执行。
if __name__ == "__main__":
    # 启动事件循环，处理点击、输入和窗口刷新，直到窗口关闭。
    root.mainloop()

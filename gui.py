#import the tkinter,numpy tools
import tkinter as tk
import numpy as np
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk

#initialize the window setting and variables
original_img = img = bgr_img = photo = crop_win = canvas = display_img = crop_photo = None
confirmed_plate, parked, records, start_x, start_y, end_x, end_y = "", set(), [], 0, 0, 0, 0
root = tk.Tk()
root.title("AI License Plate Recognition and Parking System")
root.geometry("650x560")
plate_var, search_var, status_var = tk.StringVar(), tk.StringVar(), tk.StringVar(value="Please upload an image first.")

def show_image(new_img, message):
    global img, photo, bgr_img, confirmed_plate
    img, bgr_img, confirmed_plate = new_img, None, ""
    plate_var.set("")
    small = img.copy()
    small.thumbnail((510, 145))
    photo = ImageTk.PhotoImage(small)
    image_label.config(image=photo, text="")
    status_var.set(message)
def upload_image():
    global original_img
    path = filedialog.askopenfilename(filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp")])
    if path:
        original_img = Image.open(path).convert("RGB")
        show_image(original_img, "Image loaded. Crop the plate or click Recognize.")
def mouse_down(event):
    global start_x, start_y, end_x, end_y
    start_x, start_y = end_x, end_y = event.x, event.y
    canvas.delete("box")
    canvas.create_rectangle(start_x, start_y, end_x, end_y, outline="red", width=2, tags="box")
def mouse_move(event):
    global end_x, end_y
    end_x, end_y = event.x, event.y
    canvas.coords("box", start_x, start_y, end_x, end_y)
def confirm_crop():
    x1, x2, y1, y2 = min(start_x, end_x), max(start_x, end_x), min(start_y, end_y), max(start_y, end_y)
    if x2 - x1 < 10 or y2 - y1 < 10:
        return messagebox.showinfo("Notice", "Please select a valid plate area.")
    xs, ys = original_img.width / display_img.width, original_img.height / display_img.height
    show_image(original_img.crop((round(x1 * xs), round(y1 * ys), round(x2 * xs), round(y2 * ys))), "Plate cropped. Click Recognize.")
    crop_win.destroy()
def open_crop():
    global crop_win, canvas, display_img, crop_photo, start_x, start_y, end_x, end_y
    if original_img is None:
        return messagebox.showinfo("Notice", "Please upload an image first.")
    start_x = start_y = end_x = end_y = 0
    display_img = original_img.copy()
    display_img.thumbnail((800, 520))
    crop_win = tk.Toplevel(root)
    crop_win.title("Drag to select the license plate")
    canvas = tk.Canvas(crop_win, width=display_img.width, height=display_img.height, cursor="cross")
    canvas.pack(padx=10, pady=8)
    crop_photo = ImageTk.PhotoImage(display_img)
    canvas.create_image(0, 0, image=crop_photo, anchor="nw")
    canvas.bind("<ButtonPress-1>", mouse_down)
    canvas.bind("<B1-Motion>", mouse_move)
    ttk.Button(crop_win, text="Confirm Crop", command=confirm_crop).pack(pady=6)
def recognize():
    global bgr_img, confirmed_plate
    if img is None:
        return messagebox.showinfo("Notice", "Please upload an image first.")
    bgr_img, confirmed_plate = np.array(img, dtype=np.uint8)[:, :, [2, 1, 0]], ""
    plate_var.set("VAB1234")
    status_var.set("Demo result only. Check the plate and click Confirm.")
def confirm():
    global confirmed_plate
    plate = plate_var.get().strip().upper()
    plate_var.set(plate)
    confirmed_plate = ""
    if plate == "":
        return messagebox.showinfo("Notice", "Please enter a plate.")
    confirmed_plate = plate
    status_var.set("Plate " + plate + " confirmed. Choose Entry or Exit.")
def vehicle_entry():
    if confirmed_plate == "" or plate_var.get().strip().upper() != confirmed_plate:
        return messagebox.showinfo("Notice", "Please confirm the plate first.")
    if confirmed_plate in parked:
        return messagebox.showwarning("Error", "This vehicle is already parked.")
    parked.add(confirmed_plate)
    records.append((confirmed_plate, "Vehicle Entry"))
    search_var.set("")
    show_records()
    status_var.set("Vehicle entered. Parked now: " + str(len(parked)))
def vehicle_exit():
    if confirmed_plate == "" or plate_var.get().strip().upper() != confirmed_plate:
        return messagebox.showinfo("Notice", "Please confirm the plate first.")
    if confirmed_plate not in parked:
        return messagebox.showwarning("Error", "This vehicle is not currently parked.")
    parked.remove(confirmed_plate)
    records.append((confirmed_plate, "Vehicle Exit"))
    search_var.set("")
    show_records()
    status_var.set("Vehicle exited. Parked now: " + str(len(parked)))
def show_records():
    keyword = search_var.get().strip().upper()
    for item in table.get_children():
        table.delete(item)
    for record in records:
        if keyword in record[0]:
            table.insert("", "end", values=record)

#set the labels,buttons and other entries in the frame of root.
ttk.Label(root, text="AI License Plate Recognition and Parking System", font=("Arial", 14)).pack(pady=(12, 4))
image_label = ttk.Label(root, text="No plate image", anchor="center")
image_label.pack(fill="x", expand=True)
button_frame = ttk.Frame(root)
button_frame.pack(pady=6)
ttk.Button(button_frame, text="Upload Image", command=upload_image).pack(side="left", padx=3)
ttk.Button(button_frame, text="Crop Plate", command=open_crop).pack(side="left", padx=3)
ttk.Button(button_frame, text="Recognize", command=recognize).pack(side="left", padx=3)
ttk.Label(root, textvariable=status_var, foreground="#165e82").pack(pady=6)
plate_frame = ttk.Frame(root)
plate_frame.pack(pady=5)
ttk.Label(plate_frame, text="License Plate").pack(side="left")
ttk.Entry(plate_frame, textvariable=plate_var, width=14).pack(side="left", padx=3)
ttk.Button(plate_frame, text="Confirm", command=confirm).pack(side="left", padx=3)
ttk.Button(plate_frame, text="Vehicle Entry", command=vehicle_entry).pack(side="left", padx=3)
ttk.Button(plate_frame, text="Vehicle Exit", command=vehicle_exit).pack(side="left", padx=3)
search_frame = ttk.Frame(root)
search_frame.pack(pady=8)
ttk.Entry(search_frame, textvariable=search_var, width=18).pack(side="left", padx=3)
ttk.Button(search_frame, text="Search Records", command=show_records).pack(side="left")
table = ttk.Treeview(root, columns=("License Plate", "Operation"), show="headings", height=6)
table.heading("License Plate", text="License Plate")
table.heading("Operation", text="Operation")
table.pack(fill="x", padx=16, pady=(0, 12))
root.mainloop()

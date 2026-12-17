"""
AI License Plate Recognition and Parking Management System (Integrated Entry)

Team module integration:
- Member 01 (dataset.py): 36-class (0-9, A-Z) 32x32 grayscale dataset pipeline
- Member 02 (train.py & character_model.keras): CNN model training & saved model
- Member 03 (preprocess.py): OpenCV character segmentation (segment_characters)
- Member 04 (recgnize.py): Keras character recognition (recognize_plate)
- Member 05 (gui.py): Tkinter & Pillow user interface workflow
- Member 06 (parking.py & records.csv): Parking check-in/out & CSV persistence

Usage:
    python main.py          # Launch the integrated desktop application
    python main.py --train  # Run Member 01 + Member 02 offline training pipeline
"""

import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from parking import MAX_PLATE_LEN, MIN_PLATE_LEN, ParkingManager, format_duration
from preprocess import segment_characters
import recgnize


VALID_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
CONFUSING_CHARS = set("O0I1B8S5Z2")
LOW_CONF_THRESHOLD = 0.80

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV_PATH = os.path.join(BASE_DIR, "records.csv")


def clean_plate(text):
    text = text.strip().upper()
    text = text.replace(" ", "")
    text = text.replace("-", "")
    return text


def is_valid_plate(plate):
    if len(plate) < MIN_PLATE_LEN or len(plate) > MAX_PLATE_LEN:
        return False
    for ch in plate:
        if ch not in VALID_CHARS:
            return False
    return True


def run_recognition_pipeline(bgr_img):
    """Connect Member 03 (preprocess) and Member 04 (recgnize) + Member 01/02 model."""
    char_images = segment_characters(bgr_img)
    if not char_images:
        return {
            "ok": False,
            "plate": "",
            "details": [],
            "avg_conf": 0.0,
            "review_note": "",
            "message": "No characters detected. Please crop closer to the plate or type manually.",
        }

    plate, details = recgnize.recognize_plate(char_images)
    if not plate:
        return {
            "ok": False,
            "plate": "",
            "details": details,
            "avg_conf": 0.0,
            "review_note": "",
            "message": "Recognition returned an empty result. Please retry or type manually.",
        }

    avg_conf = sum(conf for _, conf in details) / len(details) if details else 0.0
    notes = []
    for index, (char, conf) in enumerate(details, start=1):
        if conf < LOW_CONF_THRESHOLD:
            notes.append(f"#{index} '{char}' ({conf:.0%})")
        elif char in CONFUSING_CHARS:
            notes.append(f"#{index} '{char}'")

    review_note = ""
    if notes:
        review_note = "Please double-check: " + ", ".join(notes[:4])

    return {
        "ok": True,
        "plate": plate,
        "details": details,
        "avg_conf": avg_conf,
        "review_note": review_note,
        "message": f"Recognized {plate} (avg confidence {avg_conf:.1%}). Check and click Confirm.",
    }


def run_app(csv_path=DEFAULT_CSV_PATH):
    manager = ParkingManager(csv_path=csv_path)

    state = {
        "original_img": None,
        "img": None,
        "bgr_img": None,
        "photo": None,
        "confirmed_plate": "",
        "crop_win": None,
        "canvas": None,
        "display_img": None,
        "crop_photo": None,
        "start_x": 0,
        "start_y": 0,
        "end_x": 0,
        "end_y": 0,
    }

    root = tk.Tk()
    root.title("AI License Plate Recognition and Parking System")
    root.geometry("780x610")

    plate_var = tk.StringVar()
    search_var = tk.StringVar()
    count_var = tk.StringVar()
    status_var = tk.StringVar(value="Please upload a car or plate image first.")
    review_var = tk.StringVar(value="")

    def update_count():
        count_var.set("Currently Parked: " + str(manager.current_count()))

    def show_image(new_img, message):
        state["img"] = new_img
        state["bgr_img"] = None
        state["confirmed_plate"] = ""
        plate_var.set("")
        review_var.set("")

        if new_img is None:
            state["original_img"] = None
            state["photo"] = None
            image_label.config(image="", text="No plate image")
        else:
            small = new_img.copy()
            small.thumbnail((540, 150))
            state["photo"] = ImageTk.PhotoImage(small)
            image_label.config(image=state["photo"], text="")

        status_var.set(message)

    def upload_image():
        path = filedialog.askopenfilename(
            filetypes=[
                ("Image Files", "*.png *.jpg *.jpeg *.bmp"),
                ("All Files", "*.*"),
            ]
        )
        if not path:
            return
        try:
            with Image.open(path) as file:
                state["original_img"] = file.convert("RGB")
            show_image(state["original_img"], "Image loaded. Crop the plate or click Recognize.")
        except Exception:
            messagebox.showwarning("Error", "Please select a valid image file.")

    def clear_image():
        show_image(None, "Image cleared. Please upload a new image.")

    def mouse_down(event):
        state["start_x"] = event.x
        state["start_y"] = event.y
        state["end_x"] = event.x
        state["end_y"] = event.y
        state["canvas"].delete("box")
        state["canvas"].create_rectangle(
            event.x, event.y, event.x, event.y,
            outline="red", width=2, tags="box"
        )

    def mouse_move(event):
        state["end_x"] = event.x
        state["end_y"] = event.y
        state["canvas"].coords(
            "box", state["start_x"], state["start_y"], state["end_x"], state["end_y"]
        )

    def confirm_crop():
        x1 = min(state["start_x"], state["end_x"])
        x2 = max(state["start_x"], state["end_x"])
        y1 = min(state["start_y"], state["end_y"])
        y2 = max(state["start_y"], state["end_y"])

        if x2 - x1 < 10 or y2 - y1 < 10:
            messagebox.showinfo("Notice", "Please select a valid plate area.", parent=state["crop_win"])
            return

        orig = state["original_img"]
        disp = state["display_img"]
        xs = orig.width / disp.width
        ys = orig.height / disp.height

        left = max(0, min(orig.width, round(x1 * xs)))
        right = max(0, min(orig.width, round(x2 * xs)))
        top = max(0, min(orig.height, round(y1 * ys)))
        bottom = max(0, min(orig.height, round(y2 * ys)))

        if right <= left or bottom <= top:
            messagebox.showinfo("Notice", "Please select an area inside the image.", parent=state["crop_win"])
            return

        cropped = orig.crop((left, top, right, bottom))
        show_image(cropped, "Plate cropped. Click Recognize.")
        state["crop_win"].destroy()

    def restore_image():
        show_image(state["original_img"], "Original image restored.")
        state["crop_win"].destroy()

    def open_crop():
        if state["original_img"] is None:
            messagebox.showinfo("Notice", "Please upload an image first.")
            return
        if state["crop_win"] is not None and state["crop_win"].winfo_exists():
            state["crop_win"].lift()
            return

        state["start_x"] = 0
        state["start_y"] = 0
        state["end_x"] = 0
        state["end_y"] = 0

        disp = state["original_img"].copy()
        disp.thumbnail((800, 520))
        state["display_img"] = disp

        win = tk.Toplevel(root)
        win.title("Drag to select the license plate")
        win.grab_set()
        state["crop_win"] = win

        canvas = tk.Canvas(win, width=disp.width, height=disp.height, cursor="cross")
        canvas.pack(padx=10, pady=8)
        state["canvas"] = canvas

        state["crop_photo"] = ImageTk.PhotoImage(disp)
        canvas.create_image(0, 0, image=state["crop_photo"], anchor="nw")
        canvas.bind("<ButtonPress-1>", mouse_down)
        canvas.bind("<B1-Motion>", mouse_move)

        btn_row = ttk.Frame(win)
        btn_row.pack(pady=6)
        ttk.Button(btn_row, text="Confirm Crop", command=confirm_crop).pack(side="left", padx=4)
        ttk.Button(btn_row, text="Restore Original", command=restore_image).pack(side="left", padx=4)
        ttk.Button(btn_row, text="Cancel", command=win.destroy).pack(side="left", padx=4)

    def recognize():
        if state["img"] is None:
            messagebox.showinfo("Notice", "Please upload an image first.")
            return

        status_var.set("Recognizing license plate, please wait...")
        review_var.set("")
        root.update_idletasks()

        # Convert PIL RGB image to OpenCV BGR uint8 array for Member 03
        bgr_img = np.array(state["img"].convert("RGB"), dtype=np.uint8)[:, :, [2, 1, 0]]
        state["bgr_img"] = bgr_img
        state["confirmed_plate"] = ""

        try:
            result = run_recognition_pipeline(bgr_img)
        except FileNotFoundError as err:
            status_var.set("Model file not found. You can still type the plate manually.")
            messagebox.showerror("Model Missing", str(err))
            return
        except Exception as err:
            status_var.set("Recognition failed. You can retry or enter the plate manually.")
            messagebox.showerror("Recognition Error", str(err))
            return

        if not result["ok"]:
            status_var.set(result["message"])
            messagebox.showwarning("Recognition Notice", result["message"])
            return

        plate_var.set(result["plate"])
        status_var.set(result["message"])
        review_var.set(result["review_note"])

    def confirm():
        plate = clean_plate(plate_var.get())
        plate_var.set(plate)
        state["confirmed_plate"] = ""

        if not plate:
            messagebox.showinfo("Notice", "Please enter a license plate.")
            return
        if not is_valid_plate(plate):
            messagebox.showinfo(
                "Notice",
                f"Enter a valid plate ({MIN_PLATE_LEN}-{MAX_PLATE_LEN} chars, A-Z and 0-9 only).",
            )
            return

        state["confirmed_plate"] = plate
        status_var.set("Plate " + plate + " confirmed. Choose Vehicle Entry or Exit.")

    def check_confirmed():
        plate = clean_plate(plate_var.get())
        if state["confirmed_plate"] == "" or plate != state["confirmed_plate"]:
            messagebox.showinfo("Notice", "Please click Confirm after checking or editing the plate.")
            return False
        return True

    def vehicle_entry():
        if not check_confirmed():
            return

        try:
            res = manager.check_in(state["confirmed_plate"])
        except OSError as err:
            manager.load()
            msg = "Failed to save records.csv. Please close Excel or other programs using the file."
            status_var.set(msg)
            messagebox.showerror("File Save Error", f"{msg}\n\nDetails: {err}")
            return

        if not res["ok"]:
            messagebox.showwarning("Entry Blocked", res["message"])
            status_var.set(res["message"])
            return

        search_var.set("")
        show_records()
        update_count()
        status_var.set(res["message"])

    def vehicle_exit():
        if not check_confirmed():
            return

        try:
            res = manager.check_out(state["confirmed_plate"])
        except OSError as err:
            manager.load()
            msg = "Failed to save records.csv. Please close Excel or other programs using the file."
            status_var.set(msg)
            messagebox.showerror("File Save Error", f"{msg}\n\nDetails: {err}")
            return

        if not res["ok"]:
            messagebox.showwarning("Exit Blocked", res["message"])
            status_var.set(res["message"])
            return

        search_var.set("")
        show_records()
        update_count()
        status_var.set(res["message"])

    def show_records():
        keyword = clean_plate(search_var.get())
        for item in table.get_children():
            table.delete(item)

        sorted_records = sorted(
            manager.records,
            key=lambda r: r["enter_time"],
            reverse=True,
        )
        for rec in sorted_records:
            if keyword in rec["plate"]:
                exit_time = rec["exit_time"] if rec["exit_time"] else "-"
                duration = format_duration(rec["duration_minutes"])
                status_text = "Parked" if not rec["exit_time"] else "Exited"
                table.insert(
                    "",
                    "end",
                    values=(rec["plate"], rec["enter_time"], exit_time, duration, status_text),
                )

    # Header bar
    header = ttk.Frame(root)
    header.pack(fill="x", padx=16, pady=(12, 4))
    ttk.Label(
        header,
        text="AI License Plate Recognition and Parking System",
        font=("Arial", 14, "bold"),
    ).pack(side="left")
    ttk.Label(
        header,
        textvariable=count_var,
        font=("Arial", 11),
        foreground="#1e7e34",
    ).pack(side="right")

    # Image preview area
    image_label = ttk.Label(root, text="No plate image", anchor="center")
    image_label.pack(fill="x", expand=True, padx=16, pady=4)

    # Image action buttons
    button_frame = ttk.Frame(root)
    button_frame.pack(pady=6)
    ttk.Button(button_frame, text="Upload Image", command=upload_image).pack(side="left", padx=4)
    ttk.Button(button_frame, text="Crop Plate", command=open_crop).pack(side="left", padx=4)
    ttk.Button(button_frame, text="Recognize / Retry", command=recognize).pack(side="left", padx=4)
    ttk.Button(button_frame, text="Clear Image", command=clear_image).pack(side="left", padx=4)

    # Status and review reminder
    ttk.Label(root, textvariable=status_var, foreground="#165e82", wraplength=740).pack(pady=(4, 2))
    ttk.Label(root, textvariable=review_var, foreground="#b45309", wraplength=740).pack(pady=(0, 4))

    # Plate confirmation & parking action bar
    plate_frame = ttk.Frame(root)
    plate_frame.pack(pady=5)
    ttk.Label(plate_frame, text="License Plate").pack(side="left")
    ttk.Entry(plate_frame, textvariable=plate_var, width=14, font=("Consolas", 11, "bold")).pack(side="left", padx=4)
    ttk.Button(plate_frame, text="Confirm", command=confirm).pack(side="left", padx=3)
    ttk.Button(plate_frame, text="Vehicle Entry", command=vehicle_entry).pack(side="left", padx=3)
    ttk.Button(plate_frame, text="Vehicle Exit", command=vehicle_exit).pack(side="left", padx=3)

    # Search bar
    search_frame = ttk.Frame(root)
    search_frame.pack(pady=8)
    ttk.Entry(search_frame, textvariable=search_var, width=20).pack(side="left", padx=4)
    ttk.Button(search_frame, text="Search Records (Empty for All)", command=show_records).pack(side="left")

    # Parking records table (with vertical scrollbar)
    table_frame = ttk.Frame(root)
    table_frame.pack(fill="both", expand=True, padx=16, pady=(0, 12))

    columns = ("Plate", "Entry Time", "Exit Time", "Duration", "Status")
    table = ttk.Treeview(table_frame, columns=columns, show="headings", height=7)
    widths = {"Plate": 110, "Entry Time": 165, "Exit Time": 165, "Duration": 115, "Status": 80}
    for col in columns:
        table.heading(col, text=col)
        table.column(col, width=widths[col], anchor="center")

    scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=table.yview)
    table.configure(yscrollcommand=scrollbar.set)
    table.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")

    # Load existing CSV records at startup
    update_count()
    show_records()

    root.mainloop()


if __name__ == "__main__":
    if "--train" in sys.argv:
        # Remove --train before forwarding any remaining args to Member 02's train.py
        sys.argv = [sys.argv[0]] + [arg for arg in sys.argv[1:] if arg != "--train"]
        import train
        train.main()
    else:
        run_app()

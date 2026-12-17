import csv
import os
from datetime import datetime

TIME_FMT = "%Y-%m-%d %H:%M:%S"
FIELDS = ["plate", "enter_time", "exit_time", "duration_minutes"]
MIN_PLATE_LEN = 4
MAX_PLATE_LEN = 10


def format_duration(minutes):
    if minutes is None:
        return "-"
    hours, mins = divmod(int(minutes), 60)
    if hours:
        return "%d hours %d mins" % (hours, mins)
    return "%d mins" % mins
class ParkingManager:
    def __init__(self, csv_path="records.csv", clock=None):
        self.csv_path = csv_path
        self._clock = clock or datetime.now
        self.records = []
        self.load()

    def load(self):
        self.records = []
        if not os.path.exists(self.csv_path):
            self.save()
            return
        try:
            with open(self.csv_path, "r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    plate = (row.get("plate") or "").strip()
                    if not plate:
                        continue
                    raw = (row.get("duration_minutes") or "").strip()
                    self.records.append({
                        "plate": plate,
                        "enter_time": (row.get("enter_time") or "").strip(),
                        "exit_time": (row.get("exit_time") or "").strip(),
                        "duration_minutes": int(raw) if raw.isdigit() else None,
                    })
        except (OSError, csv.Error, UnicodeDecodeError):
            self.records = []

    def save(self):
        tmp = self.csv_path + ".tmp"
        with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in self.records:
                w.writerow({
                    "plate": r["plate"],
                    "enter_time": r["enter_time"],
                    "exit_time": r["exit_time"],
                    "duration_minutes": "" if r["duration_minutes"] is None else r["duration_minutes"],
                })
        os.replace(tmp, self.csv_path)

    def _normalize(self, plate):
        return (plate or "").strip().upper().replace(" ", "")

    def _find_open_record(self, plate):
        for rec in reversed(self.records):
            if rec["plate"] == plate and not rec["exit_time"]:
                return rec
        return None

    def current_count(self):
        return sum(1 for r in self.records if not r["exit_time"])

    def list_in_parking(self):
        cars = [r for r in self.records if not r["exit_time"]]
        cars.sort(key=lambda r: r["enter_time"])
        return cars

    def check_in(self, plate):
        plate = self._normalize(plate)
        if not plate:
            return {"ok": False, "message": "License plate cannot be empty.", "data": None}
        if not (MIN_PLATE_LEN <= len(plate) <= MAX_PLATE_LEN):
            return {"ok": False,
                    "message": "Invalid plate length (%d chars). Please check." % len(plate),
                    "data": None}
        opened = self._find_open_record(plate)
        if opened is not None:
            return {"ok": False,
                    "message": "%s is already parked (entered at %s). Duplicate entry is not allowed." % (plate, opened["enter_time"]),
                    "data": opened}
        rec = {"plate": plate,
               "enter_time": self._clock().strftime(TIME_FMT),
               "exit_time": "",
               "duration_minutes": None}
        self.records.append(rec)
        self.save()
        return {"ok": True,
                "message": "%s checked in successfully (%s)." % (plate, rec["enter_time"]),
                "data": rec}
    def query(self, plate):
        plate = self._normalize(plate)
        hits = [r for r in self.records if r["plate"] == plate]
        hits.sort(key=lambda r: r["enter_time"], reverse=True)
        return hits
    @staticmethod
    def _minutes_between(enter_str, exit_str):
        enter = datetime.strptime(enter_str, TIME_FMT)
        leave = datetime.strptime(exit_str, TIME_FMT)
        seconds = (leave - enter).total_seconds()
        return max(0, int(seconds // 60))
    def check_out(self, plate):
        plate = self._normalize(plate)
        if not plate:
            return {"ok": False, "message": "License plate cannot be empty.", "data": None}
        opened = self._find_open_record(plate)
        if opened is None:
            if self.query(plate):
                msg = "%s has already exited. No need to check out again." % plate
            else:
                msg = "No active entry record found for %s. Please check in first." % plate
            return {"ok": False, "message": msg, "data": None}
        opened["exit_time"] = self._clock().strftime(TIME_FMT)
        opened["duration_minutes"] = self._minutes_between(opened["enter_time"],
                                                           opened["exit_time"])
        self.save()
        return {"ok": True,
                "message": "%s checked out successfully. Parking duration: %s." % (plate, format_duration(opened["duration_minutes"])),
                "data": opened}
    
    

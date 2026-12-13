"""
00.py - เลือกชุดข้อมูลใน output/raw แล้วแสดงเป็นกราฟ

Input : output/raw/<ชื่อไฟล์>.csv (จาก 01.py) คอลัมน์ time, value (และ datetime ถ้ามี)
Output: pict/<ชื่อไฟล์>.png

วิธีเลือกไฟล์:
  แก้ RAW_FILE ด้านล่าง หรือระบุตอนรัน:  python 00.py 20240522_RTORQUE
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# ---------------- ตั้งค่า ----------------
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "output" / "raw"
PICT_DIR = BASE_DIR / "pict"
PICT_DIR.mkdir(parents=True, exist_ok=True)

RAW_FILE = "20240608_RSPEED.csv"   # เลือก 1 ไฟล์ใน output/raw    20240608_RSPEED  20240608_CSPEED


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else RAW_FILE
    if not name.endswith(".csv"):
        name += ".csv"
    raw_file = RAW_DIR / name
    if not raw_file.exists():
        have = ", ".join(sorted(p.stem for p in RAW_DIR.glob("*.csv") if not p.stem.endswith("_info")))
        raise FileNotFoundError(f"ไม่พบ {raw_file}\nไฟล์ที่มีใน raw: {have or '-'}")

    df = pd.read_csv(raw_file)
    if "datetime" in df.columns:
        x, xlabel = pd.to_datetime(df["datetime"]), "Time"
    else:
        x, xlabel = df["time"], "Time (s)"

    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.plot(x, df["value"], lw=0.6)
    ax.set(title=raw_file.stem, xlabel=xlabel, ylabel=raw_file.stem.split("_")[-1])
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()

    out = PICT_DIR / f"{raw_file.stem}.png"
    fig.savefig(out, dpi=130)
    print(f"บันทึกรูป: {out}")
    plt.show()


if __name__ == "__main__":
    main()
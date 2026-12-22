"""
01.py - อ่านไฟล์ Excel และแปลงทุกสัญญาณเป็นรูปแบบ "ค่ากับเวลา" พร้อมใช้กับ 02.py

Input : FE-2/dataset/Data-ML-Inverter fault.xlsx
Output: FE-2/output/raw/<YYYYMMDD>_<CH>.csv   คอลัมน์ time (วินาทีนับจากจุดแรก), value, datetime
        FE-2/output/raw/<YYYYMMDD>_info.csv   สรุปข้อมูลแต่ละช่อง

ชื่อช่อง <CH> ต้องเป็นตัวอักษร A-Z ล้วน (ไม่มี _ หรือตัวเลข) เพราะ 02.py ใช้ส่วนหลัง "_" ตัวสุดท้ายเป็นชื่อช่อง
และ 03.py ใช้ regex ^[A-Z]+_ แยกกลุ่ม feature -> กำหนดชื่อย่อใน CHANNEL_MAP

วิธีเลือก sheet:
  แก้ SHEETS ด้านล่าง เช่น ["8"], ["8", "7"] หรือ None (ทุก sheet)
  หรือระบุตอนรัน:  python 01.py 8      python 01.py 8 7 6      python 01.py all      python 01.py list
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------- ตั้งค่า ----------------
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "dataset" / "Data-ML-Inverter fault.xlsx"
OUT_DIR = BASE_DIR / "output" / "raw"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SHEETS = ["27"]              # sheet ที่จะอ่าน, None = ทุก sheet
TIME_COL = "Time"
TIME_FORMAT = "%d-%b-%y %H:%M:%S"   # รูปแบบเวลาเมื่อเก็บเป็นข้อความ เช่น 22-May-24 00:00:00
FS_EXPECTED = 1.0           # Hz (ข้อมูลทีละ 1 วินาที) ใช้สร้างแกนเวลาที่สม่ำเสมอ
FILL_GAP_S = 5              # ช่องว่างที่ยาวไม่เกินกี่วินาทีให้เติมด้วย linear interpolation (ยาวกว่านี้ปล่อยเป็น NaN)

# ชื่อคอลัมน์ใน Excel -> ชื่อย่อช่อง (A-Z ล้วน)
CHANNEL_MAP = {
    "1EPL_CENTER_SPEED": "CSPEED",                          # ความเร็วกลางไลน์
    "1EPL_SPEED_TIN_DRAGOUT_TANK_#2SINK_ROLL": "RSPEED",    # ความเร็ว sink roll #2 ถัง tin dragout
    "1EPL_TORQUE_TIN_DRAGOUT_TANK_#2SINK_ROLL": "RTORQUE",  # แรงบิด sink roll #2 ถัง tin dragout
    "1EPL_WIDTH_PRESENT": "WIDTH",                          # ความกว้างแผ่นปัจจุบัน
    "1EPL_THICKNESS_PRESENT": "THICK",                      # ความหนาแผ่นปัจจุบัน
}


def channel_tag(col: str) -> str:
    """ชื่อย่อช่อง: ใช้ CHANNEL_MAP ก่อน ถ้าไม่มีให้สร้างจากตัวอักษรในชื่อคอลัมน์ (ตัด prefix 1EPL_)"""
    if col in CHANNEL_MAP:
        return CHANNEL_MAP[col]
    tag = re.sub(r"[^A-Z]", "", re.sub(r"^\d*[A-Z]+_", "", col.upper()))
    return tag or "CH"


def parse_time(s: pd.Series) -> pd.Series:
    """แปลงคอลัมน์เวลาเป็น datetime (รองรับทั้งค่า datetime ของ Excel และข้อความ)"""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    t = pd.to_datetime(s.astype(str).str.strip(), format=TIME_FORMAT, errors="coerce")
    if t.isna().mean() > 0.5:                                   # รูปแบบไม่ตรง -> ให้ pandas เดาเอง
        t = pd.to_datetime(s, errors="coerce", dayfirst=True)
    return t


def list_sheets() -> list[str]:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์: {DATA_FILE}")
    return pd.ExcelFile(DATA_FILE).sheet_names


def convert(sheet: str) -> pd.DataFrame:
    """อ่าน 1 sheet แล้วบันทึกทุกช่องเป็น CSV คืนตารางสรุป"""
    df = pd.read_excel(DATA_FILE, sheet_name=sheet)
    df.columns = [str(c).strip() for c in df.columns]
    if TIME_COL not in df.columns:
        raise KeyError(f"sheet {sheet}: ไม่พบคอลัมน์ '{TIME_COL}' (มี: {list(df.columns)})")

    # ---- เวลา: แปลง เรียง ตัดซ้ำ แล้วจัดให้อยู่บนแกนทุก 1/FS วินาที ----
    df[TIME_COL] = parse_time(df[TIME_COL])
    n_raw = len(df)
    df = df.dropna(subset=[TIME_COL]).sort_values(TIME_COL)
    n_dup = int(df[TIME_COL].duplicated().sum())
    df = df.drop_duplicates(subset=TIME_COL, keep="first").set_index(TIME_COL)
    if df.empty:
        raise ValueError(f"sheet {sheet}: ไม่มีแถวที่อ่านเวลาได้")

    step = pd.Timedelta(seconds=1 / FS_EXPECTED)
    grid = pd.date_range(df.index[0], df.index[-1], freq=step)
    n_missing_rows = len(grid) - len(df.index.intersection(grid))
    df = df.reindex(grid)                                       # แถวที่หายไปกลายเป็น NaN

    t0 = grid[0]
    t_sec = (grid - t0).total_seconds().to_numpy()
    stem = t0.strftime("%Y%m%d")                                 # ใช้วันที่จริงในข้อมูล ไม่ใช่ชื่อ sheet

    print(f"\n{'=' * 70}\nsheet '{sheet}' -> {stem}  ({t0} ถึง {grid[-1]})\n{'=' * 70}")
    print(f"  แถวเดิม {n_raw:,} | เวลาซ้ำ {n_dup} | แถวที่ขาด {n_missing_rows} | หลังจัดแกนเวลา {len(grid):,} จุด")

    info, used = [], {}
    for col in df.columns:
        tag = channel_tag(col)
        if tag in used:
            raise ValueError(f"ชื่อย่อซ้ำ: '{col}' และ '{used[tag]}' -> {tag} (แก้ CHANNEL_MAP)")
        used[tag] = col

        x = pd.to_numeric(df[col], errors="coerce")             # ค่าที่ไม่ใช่ตัวเลขกลายเป็น NaN
        n_nan = int(x.isna().sum())
        x = x.interpolate(method="linear", limit=int(FILL_GAP_S * FS_EXPECTED), limit_area="inside")
        n_left = int(x.isna().sum())

        out = OUT_DIR / f"{stem}_{tag}.csv"
        pd.DataFrame({"time": t_sec, "value": x.to_numpy(),
                      "datetime": grid.strftime("%Y-%m-%d %H:%M:%S")}).to_csv(out, index=False)
        info.append({"file": out.name, "channel": tag, "signal": col,
                     "n_points": len(x), "duration_s": len(x) / FS_EXPECTED, "fs_hz": FS_EXPECTED,
                     "rpm": np.nan, "nan_before_fill": n_nan, "nan_after_fill": n_left,
                     "min": x.min(), "max": x.max(), "mean": x.mean(),
                     "start": str(t0), "end": str(grid[-1]), "source": f"{DATA_FILE.name} [{sheet}]"})
        print(f"  {tag:<8} <- {col:<42} NaN {n_nan:>5} -> {n_left:>5} | บันทึก {out.name}")

    info_df = pd.DataFrame(info)
    info_df.to_csv(OUT_DIR / f"{stem}_info.csv", index=False)
    return info_df


def main():
    args = sys.argv[1:]
    if args == ["list"]:
        print("sheet ในไฟล์:", ", ".join(list_sheets()))
        return

    sheets = args or SHEETS
    if sheets is None or sheets == ["all"]:
        sheets = list_sheets()

    results = [convert(str(s)) for s in sheets]
    summary = pd.concat(results, ignore_index=True)
    print("\nสรุป:")
    print(summary[["source", "channel", "n_points", "nan_after_fill", "min", "max", "mean"]].to_string(index=False))
    print(f"\nไฟล์อยู่ที่ {OUT_DIR}")
    print("ขั้นต่อไป: ตั้ง RAW_FILE ใน 02.py เป็นไฟล์ที่ต้องการ เช่น", summary["file"].iloc[0])


if __name__ == "__main__":
    main()
"""
01.py - อ่านไฟล์ CWRU (.mat) และแปลงทุกช่องสัญญาณเป็นรูปแบบ "ค่ากับเวลา" พร้อมใช้กับ 02.py

Input : FE/dataset/<STEM>.mat   เช่น 97.mat, 294.mat
Output: FE/output/raw/<STEM>_DE.csv, <STEM>_FE.csv, (<STEM>_BA.csv ถ้ามี)   คอลัมน์ time, value
        FE/output/raw/<STEM>_info.csv                                         สรุปข้อมูลแต่ละช่อง

วิธีเลือกไฟล์:
  แก้ STEMS ด้านล่าง เช่น ["97"], ["294"], ["97", "294"] หรือ None (ทุกไฟล์ .mat ใน dataset)
  หรือระบุตอนรัน:  python 01.py 294      python 01.py 97 294      python 01.py all
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

# ---------------- ตั้งค่า ----------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
OUT_DIR = BASE_DIR / "output" / "raw"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STEMS = ["97"]              # ไฟล์ที่จะอ่าน (ชื่อไฟล์ไม่รวม .mat), None = ทุกไฟล์ใน dataset
FS_DEFAULT = 12_000         # Hz (Normal, 12k Drive End และ Fan End ของ CWRU = 12 kHz)
FS_MAP = {}                 # กำหนด sampling rate รายไฟล์ เช่น {"122": 48_000} สำหรับไฟล์กลุ่ม 48k

CHANNEL_NAMES = {"DE": "Drive End", "FE": "Fan End", "BA": "Base"}


def load_mat(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์: {path}")
    try:
        raw = loadmat(path)
    except Exception as e:
        raise ValueError(f"อ่านไฟล์ไม่ได้: {path.name} (อาจเป็นไฟล์ที่บันทึกจากหน้าเว็บเป็นข้อความ "
                         "ให้ดาวน์โหลดใหม่ด้วย 'Save link as...')") from e
    return {k: v for k, v in raw.items() if not k.startswith("__")}


def convert(stem: str) -> pd.DataFrame:
    """อ่าน <stem>.mat แล้วบันทึกทุกช่องเป็น CSV คืนตารางสรุป"""
    mat_file = DATA_DIR / f"{stem}.mat"
    fs = FS_MAP.get(stem, FS_DEFAULT)
    data = load_mat(mat_file)

    print(f"\n{'=' * 60}\n{mat_file.name}  (sampling rate = {fs:,} Hz)\n{'=' * 60}")
    for k, v in data.items():
        print(f"  {k:<15} shape={v.shape}")

    rpm_key = next((k for k in data if k.endswith("RPM")), None)
    rpm = float(data[rpm_key].ravel()[0]) if rpm_key else np.nan

    info, seen = [], set()
    for key, arr in data.items():
        if not key.endswith("_time"):                # เอาเฉพาะสัญญาณ (*_DE_time, *_FE_time, *_BA_time)
            continue
        ch = key.split("_")[-2]                       # DE / FE / BA
        if ch in seen:                                # บางไฟล์ของ CWRU มีช่องเดียวกันซ้ำ ใช้ตัวแรก
            print(f"  ข้าม {key}: ช่อง {ch} ซ้ำ ใช้ตัวแรกแทน")
            continue
        seen.add(ch)

        x = arr.ravel().astype(float)
        t = np.arange(len(x)) / fs                    # ไฟล์ไม่มี timestamp -> สร้างจาก sampling rate

        out = OUT_DIR / f"{stem}_{ch}.csv"
        pd.DataFrame({"time": t, "value": x}).to_csv(out, index=False)
        info.append({"file": out.name, "channel": ch,
                     "position": CHANNEL_NAMES.get(ch, ch),
                     "n_points": len(x), "duration_s": len(x) / fs,
                     "fs_hz": fs, "rpm": rpm, "source": mat_file.name})
        print(f"  บันทึก {out.name}: {len(x):,} จุด ({len(x) / fs:.2f} s)")

    if not info:
        raise KeyError(f"ไม่พบตัวแปรสัญญาณ (*_time) ใน {mat_file.name}")

    info_df = pd.DataFrame(info)
    info_df.to_csv(OUT_DIR / f"{stem}_info.csv", index=False)
    print(f"  RPM = {rpm:.0f}  (1x = {rpm / 60:.2f} Hz)" if not np.isnan(rpm) else "  ไม่มีข้อมูล RPM")
    return info_df


def main():
    stems = sys.argv[1:] or STEMS
    if stems is None or stems == ["all"]:
        stems = sorted(p.stem for p in DATA_DIR.glob("*.mat"))
        if not stems:
            raise FileNotFoundError(f"ไม่พบไฟล์ .mat ใน {DATA_DIR}")

    results = [convert(str(s).removesuffix(".mat")) for s in stems]
    summary = pd.concat(results, ignore_index=True)
    print(f"\nสรุป:\n{summary[['source', 'channel', 'n_points', 'duration_s', 'fs_hz', 'rpm']].to_string(index=False)}")
    print(f"\nไฟล์อยู่ที่ {OUT_DIR}")
    print(f"ขั้นต่อไป: ตั้ง STEM ใน 02.py–04.py ให้ตรงกับไฟล์ที่ต้องการ ({', '.join(stems)})")


if __name__ == "__main__":
    main()
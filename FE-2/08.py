"""
08.py - ส่งออกข้อมูล feature ที่สกัดแล้ว เพื่อนำไปทำ control chart (แยกไฟล์ตามชุด feature)

ขั้นตอน
  1. อ่านค่า feature ของทุก window จาก 02.py: output/features/<STEM>_time_features.csv  (ค่าจริง ไม่ normalize)
     และรายชื่อ feature ของแต่ละชุดจาก 06.py: output/evaluation/<STEM>/06_selected_features.csv
       TOP_LS, TOP_Mon, TOP_Corr, TOP_Rob = feature อันดับดี TOP_K ตัว แยกตามเกณฑ์ของ 04.py
       TOP_overall                        = feature อันดับดี TOP_K ตัว ตามอันดับรวม
       ALL                                = feature โดเมนเวลาทั้งหมดที่ใช้ได้ (ไม่ผ่านการจัดอันดับ)
  2. เลือกเฉพาะข้อมูลที่สมบูรณ์
       feature: ตัดตัวที่มี NaN / inf ใน window ที่เหลือ หรือมีค่าคงที่ (ใช้ทำ chart ไม่ได้)
       window : ตัด window ที่ข้อมูลดิบไม่ครบ (มีค่าหาย หรือสั้นกว่าขนาด window)
       ทุกชุดใช้ window ชุดเดียวกัน จึงเทียบ chart ระหว่างชุดได้
       EXCLUDE_STOPS = True จะตัด window ที่มีจุดหยุดเครื่องด้วย (ค่าต่ำกว่า STOP_LEVEL)
  3. บันทึกแยกไฟล์ละชุด รูปแบบ  window, feature1, feature2, feature3, ...

Output: output/control_chart/<STEM>/<SET>.csv          1 แถว = 1 window ที่สมบูรณ์, คอลัมน์ = window + feature ของชุดนั้น
        output/control_chart/<STEM>/windows.csv        ทุก window: เวลาเริ่ม, ใช้หรือไม่, เหตุผลที่ตัด
        output/control_chart/<STEM>/features.csv       ทุก feature ของทุกชุด: ใช้หรือไม่, เหตุผลที่ตัด

รัน:  python 08.py                     (รัน 02, 03, 04, 06 ก่อน)
      python 08.py 20240527_CSPEED
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------- ตั้งค่า ----------------
BASE_DIR = Path(__file__).resolve().parent
STEMS = ["20240605_RTORQUE"]
RAW_DIR = BASE_DIR / "output" / "raw"
FEAT_DIR = BASE_DIR / "output" / "features"
EVAL_ROOT = BASE_DIR / "output" / "evaluation"
OUT_ROOT = BASE_DIR / "output" / "control_chart"

SETS = ["TOP_LS", "TOP_Mon", "TOP_Corr", "TOP_Rob", "TOP_overall", "ALL"]   # ชุดที่จะส่งออก (ไฟล์ละชุด)
FEATURE_GROUPS = ["T", "TSA", "TS", "FB", "SP"]   # กลุ่มโดเมนเวลาที่รวมในชุด ALL (เช่น ["T"] = Statistical functions)
EXCLUDE_STOPS = False    # True = ตัด window ที่มีจุดหยุดเครื่องออกด้วย
STOP_LEVEL = None        # ค่าที่ถือว่าหยุดเครื่อง เช่น 180 (None = STOP_FRACTION x median ของทั้งวัน)
STOP_FRACTION = 0.85     # ใช้เมื่อ STOP_LEVEL = None เช่น median 221 -> ต่ำกว่า 188 = หยุดเครื่อง
REL_EPS = 1e-9           # ค่าคงที่: std <= REL_EPS * |mean| (เกณฑ์เดียวกับ 03.py)


def check_windows(stem: str, F: pd.DataFrame) -> pd.DataFrame:
    """ตรวจความสมบูรณ์ของข้อมูลดิบในแต่ละ window"""
    raw = pd.read_csv(RAW_DIR / f"{stem}.csv")
    x = pd.to_numeric(raw["value"], errors="coerce").to_numpy(dtype=float)
    t = raw["time"].to_numpy(dtype=float)
    dt = pd.to_datetime(raw["datetime"], errors="coerce") if "datetime" in raw else None
    fs = 1 / np.median(np.diff(t))
    W = int(round((F["t_end"] - F["t_start"]).median() * fs)) + 1     # t_end = เวลาของจุดสุดท้ายใน window
    stop = STOP_LEVEL if STOP_LEVEL is not None else STOP_FRACTION * np.nanmedian(x)
    rows = []
    for w, s0 in zip(F["window"], F["start_idx"].astype(int)):
        seg = x[s0:s0 + W]
        n_nan = int(np.isnan(seg).sum())
        n_stop = int((seg < stop).sum())
        reason = []
        if len(seg) < W:
            reason.append(f"short ({len(seg)}/{W})")
        if n_nan:
            reason.append(f"missing {n_nan}")
        if EXCLUDE_STOPS and n_stop:
            reason.append(f"stop {n_stop} pts < {stop:g}")
        rows.append({"window": w,
                     "t_start": dt.iloc[s0].strftime("%Y-%m-%d %H:%M") if dt is not None and pd.notna(dt.iloc[s0]) else "",
                     "n_points": len(seg), "n_missing": n_nan, "n_stop_points": n_stop,
                     "reason": "; ".join(reason)})
    return pd.DataFrame(rows)


def run(stem: str):
    ch = stem.split("_")[-1]
    F = pd.read_csv(FEAT_DIR / f"{stem}_time_features.csv")
    F.columns = [c.removeprefix(f"{ch}_") for c in F.columns]
    sel = pd.read_csv(EVAL_ROOT / stem / "06_selected_features.csv")
    out = OUT_ROOT / stem
    out.mkdir(parents=True, exist_ok=True)

    win = check_windows(stem, F)
    good_win = win["reason"] == ""
    feat_rows = []
    print(f"{stem}: {len(F)} windows, ข้อมูลดิบสมบูรณ์ {int(good_win.sum())} window"
          + (" (ตัด window ที่หยุดเครื่องด้วย)" if EXCLUDE_STOPS else ""))

    groups = "|".join(FEATURE_GROUPS)
    all_feats = [c for c in F.columns if re.match(rf"^({groups})\d+_", c)]
    used = {}
    for s in [s for s in SETS if s in sel.columns or s == "ALL"]:
        names = all_feats if s == "ALL" else list(sel[s].dropna())
        keep = []
        for f in names:
            if f not in F.columns:
                feat_rows.append({"set": s, "feature": f, "used": False, "reason": "not in 02 output"}); continue
            v = F.loc[good_win, f].replace([np.inf, -np.inf], np.nan)
            sd, mu = v.std(ddof=0), v.abs().mean()
            if v.isna().any():
                r = f"NaN/inf in {int(v.isna().sum())} windows"
            elif not (sd > 0 and sd > REL_EPS * mu):
                r = "constant"
            else:
                r = ""
            feat_rows.append({"set": s, "feature": f, "used": r == "", "reason": r})
            if r == "":
                keep.append(f)
        D = F.loc[good_win, ["window"] + keep]
        D.to_csv(out / f"{s}.csv", index=False)
        used[s] = D
        print(f"  {s:12s} {len(D)} windows x {len(keep)} features -> {s}.csv")

    # window ที่ใช้ = ข้อมูลดิบสมบูรณ์ (ทุกชุดใช้ window เดียวกัน เทียบกันได้)
    win["used"] = good_win
    win.to_csv(out / "windows.csv", index=False)
    pd.DataFrame(feat_rows).to_csv(out / "features.csv", index=False)
    dropped = win[~good_win]
    if len(dropped):
        print(f"  ตัด {len(dropped)} window: " + ", ".join(f"{r.window} ({r.reason})" for r in dropped.itertuples()))
    fr = pd.DataFrame(feat_rows)
    if len(fr) and (~fr["used"]).any():
        print("  ตัด feature: " + ", ".join(f"{r.set}:{r.feature} ({r.reason})" for r in fr[~fr["used"]].itertuples()))
    print(f"  บันทึกที่ {out}")


if __name__ == "__main__":
    for st in (sys.argv[1:] or STEMS):
        run(st.removesuffix(".csv"))
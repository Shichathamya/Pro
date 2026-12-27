"""
03.py - Feature selection ขั้นต้น: normalize + กรอง correlation (ตามขั้นตอนของ Sánchez et al., 2024)

Input : output/features/<STEM>_<set>_features.csv (จาก 02.py)  <set> = domain ใน DOMAINS ของ 02.py
        เลือกที่ STEM ด้านล่าง หรือระบุตอนรัน:  python 03.py 20240527_CSPEED
Output: output/selection/<STEM>/   (ทำแยกกันตาม Feature Set)
          <STEM>_selection_summary.csv                สรุปจำนวน feature ของแต่ละชุด
          time/       <STEM>_time_selected_features.csv, <STEM>_time_removed_features.csv,
                      <STEM>_time_scaler.csv, <STEM>_time_corr_before.png, <STEM>_time_corr_after.png
          frequency/  <STEM>_frequency_... (ไฟล์ชุดเดียวกัน)
          time_frequency/  <STEM>_time_frequency_... (ไฟล์ชุดเดียวกัน)
          all/        <STEM>_all_... (ทุก domain รวมกัน)
        ตัวอย่าง STEM = "20240527_CSPEED" -> output/selection/20240527_CSPEED/time/20240527_CSPEED_time_selected_features.csv

ขั้นตอน:
  1) ตัด feature ที่มีค่า NaN/inf หรือแทบคงที่ (variance ≈ 0)
  2) Normalize: z-score โดยคำนวณ mean/std จากช่วง baseline (BASELINE_FRACTION) หรือทุกแถว
  3) กรอง correlation (Spearman): คู่ที่ |r| > CORR_THRESHOLD ตัดออก 1 ตัว  (ทำเมื่อ CORR_FILTER = True, ค่าเริ่มต้นปิด)
     ตัวที่เก็บไว้เลือกด้วยกฎอัตโนมัติ (KEEP_RULE) ไม่ได้ล็อกรายชื่อ feature
     จึงใช้ได้ทันทีเมื่อมี feature ใหม่เพิ่มเข้ามา

ติดตั้งไลบรารี:  pip install numpy pandas matplotlib
"""

import importlib.util
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------- ตั้งค่า ----------------
BASE_DIR = Path(__file__).resolve().parent
STEM = "20240605_RTORQUE"           # ชื่อไฟล์จาก 02.py (ไม่รวม _time_features.csv) เช่น "20240527_RTORQUE"
FEAT_DIR = BASE_DIR / "output" / "features"
SEL_ROOT = BASE_DIR / "output" / "selection"

NORMALIZE = "zscore"       # "zscore" หรือ "minmax"
BASELINE_FRACTION = None  # None = ใช้ทุกแถวคำนวณ mean/std
                           # 0.2  = ใช้ 20% แรกของข้อมูล (ช่วงที่ถือว่าเครื่องปกติ) เป็น baseline
CORR_FILTER = False        # False = ไม่ตัด feature ที่ซ้ำซ้อน (ส่งทุกตัวไป 04.py), True = กรอง correlation ตามขั้นที่ 3
CORR_METHOD = "spearman"   # "spearman" (จับความสัมพันธ์ไม่เชิงเส้น ทนต่อค่าสุดขั้ว) หรือ "pearson"
CORR_THRESHOLD = 0.90      # |r| มากกว่าค่านี้ถือว่าซ้ำซ้อน
KEEP_RULE = "id"           # วิธีเลือกตัวที่เก็บไว้เมื่อ 2 feature ซ้ำซ้อนกัน
                           #   "id"        = เก็บตัวที่เลข ID น้อยกว่า (เช่น T4 ชนะ T57)
                           #                 feature เลข ID ต่ำเป็นกลุ่มพื้นฐานที่งานวิจัยใช้ร่วมกันมากที่สุด
                           #                 (Sánchez et al., 2024, Table 4) ผลคงที่ และเลือกตัวเดียวกันทุกช่อง
                           #   "mean_corr" = เก็บตัวที่ค่าเฉลี่ย |r| กับ feature อื่นต่ำกว่า (ขึ้นกับข้อมูล)
REL_EPS = 1e-9             # STD / |mean| ต่ำกว่านี้ถือว่าคงที่ (ใช้ค่าสัมพัทธ์ เพราะบาง feature มีค่าเล็กมาก)

META_COLS = ["window", "start_idx", "t_start", "t_end", "label"]


def normalize(df: pd.DataFrame, method: str):
    ref = df                                            # ข้อมูลที่ใช้คำนวณค่า normalize
    if BASELINE_FRACTION is not None:
        ref = df.iloc[: max(2, int(len(df) * BASELINE_FRACTION))]
    if method == "zscore":
        center, scale = ref.mean(), ref.std(ddof=0)
    elif method == "minmax":
        center, scale = ref.min(), ref.max() - ref.min()
    else:
        raise ValueError("NORMALIZE ต้องเป็น 'zscore' หรือ 'minmax'")
    scaler = pd.DataFrame({"feature": df.columns, "method": method,
                           "center": center.values, "scale": scale.values})
    scale = scale.replace(0, np.nan)                    # กันหารด้วยศูนย์เมื่อ baseline มีค่าคงที่
    return (df - center) / scale, scaler


PREFIX_ORDER = {"T": 0, "F": 0, "TF": 0, "TSA": 1, "TS": 1, "FB": 1, "SP": 1, "EN": 1, "CF": 2}   # Statistical, F (Sánchez), TF มาก่อน


def id_key(col: str):
    """ลำดับความสำคัญจากชื่อคอลัมน์ เช่น CSPEED_T4_peak_to_peak -> (0, 0, 4); feature ที่ไม่มี ID ไว้ท้ายสุด"""
    m = re.match(r"^[A-Z]+_([A-Z]+)(\d+)", col)
    if not m or m.group(1) not in PREFIX_ORDER:
        return (1, 0, 0, col)
    return (0, PREFIX_ORDER[m.group(1)], int(m.group(2)), col)


def correlation_filter(df: pd.DataFrame, threshold: float, method: str):
    """ตัด feature ที่ซ้ำซ้อน: วนหาคู่ที่ |r| สูงสุด แล้วตัด 1 ตัวตาม KEEP_RULE จนไม่มีคู่ที่เกินเกณฑ์"""
    corr = df.corr(method=method).abs().fillna(0)
    keep = list(df.columns)
    removed = []
    while len(keep) > 1:
        m = corr.loc[keep, keep].to_numpy(copy=True)
        np.fill_diagonal(m, 0)
        r_max = m.max()
        if r_max <= threshold:
            break
        i, j = np.unravel_index(m.argmax(), m.shape)
        a, b = keep[i], keep[j]
        if KEEP_RULE == "id":
            drop, other = (a, b) if id_key(a) > id_key(b) else (b, a)
        elif KEEP_RULE == "mean_corr":
            drop, other = (a, b) if m[i].mean() >= m[j].mean() else (b, a)
        else:
            raise ValueError("KEEP_RULE ต้องเป็น 'id' หรือ 'mean_corr'")
        removed.append({"feature": drop, "reason": f"|r| = {r_max:.3f} กับ {other}"})
        keep.remove(drop)
    return keep, removed, corr


def plot_corr(corr: pd.DataFrame, title: str, path: Path):
    n = len(corr)
    fig, ax = plt.subplots(figsize=(0.35 * n + 3, 0.35 * n + 2))
    im = ax.imshow(corr.values, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(n), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(n), corr.index, fontsize=7)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, label="|r|")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def load_02():
    """โหลด 02.py เป็น module (ชื่อไฟล์ขึ้นต้นด้วยตัวเลข จึง import ตรง ๆ ไม่ได้)"""
    spec = importlib.util.spec_from_file_location("fe02", BASE_DIR / "02.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_fe02 = load_02()
FEATURE_SETS = {k: v for k, v in _fe02.DOMAIN_PATTERNS.items() if k in _fe02.DOMAINS}   # ชุดเดียวกับที่ 02.py บันทึก


def select_set(stem: str, name: str, ch: str, X: pd.DataFrame, meta: pd.DataFrame,
               multi_ch: bool) -> dict:
    """normalize + กรอง correlation สำหรับ feature 1 ชุด แล้วบันทึกผลลงโฟลเดอร์ของชุดนั้น
    (ถ้าไฟล์มีหลายช่อง จะแยกโฟลเดอร์ย่อยตามช่องด้วย)"""
    out = SEL_ROOT / stem / name / (ch if multi_ch else "")
    out.mkdir(parents=True, exist_ok=True)
    n_start = X.shape[1]
    removed = []

    # 1) ตัด feature ที่มีค่าเสีย หรือคงที่
    bad = X.columns[~np.isfinite(X).all()]
    removed += [{"feature": c, "reason": "มีค่า NaN/inf"} for c in bad]
    X = X.drop(columns=bad)
    sd = X.std(ddof=0)
    const = X.columns[(sd == 0) | (sd <= REL_EPS * X.abs().mean())]
    removed += [{"feature": c, "reason": "ค่าคงที่ (variance ≈ 0)"} for c in const]
    X = X.drop(columns=const)

    # 2) Normalize
    Xn, scaler = normalize(X, NORMALIZE)

    # 3) กรอง correlation (ทำเมื่อ CORR_FILTER = True)
    if CORR_FILTER:
        keep, corr_removed, corr = correlation_filter(Xn, CORR_THRESHOLD, CORR_METHOD)
        removed += corr_removed
    else:
        keep, corr = list(Xn.columns), Xn.corr(method=CORR_METHOD).abs().fillna(0)

    # ---------- บันทึกผล ----------
    tag = f"{stem}_{name}" + (f"_{ch}" if multi_ch else "")
    pd.concat([meta, Xn[keep]], axis=1).to_csv(out / f"{tag}_selected_features.csv", index=False)
    scaler[scaler["feature"].isin(keep)].to_csv(out / f"{tag}_scaler.csv", index=False)
    pd.DataFrame(removed, columns=["feature", "reason"]).to_csv(
        out / f"{tag}_removed_features.csv", index=False)
    plot_corr(corr, f"{name} {ch}: |{CORR_METHOD} r| before ({len(corr)} features)",
              out / f"{tag}_corr_before.png")
    if CORR_FILTER:
        plot_corr(corr.loc[keep, keep], f"{name} {ch}: |{CORR_METHOD} r| after ({len(keep)} features)",
                  out / f"{tag}_corr_after.png")

    title = f"{name.upper()} FEATURE SET - {stem}" + (f" ({ch})" if multi_ch else "")
    print(f"\n{'=' * 60}\n{title}: เริ่มต้น {n_start} -> ตัดออก {len(removed)} -> คงเหลือ {len(keep)}\n{'=' * 60}")
    print("ตัดออก:")
    for r in removed:
        print(f"  - {r['feature']:<30} {r['reason']}")
    print("คงเหลือ:")
    for k in keep:
        print(f"  + {k}")
    print(f"บันทึกผลที่ {out}")
    return {"feature_set": name, "channel": ch, "n_start": n_start,
            "n_removed": len(removed), "n_kept": len(keep)}


def main():
    stem = sys.argv[1] if len(sys.argv) > 1 else STEM
    stem = stem.removesuffix(".csv")
    for suf in ("_time_frequency_features", "_time_features", "_frequency_features", "_all_features"):
        stem = stem.removesuffix(suf)
    print(f"STEM = {stem}")
    print(f"Normalize: {NORMALIZE} (baseline = {BASELINE_FRACTION or 'ทุกแถว'}) | "
          + (f"Correlation filter: |r| > {CORR_THRESHOLD} ({CORR_METHOD}), KEEP_RULE = {KEEP_RULE}"
             if CORR_FILTER else "Correlation filter: ปิด (ไม่ตัด feature ที่ซ้ำซ้อน)"))
    summary = []
    for name, pattern in FEATURE_SETS.items():
        in_csv = FEAT_DIR / f"{stem}_{name}_features.csv"
        if not in_csv.exists():
            have = sorted({p.name.rsplit(f"_{name}_features", 1)[0]
                           for p in FEAT_DIR.glob(f"*_{name}_features.csv")})
            raise FileNotFoundError(f"ไม่พบ {in_csv}\nSTEM ที่มี: {', '.join(have) or '-'} (ให้รัน 02.py ก่อน)")
        df = pd.read_csv(in_csv)
        meta = df[[c for c in META_COLS if c in df.columns]]
        cols = [c for c in df.columns if re.match(pattern, c)]
        if len(df) < 3:
            raise ValueError(f"{in_csv.name} มีข้อมูลแค่ {len(df)} แถว ต้องมีอย่างน้อย 3 แถว")
        channels = sorted({c.split("_")[0] for c in cols})        # เช่น ["CSPEED"] หาอัตโนมัติจากชื่อคอลัมน์
        for ch in channels:                                        # กรองแยกทีละช่อง
            ch_cols = [c for c in cols if c.startswith(f"{ch}_")]
            summary.append(select_set(stem, name, ch, df[ch_cols], meta, len(channels) > 1))

    summary = pd.DataFrame(summary)
    summary.to_csv(SEL_ROOT / stem / f"{stem}_selection_summary.csv", index=False)
    print(f"\nสรุป:\n{summary.to_string(index=False)}")
    print(f"บันทึกผลที่ {SEL_ROOT / stem}")

if __name__ == "__main__":
    main()
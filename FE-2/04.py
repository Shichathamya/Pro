"""
04.py - จัดอันดับ feature ของข้อมูล 1 ชุด (ไม่ใช้ label)

Input : output/selection/<STEM>/<set>/<STEM>_<set>_selected_features.csv  (feature ที่ผ่าน 03.py)
        output/features/<STEM>_<set>_features.csv                         (ค่า feature ก่อน normalize จาก 02.py)
        <set> = domain ใน DOMAINS ของ 02.py
        เลือกที่ STEM ด้านล่าง หรือระบุตอนรัน:  python 04.py 20240527_CSPEED
Output: output/ranking/<STEM>/
          <STEM>_ranking_summary.csv
          <set>/  <STEM>_<set>_scores.csv            คะแนนและอันดับของทุกเกณฑ์ในไฟล์เดียว
                  แยก 5 ส่วน (อันดับของทุก feature, 1 = เหมาะที่สุด) แต่ละส่วนมี .csv และ .png
                  <STEM>_<set>_1_LS.csv / .png       ส่วนที่ 1 จัดอันดับด้วย Laplacian Score อย่างเดียว
                  <STEM>_<set>_2_Mon.csv / .png      ส่วนที่ 2 จัดอันดับด้วย Monotonicity อย่างเดียว
                  <STEM>_<set>_3_Corr.csv / .png     ส่วนที่ 3 จัดอันดับด้วย Correlation อย่างเดียว
                  <STEM>_<set>_4_Rob.csv / .png      ส่วนที่ 4 จัดอันดับด้วย Robustness อย่างเดียว
                  <STEM>_<set>_5_overall.csv / .png  ส่วนที่ 5 อันดับรวม (ค่าเฉลี่ยอันดับของ 4 เกณฑ์)
        ตัวอย่าง STEM = "20240527_CSPEED" -> output/ranking/20240527_CSPEED/time/20240527_CSPEED_time_5_overall.csv

เกณฑ์จัดอันดับ (ไม่ต้องมี label):
  LS  Laplacian Score (He et al., 2005)  feature ที่รักษาโครงสร้างของข้อมูล  (ค่าน้อย = ดี)
  Mon, Corr, Rob ตาม Zhang, Zhang & Xu (2016) Qual. Reliab. Eng. Int. 32(2):547–554, doi:10.1002/qre.1771
  แยก feature เป็น X = X_T + X_R   (X_T = แนวโน้มจาก moving average SMOOTH window, X_R = ส่วนที่เหลือ)
  Mon  Monotonicity  = |No.(ΔX_T > 0) − No.(ΔX_T < 0)| / (K − 1)                     (0–1, ค่ามาก = ดี)
  Corr Correlation   = |KΣX_T·t − ΣX_T·Σt| / √{[KΣX_T² − (ΣX_T)²][KΣt² − (Σt)²]}    (0–1, ค่ามาก = ดี)
  Rob  Robustness    = (1/K) Σ exp(−|X_R / X|)                                       (0–1, ค่ามาก = ดี)
  อันดับรวม = ค่าเฉลี่ยอันดับของทุกเกณฑ์ (ถ่วงน้ำหนักด้วย WEIGHTS)

ติดตั้งไลบรารี:  pip install numpy pandas matplotlib
"""

import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------- ตั้งค่า ----------------
BASE_DIR = Path(__file__).resolve().parent
STEM = "20240605_RTORQUE"           # ชื่อไฟล์เดียวกับที่ใช้ใน 02.py / 03.py เช่น "20240527_RTORQUE"
SEL_ROOT = BASE_DIR / "output" / "selection"
FEAT_DIR = BASE_DIR / "output" / "features"
RANK_ROOT = BASE_DIR / "output" / "ranking"

_spec = importlib.util.spec_from_file_location("fe02", BASE_DIR / "02.py")
_fe02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fe02)
FEATURE_SETS = [d for d in _fe02.DOMAIN_PATTERNS if d in _fe02.DOMAINS]   # ชุดเดียวกับที่ 02.py บันทึก
WEIGHTS = {"LS": 1, "Mon": 1, "Corr": 1, "Rob": 1}
                        # น้ำหนักของแต่ละเกณฑ์ในอันดับรวม (ตั้ง 0 เพื่อไม่ใช้เกณฑ์นั้น)
                        # ข้อมูลที่ไม่มีแนวโน้มตามเวลา (เช่น สภาพปกติช่วงสั้น) ควรตั้ง Mon, Corr = 0
LS_K = 5                # จำนวนเพื่อนบ้านของ Laplacian Score
SMOOTH = 3              # ขนาด moving average ที่ใช้แยกแนวโน้ม X_T (จำนวน window)

META_COLS = ["window", "start_idx", "t_start", "t_end", "label"]
CRITERIA = {"LS": False, "Mon": True, "Corr": True, "Rob": True}   # True = ค่ามากดี
CRITERIA_NAME = {"LS": "Laplacian Score", "Mon": "Monotonicity", "Corr": "Correlation", "Rob": "Robustness"}


# ---------------- เกณฑ์จัดอันดับ ----------------
def laplacian_score(X: np.ndarray, k: int) -> np.ndarray:
    """Laplacian Score: L = D - S จากกราฟ k เพื่อนบ้าน (heat kernel), LS = f'Lf / f'Df  (ยิ่งน้อยยิ่งดี)"""
    n = len(X)
    k = min(k, n - 1)
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
    t = d2[d2 > 0].mean() if (d2 > 0).any() else 1.0
    S = np.zeros((n, n))
    for i in range(n):
        nb = np.argsort(d2[i])[1:k + 1]
        S[i, nb] = np.exp(-d2[i, nb] / t)
    S = np.maximum(S, S.T)
    D = np.diag(S.sum(axis=1))
    L = D - S
    one = np.ones(n)
    ls = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        f = X[:, j]
        f = f - (f @ D @ one) / (one @ D @ one)
        den = f @ D @ f
        ls[j] = (f @ L @ f) / den if den > 0 else np.inf
    return ls


def smooth(x: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(x).rolling(w, center=True, min_periods=1).mean().to_numpy()


def monotonicity(x: np.ndarray) -> float:
    """Mon = |No.(ΔX_T > 0) − No.(ΔX_T < 0)| / (K − 1)  บนแนวโน้ม X_T  (Zhang et al., 2016)"""
    d = np.diff(smooth(x, SMOOTH))
    return abs(int((d > 0).sum()) - int((d < 0).sum())) / max(len(d), 1)


def correlation(x: np.ndarray, t: np.ndarray) -> float:
    """Corr = |Pearson correlation| ระหว่างแนวโน้ม X_T กับเวลา t  (Zhang et al., 2016)"""
    xt = smooth(x, SMOOTH)
    k = len(xt)
    num = abs(k * (xt * t).sum() - xt.sum() * t.sum())
    den = np.sqrt((k * (xt ** 2).sum() - xt.sum() ** 2) * (k * (t ** 2).sum() - t.sum() ** 2))
    return float(num / den) if den > 0 else 0.0


def robustness(x: np.ndarray) -> float:
    """Rob = (1/K) Σ exp(−|X_R / X|), X_R = X − X_T  (Zhang et al., 2016)
    จุดที่ X = 0 ให้ exp(−∞) = 0"""
    xr = x - smooth(x, SMOOTH)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(x != 0, np.abs(xr / x), np.inf)
    return float(np.exp(-ratio).mean())


def plot_rank(values: pd.Series, title: str, xlabel: str, path: Path):
    """กราฟแท่งแนวนอน เรียงจากอันดับ 1 (บนสุด) ถึงอันดับสุดท้าย"""
    fig, ax = plt.subplots(figsize=(8, 0.25 * len(values) + 1.5))
    labels = [f"{i}. {f}" for i, f in enumerate(values.index, 1)]
    ax.barh(labels[::-1], values.values[::-1])
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.tick_params(axis="y", labelsize=8)
    ax.margins(y=0.005)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    stem = sys.argv[1] if len(sys.argv) > 1 else STEM
    stem = stem.removesuffix(".csv")
    sel_dir = SEL_ROOT / stem
    if not sel_dir.exists():
        have = sorted(p.name for p in SEL_ROOT.glob("*") if (p / f"{p.name}_selection_summary.csv").exists())
        raise FileNotFoundError(f"ไม่พบ {sel_dir}\nSTEM ที่มี: {', '.join(have) or '-'} (ให้รัน 03.py ก่อน)")
    print(f"STEM = {stem}")

    used = {k: w for k, w in WEIGHTS.items() if w > 0}
    if not used:
        raise ValueError("WEIGHTS ต้องมีอย่างน้อย 1 เกณฑ์ที่น้ำหนักมากกว่า 0")
    print(f"น้ำหนักในอันดับรวม: {used}")

    summary = []
    for name in FEATURE_SETS:
        raw_csv = FEAT_DIR / f"{stem}_{name}_features.csv"
        if not raw_csv.exists():
            raise FileNotFoundError(f"ไม่พบ {raw_csv} ให้รัน 02.py ก่อน")
        raw = pd.read_csv(raw_csv).sort_values("t_start").reset_index(drop=True)
        t = raw["t_start"].to_numpy()

        # ปกติมีไฟล์เดียว: <stem>_<set>_selected_features.csv
        # ถ้า 03.py แยกหลายช่อง จะเป็น <set>/<CH>/<stem>_<set>_<CH>_selected_features.csv
        for sel_csv in sorted((sel_dir / name).rglob(f"{stem}_{name}*_selected_features.csv")):
            tag = sel_csv.name.removesuffix("_selected_features.csv")
            ch = tag.removeprefix(f"{stem}_{name}").lstrip("_")       # "" เมื่อมีช่องเดียว
            sel = pd.read_csv(sel_csv).sort_values("t_start").reset_index(drop=True)
            feats = [c for c in sel.columns if c not in META_COLS]
            if len(sel) < 3:
                raise ValueError(f"{sel_csv.name} มีแค่ {len(sel)} windows ต้องมีอย่างน้อย 3")

            Xn = sel[feats].to_numpy(dtype=float)          # ค่า normalize แล้ว (ใช้กับ LS)
            Xr = raw[feats].to_numpy(dtype=float)          # ค่าจริง (ใช้กับ Mon, Corr, Rob)
            scores = pd.DataFrame({
                "LS": laplacian_score(Xn, LS_K),
                "Mon": [monotonicity(Xr[:, j]) for j in range(len(feats))],
                "Corr": [correlation(Xr[:, j], t) for j in range(len(feats))],
                "Rob": [robustness(Xr[:, j]) for j in range(len(feats))],
            }, index=feats)

            ranks = pd.DataFrame({c: scores[c].rank(ascending=not CRITERIA[c], method="min")
                                  for c in scores.columns}).astype(int)
            mean_rank = sum(ranks[c] * w for c, w in used.items()) / sum(used.values())

            out = RANK_ROOT / stem / name / ch
            out.mkdir(parents=True, exist_ok=True)
            all_tbl = pd.concat([scores.add_suffix("_score"), ranks.add_suffix("_rank")], axis=1)
            all_tbl["mean_rank"] = mean_rank
            all_tbl.sort_values("mean_rank").to_csv(out / f"{tag}_scores.csv", index_label="feature")

            print(f"\n{'#' * 70}\n{name.upper()} FEATURE SET - {tag}: {len(feats)} features, "
                  f"{len(sel)} windows\n{'#' * 70}")
            row = {"feature_set": name, "channel": ch or stem.split("_")[-1], "n_features": len(feats)}

            # ---------- ส่วนที่ 1–4: จัดอันดับแยกตามเกณฑ์ ----------
            for i, c in enumerate(CRITERIA, 1):
                part = pd.DataFrame({"rank": ranks[c], "score": scores[c]}).sort_values(["rank", "score"],
                                                                                    ascending=[True, not CRITERIA[c]])
                part.to_csv(out / f"{tag}_{i}_{c}.csv", index_label="feature")
                better = "ค่ามาก = ดี" if CRITERIA[c] else "ค่าน้อย = ดี"
                plot_rank(part["score"], f"{tag}\nPart {i} - {CRITERIA_NAME[c]} ({c})",
                          f"{c} score ({'higher' if CRITERIA[c] else 'lower'} = better)", out / f"{tag}_{i}_{c}.png")
                print(f"\n[ส่วนที่ {i}] {CRITERIA_NAME[c]} ({c}, {better})")
                print(part.round(4).to_string())
                row[f"top1_{c}"] = part.index[0]

            # ---------- ส่วนที่ 5: อันดับรวม ----------
            part = ranks.copy()
            part["mean_rank"] = mean_rank
            part = part.sort_values("mean_rank")
            part.insert(0, "rank", np.arange(1, len(part) + 1))
            part.to_csv(out / f"{tag}_5_overall.csv", index_label="feature")
            plot_rank(part["mean_rank"], f"{tag}\nPart 5 - Overall (mean rank)",
                      "Mean rank (lower = better)", out / f"{tag}_5_overall.png")
            print(f"\n[ส่วนที่ 5] อันดับรวม (ค่าเฉลี่ยอันดับ, น้ำหนัก {used}, ค่าน้อย = ดี)")
            print(part.round(2).to_string())
            row["top1_overall"] = part.index[0]
            summary.append(row)

    if not summary:
        raise FileNotFoundError(f"ไม่พบไฟล์ *_selected_features.csv ใน {sel_dir} ให้รัน 03.py ก่อน")
    summary = pd.DataFrame(summary)
    summary.to_csv(RANK_ROOT / stem / f"{stem}_ranking_summary.csv", index=False)
    print(f"บันทึกผลที่ {RANK_ROOT / stem}")
    print(f"\nสรุปอันดับ 1 ของแต่ละส่วน:\n{summary.to_string(index=False)}")


if __name__ == "__main__":
    main()
"""
05.py - กราฟเปรียบเทียบ feature อันดับดีที่สุดกับแย่ที่สุดตามเวลา (ต่อจาก 04.py)

ใช้ดูว่าคะแนน Mon / Corr / Rob สูงหรือต่ำหมายถึงอะไร เมื่อมองเป็นกราฟ feature ตามเวลา
  Mon  สูง = แนวโน้ม X_T ขึ้นอย่างเดียวหรือลงอย่างเดียว      ต่ำ = ขึ้นลงสลับกัน
  Corr สูง = แนวโน้ม X_T เปลี่ยนเป็นเส้นตรงตามเวลา             ต่ำ = ไม่สัมพันธ์กับเวลา
  Rob  สูง = X แกว่งรอบแนวโน้มน้อย (X_R เล็กเทียบกับ X)        ต่ำ = มีสัญญาณรบกวนมาก
  LS   ต่ำ = feature แยกกลุ่ม window ได้ชัด (เทียบกับ feature ที่ LS สูง)

Input : output/features/<STEM>_<set>_features.csv                 (ค่าจริงจาก 02.py)
        output/ranking/<STEM>/<set>/<STEM>_<set>_scores.csv         (คะแนนจาก 04.py)
Output: output/ranking/<STEM>/<set>/<STEM>_<set>_6_best_vs_worst.png   รวมทุกเกณฑ์ในรูปเดียว
        output/ranking/<STEM>/<set>/<STEM>_<set>_6_<เกณฑ์>.png          แยกรูปละเกณฑ์

รัน:  python 05.py                      ใช้ STEM ด้านล่าง
      python 05.py 20240527_CSPEED      ระบุ STEM ตอนรัน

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
STEM = "20240605_RTORQUE"
FEAT_DIR = BASE_DIR / "output" / "features"
RANK_ROOT = BASE_DIR / "output" / "ranking"
CRITERIA = ["Mon", "Corr", "Rob", "LS"]     # เกณฑ์ที่จะวาด (ลบออกได้)


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, BASE_DIR / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ค่าเหล่านี้อ่านจาก 04.py เพื่อให้ตรงกับการจัดอันดับ (แก้ที่ 04.py ที่เดียว)
_fe04 = _load("fe04", "04.py")
FEATURE_SETS = _fe04.FEATURE_SETS             # มาจาก DOMAINS ของ 02.py
SMOOTH = _fe04.SMOOTH
HIGHER_BETTER = _fe04.CRITERIA
NAME = _fe04.CRITERIA_NAME
smooth = _fe04.smooth


def pick(scores: pd.DataFrame, c: str):
    """feature อันดับ 1 และอันดับสุดท้ายของเกณฑ์ c (ข้าม feature ที่คะแนนเป็น NaN/inf)"""
    s = scores[f"{c}_score"].replace([np.inf, -np.inf], np.nan).dropna()
    s = s.sort_values(ascending=not HIGHER_BETTER[c])
    return (s.index[0], s.iloc[0]), (s.index[-1], s.iloc[-1])


def draw(ax, t, x, feat, c, score, tag):
    xt = smooth(x, SMOOTH)
    ax.plot(t, x, color="0.6", lw=0.8, marker="o", ms=3, label="X (feature value)")
    ax.plot(t, xt, color="tab:orange", lw=2, label=f"X_T (moving average {SMOOTH})")
    if c == "Corr":
        a, b = np.polyfit(t, xt, 1)
        ax.plot(t, a * t + b, "k--", lw=1, label="linear fit of X_T")
    if c == "Mon":
        d = np.diff(xt)
        ax.text(0.01, 0.97, f"X_T up {int((d > 0).sum())} / down {int((d < 0).sum())} steps",
                transform=ax.transAxes, va="top", fontsize=8,
                bbox=dict(boxstyle="round", fc="white", ec="0.8"))
    if c == "Rob":
        ax.fill_between(t, xt, x, color="tab:red", alpha=0.2, label="X_R = X − X_T")
    ax.set_title(f"{tag}: {feat}\n{c} = {score:.3f}", fontsize=9)
    ax.set_xlabel("Time (s)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")


def main():
    stem = (sys.argv[1] if len(sys.argv) > 1 else STEM).removesuffix(".csv")
    done = 0
    for name in FEATURE_SETS:
        raw_csv = FEAT_DIR / f"{stem}_{name}_features.csv"
        for sc_csv in sorted((RANK_ROOT / stem / name).rglob(f"{stem}_{name}*_scores.csv")):
            tag = sc_csv.name.removesuffix("_scores.csv")
            if not raw_csv.exists():
                raise FileNotFoundError(f"ไม่พบ {raw_csv} ให้รัน 02.py ก่อน")
            raw = pd.read_csv(raw_csv).sort_values("t_start").reset_index(drop=True)
            scores = pd.read_csv(sc_csv, index_col="feature")
            t = raw["t_start"].to_numpy(dtype=float)
            crit = [c for c in CRITERIA if f"{c}_score" in scores.columns]

            big, axes = plt.subplots(len(crit), 2, figsize=(13, 3.2 * len(crit)), squeeze=False)
            for r, c in enumerate(crit):
                (bf, bs), (wf, ws) = pick(scores, c)
                better = "higher" if HIGHER_BETTER[c] else "lower"
                one, ax2 = plt.subplots(1, 2, figsize=(13, 3.6))
                for col, (f, s, lab) in enumerate([(bf, bs, "BEST"), (wf, ws, "WORST")]):
                    x = raw[f].to_numpy(dtype=float)
                    draw(axes[r, col], t, x, f, c, s, lab)
                    draw(ax2[col], t, x, f, c, s, lab)
                axes[r, 0].set_ylabel(f"{NAME[c]}\n({better} = better)")
                ax2[0].set_ylabel("Feature value")
                one.suptitle(f"{tag} - {NAME[c]} ({c}): best vs worst feature", fontsize=11)
                one.tight_layout()
                one.savefig(sc_csv.parent / f"{tag}_6_{c}.png", dpi=130)
                plt.close(one)
                print(f"{tag} {c:4s}  best = {bf} ({bs:.3f})   worst = {wf} ({ws:.3f})")
            big.suptitle(f"{tag} - best vs worst feature for each criterion", fontsize=12)
            big.tight_layout()
            big.savefig(sc_csv.parent / f"{tag}_6_best_vs_worst.png", dpi=130)
            plt.close(big)
            done += 1
    if not done:
        raise FileNotFoundError(f"ไม่พบ *_scores.csv ใน {RANK_ROOT / stem} ให้รัน 04.py ก่อน")
    print(f"บันทึกรูปที่ {RANK_ROOT / stem}")


if __name__ == "__main__":
    main()
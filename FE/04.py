"""
04.py - จัดอันดับ feature ของข้อมูล 1 ชุด (ไม่ใช้ label)

Input : FE/output/selection/<STEM>/<set>/<STEM>_<set>_selected_features.csv  (feature ที่ผ่าน 03.py)
        FE/output/features/<STEM>_<set>_features.csv                         (ค่า feature ก่อน normalize จาก 02.py)
        เลือกที่ STEM ด้านล่าง หรือระบุตอนรัน:  python 04.py 97_DE
Output: FE/output/ranking/<STEM>/
          <STEM>_ranking_summary.csv
          <set>/  <STEM>_<set>_scores.csv    คะแนนของแต่ละเกณฑ์
                  <STEM>_<set>_ranks.csv     อันดับของแต่ละเกณฑ์ + อันดับรวม (1 = เหมาะที่สุด)
                  <STEM>_<set>_top10.csv     Top N feature ของข้อมูลชุดนี้
                  <STEM>_<set>_ranking.png   กราฟอันดับรวม
        ตัวอย่าง STEM = "97_DE" -> FE/output/ranking/97_DE/time/97_DE_time_top10.csv

เกณฑ์จัดอันดับ (ไม่ต้องมี label):
  LS  Laplacian Score (He et al., 2005)  feature ที่รักษาโครงสร้างของข้อมูล  (ค่าน้อย = ดี)
  MON Monotonicity                       feature ขึ้นหรือลงทางเดียวตามเวลา     (ค่ามาก = ดี)
  TRD Trendability                       |Spearman| ระหว่าง feature กับเวลา    (ค่ามาก = ดี)
  ROB Robustness                         feature เรียบ ไม่แกว่งรอบแนวโน้ม       (ค่ามาก = ดี)
  อันดับรวม = ค่าเฉลี่ยอันดับของทุกเกณฑ์ (ถ่วงน้ำหนักด้วย WEIGHTS)

ติดตั้งไลบรารี:  pip install numpy pandas matplotlib
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------- ตั้งค่า ----------------
BASE_DIR = Path(__file__).resolve().parent
STEM = "294_BA"           # ชื่อไฟล์เดียวกับที่ใช้ใน 02.py / 03.py เช่น "97_DE", "294_BA"
SEL_ROOT = BASE_DIR / "output" / "selection"
FEAT_DIR = BASE_DIR / "output" / "features"
RANK_ROOT = BASE_DIR / "output" / "ranking"

FEATURE_SETS = ["time", "frequency", "time_frequency", "all"]   # "all" = ทุก domain รวมกัน
TOP_N = 10              # จำนวน feature ที่เลือก (บทความใช้ 10)
WEIGHTS = {"LS": 1, "MON": 1, "TRD": 1, "ROB": 1}
                        # น้ำหนักของแต่ละเกณฑ์ในอันดับรวม (ตั้ง 0 เพื่อไม่ใช้เกณฑ์นั้น)
                        # ข้อมูลที่ไม่มีแนวโน้มตามเวลา (เช่น สภาพปกติช่วงสั้น) ควรตั้ง MON, TRD = 0
LS_K = 5                # จำนวนเพื่อนบ้านของ Laplacian Score
SMOOTH = 3              # ขนาด moving average สำหรับ MON และ ROB (จำนวน window)

META_COLS = ["window", "start_idx", "t_start", "t_end", "label"]
CRITERIA = {"LS": False, "MON": True, "TRD": True, "ROB": True}   # True = ค่ามากดี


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
    """|#(Δ>0) - #(Δ<0)| / (n-1)  บน feature ที่ทำให้เรียบแล้ว  (0 ถึง 1)"""
    d = np.diff(smooth(x, SMOOTH))
    return abs(int((d > 0).sum()) - int((d < 0).sum())) / max(len(d), 1)


def trendability(x: np.ndarray, t: np.ndarray) -> float:
    """|Spearman correlation| ระหว่าง feature กับเวลา  (0 ถึง 1)"""
    r = pd.Series(x).corr(pd.Series(t), method="spearman")
    return 0.0 if np.isnan(r) else abs(r)


def robustness(x: np.ndarray) -> float:
    """1 - STD(ส่วนที่แกว่งรอบแนวโน้ม) / STD(feature)  (0 ถึง 1, ยิ่งมากยิ่งเรียบ)"""
    sd = x.std()
    if sd == 0:
        return 0.0
    return float(np.clip(1 - (x - smooth(x, SMOOTH)).std() / sd, 0, 1))


def plot_overall(overall: pd.Series, title: str, path: Path):
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(overall) + 1.5))
    ax.barh(overall.index[::-1], overall.values[::-1])
    ax.set_xlabel("Mean rank (lower = better)")
    ax.set_title(title)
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
    print(f"เกณฑ์ที่ใช้: {used} | TOP_N = {TOP_N}")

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
            Xr = raw[feats].to_numpy(dtype=float)          # ค่าจริง (ใช้กับ MON, TRD, ROB)
            scores = pd.DataFrame({
                "LS": laplacian_score(Xn, LS_K),
                "MON": [monotonicity(Xr[:, j]) for j in range(len(feats))],
                "TRD": [trendability(Xr[:, j], t) for j in range(len(feats))],
                "ROB": [robustness(Xr[:, j]) for j in range(len(feats))],
            }, index=feats)

            ranks = pd.DataFrame({c: scores[c].rank(ascending=not CRITERIA[c], method="min")
                                  for c in scores.columns}).astype(int)
            ranks["overall"] = sum(ranks[c] * w for c, w in used.items()) / sum(used.values())
            ranks = ranks.sort_values("overall")
            ranks["overall_rank"] = np.arange(1, len(ranks) + 1)
            top = ranks.head(TOP_N)

            out = RANK_ROOT / stem / name / ch
            out.mkdir(parents=True, exist_ok=True)
            scores.loc[ranks.index].to_csv(out / f"{tag}_scores.csv", index_label="feature")
            ranks.to_csv(out / f"{tag}_ranks.csv", index_label="feature")
            top.to_csv(out / f"{tag}_top{TOP_N}.csv", index_label="feature")
            plot_overall(ranks["overall"], f"{tag}: feature ranking (no label)",
                         out / f"{tag}_ranking.png")

            print(f"\n{'=' * 60}\n{name.upper()} FEATURE SET - {tag}: {len(feats)} features, "
                  f"{len(sel)} windows\n{'=' * 60}")
            print(f"Top {TOP_N}:")
            print(pd.concat([scores.loc[top.index].round(4), top[["overall", "overall_rank"]]],
                            axis=1).to_string())
            summary.append({"feature_set": name, "channel": ch or stem.split("_")[-1], "n_features": len(feats),
                            "top1": top.index[0], f"top{TOP_N}": ", ".join(top.index)})

    if not summary:
        raise FileNotFoundError(f"ไม่พบไฟล์ *_selected_features.csv ใน {sel_dir} ให้รัน 03.py ก่อน")
    summary = pd.DataFrame(summary)
    summary.to_csv(RANK_ROOT / stem / f"{stem}_ranking_summary.csv", index=False)
    print(f"บันทึกผลที่ {RANK_ROOT / stem}")
    print(f"\nสรุป:\n{summary[['feature_set', 'channel', 'n_features', 'top1']].to_string(index=False)}")


if __name__ == "__main__":
    main()
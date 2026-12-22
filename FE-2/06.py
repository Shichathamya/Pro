"""
06.py - เปรียบเทียบการตรวจจับความผิดปกติ ระหว่าง "ไม่ทำ feature" (ข้อมูลดิบ) กับ "ทำ feature" (FE-2)

ใช้ข้อมูลจริงตามที่เป็น ไม่ฉีดความผิดปกติเพิ่ม
  1. อ่าน output/raw/<STEM>.csv (จาก 01.py) แบ่งเป็น window ละ WINDOW_SEC วินาที
  2. สร้างข้อมูล 2 แบบของทุก window
       RAW      ไม่ทำ feature: ค่าเฉลี่ยทุก RAW_BLOCK_SEC วินาทีใน window (900 s -> 90 ค่า)
       FEATURE  ทำ feature: คำนวณด้วยฟังก์ชันเดียวกับ 02.py (โดเมนเวลา)
  3. ใช้ตัวตรวจจับตัวเดียวกัน (Isolation Forest) ให้คะแนนความผิดปกติของทุก window
     และติดธง window ที่คะแนนสูงสุด FLAG_FRAC ของแต่ละแบบ
  4. เทียบผล: window ที่ถูกติดธง, ความสอดคล้องของคะแนน, และโครงสร้างข้อมูลใน 2 มิติ (PCA)

ข้อมูลจริงไม่มีป้ายกำกับ ผลจึงเป็นการเทียบว่าแต่ละแบบ "มองว่าอะไรผิดปกติ" ให้ดูประกอบกับกราฟสัญญาณ
เช่น RAW มักติดธง window ที่มีจุดหยุดเครื่องหรือระดับที่ไม่ค่อยเกิด ส่วน FEATURE ติดธงเมื่อรูปแบบของสัญญาณเปลี่ยน

Output: output/evaluation/<STEM>/06_scores.csv             คะแนนและธงของทุก window ทั้ง 2 แบบ
        output/evaluation/<STEM>/06_summary.csv            สรุปจำนวนธง, ธงที่ตรงกัน, ความสัมพันธ์ของคะแนน
        output/evaluation/<STEM>/06_compare_timeline.png   สัญญาณตามเวลา + window ที่แต่ละแบบติดธง + คะแนน
        output/evaluation/<STEM>/06_pca.png                window ใน 2 มิติ (PCA) ของ RAW เทียบ FEATURE
        output/evaluation/<STEM>/06_top_windows.png        window ที่คะแนนสูงสุดของแต่ละแบบ

รัน:  python 06.py                                   ใช้ STEM ด้านล่าง
      python 06.py 20240527_CSPEED 20240527_RTORQUE  หลายชุดต่อกัน
ติดตั้ง:  pip install numpy pandas scipy matplotlib scikit-learn PyWavelets
"""

import copy
import importlib.util
import inspect
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

warnings.filterwarnings("ignore")

# ---------------- ตั้งค่า ----------------
BASE_DIR = Path(__file__).resolve().parent
STEMS = ["20240527_CSPEED"]
RAW_DIR = BASE_DIR / "output" / "raw"
OUT_ROOT = BASE_DIR / "output" / "evaluation"

FS = 1.0               # Hz
WINDOW_SEC = 900       # 15 นาที -> ~96 window ต่อวัน
RAW_BLOCK_SEC = 10     # RAW: เฉลี่ยทุก 10 วินาที
FLAG_FRAC = 0.05       # ติดธง 5% ของ window ที่คะแนนสูงสุด
TOP_N = 3              # จำนวน window คะแนนสูงสุดที่แสดงในรูป
SEED = 0

# ---------------- ฟังก์ชัน feature จาก 02.py ----------------
spec = importlib.util.spec_from_file_location("fe02", BASE_DIR / "02.py")
fe02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fe02)          # 02.py มี if __name__ == "__main__" จึงไม่รัน main()
FEATURE_FUNCS = [n for n in ["statistical_features", "tsa_features", "ts_model_features",
                             "filter_features", "stochastic_features"] if hasattr(fe02, n)]


def call_feature(name: str, x: np.ndarray, state: dict) -> dict:
    """เรียกฟังก์ชันของ 02.py ตาม signature ที่มี (fs, rpm, state) ถ้าคำนวณไม่ได้คืน {}"""
    f = getattr(fe02, name)
    kw = {}
    for p in list(inspect.signature(f).parameters)[1:]:
        kw[p] = {"fs": FS, "rpm": None, "state": state, "ch": "", "channel": ""}.get(p)
    try:
        return f(x, **kw)
    except Exception:
        return {}


def raw_vector(x: np.ndarray) -> np.ndarray:
    b = int(RAW_BLOCK_SEC * FS)
    m = len(x) // b
    return x[: m * b].reshape(m, b).mean(axis=1)


def standardize(df: pd.DataFrame) -> np.ndarray:
    """แทน NaN/inf ด้วย median, ตัดคอลัมน์ว่างหรือคงที่, ปรับเป็น z-score"""
    d = df.replace([np.inf, -np.inf], np.nan)
    d = d.loc[:, d.notna().mean() > 0.8]
    d = d.fillna(d.median())
    sd = d.std()
    d = d.loc[:, sd > 0]
    return ((d - d.mean()) / d.std()).clip(-50, 50).to_numpy()


def score(X: np.ndarray) -> np.ndarray:
    return -IsolationForest(n_estimators=500, random_state=SEED).fit(X).score_samples(X)


def run(stem: str):
    t0 = time.time()
    raw = pd.read_csv(RAW_DIR / f"{stem}.csv")
    x_all = pd.to_numeric(raw["value"], errors="coerce").interpolate(limit_direction="both").to_numpy(dtype=float)
    dt = pd.to_datetime(raw["datetime"]) if "datetime" in raw else pd.Series(pd.NaT, index=raw.index)
    W = int(WINDOW_SEC * FS)
    n = len(x_all) // W
    wins = [x_all[i * W:(i + 1) * W] for i in range(n)]
    t_start = [dt.iloc[i * W] for i in range(n)]
    out = OUT_ROOT / stem
    out.mkdir(parents=True, exist_ok=True)

    # สร้างข้อมูล 2 แบบ
    R = pd.DataFrame([raw_vector(w) for w in wins])
    state = {"res_var": [], "res_var0": None}
    if "tsa_features" in FEATURE_FUNCS:
        for w in wins:
            call_feature("tsa_features", w, state)
    rows = []
    for w in wins:
        st, f = copy.deepcopy(state), {}
        for name in FEATURE_FUNCS:
            f.update(call_feature(name, w, st))
        rows.append(f)
    F = pd.DataFrame(rows)
    Xr, Xf = standardize(R), standardize(F)

    # ตัวตรวจจับเดียวกัน
    s_raw, s_feat = score(Xr), score(Xf)
    k = max(1, int(round(n * FLAG_FRAC)))
    flag_raw = np.zeros(n, bool); flag_raw[np.argsort(s_raw)[-k:]] = True
    flag_feat = np.zeros(n, bool); flag_feat[np.argsort(s_feat)[-k:]] = True
    rho = spearmanr(s_raw, s_feat).correlation
    both = int((flag_raw & flag_feat).sum())

    res = pd.DataFrame({"window": range(n), "t_start": t_start,
                        "median": [np.median(w) for w in wins], "min": [w.min() for w in wins],
                        "std": [w.std() for w in wins],
                        "raw_score": s_raw, "raw_flag": flag_raw,
                        "feature_score": s_feat, "feature_flag": flag_feat})
    res.to_csv(out / "06_scores.csv", index=False)
    summ = pd.DataFrame({
        "item": ["windows", "window_sec", "raw_dims", "feature_dims", "flags_each", "flags_both",
                 "flags_raw_only", "flags_feature_only", "spearman_rho_scores"],
        "value": [n, WINDOW_SEC, Xr.shape[1], Xf.shape[1], k, both, k - both, k - both, round(rho, 3)]})
    summ.to_csv(out / "06_summary.csv", index=False)

    # ---------- กราฟ 1: timeline ----------
    tt = np.arange(len(x_all)) / FS / 3600
    fig, ax = plt.subplots(3, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [2, 2, 1.4]})
    for a, flags, name, col in [(ax[0], flag_raw, "RAW (no feature extraction)", "tab:red"),
                                (ax[1], flag_feat, "FEATURE (time-domain features)", "tab:green")]:
        a.plot(tt[: n * W], x_all[: n * W], lw=0.5, color="tab:blue")
        for i in np.flatnonzero(flags):
            a.axvspan(i * W / 3600, (i + 1) * W / 3600, color=col, alpha=0.3)
        a.set_title(f"{name}: {k} flagged windows", fontsize=10, loc="left")
        a.set_ylabel("value"); a.grid(alpha=0.3)
    wc = (np.arange(n) + 0.5) * W / 3600
    z = lambda s: (s - s.mean()) / s.std()
    ax[2].plot(wc, z(s_raw), color="tab:red", marker=".", lw=1, label="RAW score")
    ax[2].plot(wc, z(s_feat), color="tab:green", marker=".", lw=1, label="FEATURE score")
    ax[2].set_ylabel("anomaly score\n(z)"); ax[2].set_xlabel("hours from start"); ax[2].grid(alpha=0.3)
    ax[2].legend(fontsize=8, loc="upper right")
    fig.suptitle(f"{stem}: Isolation Forest on raw data vs features  (both flagged: {both}/{k}, "
                 f"Spearman ρ = {rho:.2f})", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "06_compare_timeline.png", dpi=130); plt.close(fig)

    # ---------- กราฟ 2: PCA ----------
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    med = res["median"].to_numpy()
    for a, X, flags, name in [(ax[0], Xr, flag_raw, "RAW"), (ax[1], Xf, flag_feat, "FEATURE")]:
        p = PCA(2, random_state=SEED).fit(X)
        P = p.transform(X)
        sc = a.scatter(P[:, 0], P[:, 1], c=med, cmap="viridis", s=25)
        a.scatter(P[flags, 0], P[flags, 1], s=110, facecolors="none", edgecolors="red", lw=1.5, label="flagged")
        ev = p.explained_variance_ratio_
        a.set_title(f"{name} ({X.shape[1]} dims)  PC1+PC2 = {ev.sum():.0%} of variance", fontsize=10)
        a.set_xlabel(f"PC1 ({ev[0]:.0%})"); a.set_ylabel(f"PC2 ({ev[1]:.0%})"); a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.colorbar(sc, ax=ax, label="window median value")
    fig.suptitle(f"{stem}: each point = 1 window (colour = operating level)", fontsize=11)
    fig.savefig(out / "06_pca.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    # ---------- กราฟ 3: window คะแนนสูงสุด ----------
    fig, ax = plt.subplots(2, TOP_N, figsize=(4.2 * TOP_N, 5.5), sharey=True)
    for r, (s, name, col) in enumerate([(s_raw, "RAW", "tab:red"), (s_feat, "FEATURE", "tab:green")]):
        for c, i in enumerate(np.argsort(s)[::-1][:TOP_N]):
            a = ax[r, c]
            a.plot(np.arange(W) / FS / 60, wins[i], lw=0.7, color=col)
            ts = t_start[i].strftime("%H:%M") if pd.notna(t_start[i]) else f"window {i}"
            a.set_title(f"{name} #{c + 1}: {ts}", fontsize=9)
            a.grid(alpha=0.3)
        ax[r, 0].set_ylabel(f"{name}\nvalue")
    for a in ax[1]:
        a.set_xlabel("minutes in window")
    fig.suptitle(f"{stem}: windows with the highest anomaly score", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "06_top_windows.png", dpi=120); plt.close(fig)

    print(f"{stem}: {n} windows x {WINDOW_SEC} s | RAW {Xr.shape[1]} dims, FEATURE {Xf.shape[1]} dims")
    print(f"  ติดธงแบบละ {k} window, ตรงกัน {both}, Spearman ρ ของคะแนน = {rho:.2f}")
    for name, flags in [("RAW", flag_raw), ("FEATURE", flag_feat)]:
        sel = res[flags]
        times = ", ".join(t.strftime("%H:%M") if pd.notna(t) else str(w) for t, w in zip(sel.t_start, sel.window))
        print(f"  {name:8s} ติดธง: {times}")
    print(f"  บันทึกที่ {out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    for s in (sys.argv[1:] or STEMS):
        run(s.removesuffix(".csv"))
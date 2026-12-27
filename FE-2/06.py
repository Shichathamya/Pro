"""
06.py - เปรียบเทียบการตรวจจับความผิดปกติ ระหว่าง "ไม่ทำ feature" (ข้อมูลดิบ) กับ "ทำ feature" (FE-2)

ใช้ข้อมูลจริงตามที่เป็น ไม่ฉีดความผิดปกติเพิ่ม
  1. อ่าน output/raw/<STEM>.csv (จาก 01.py) แบ่ง window ด้วยค่าใน 02.py (WINDOW_FRACTION / WINDOW_SEC,
     OVERLAP, MAX_MISSING) -> window เดียวกับที่ 02.py ใช้สกัด feature
     ต้องมีอย่างน้อย MIN_WINDOWS window ถ้าน้อยกว่า ให้ตั้งใน 02.py เช่น WINDOW_FRACTION = None, WINDOW_SEC = 900
  2. สร้างข้อมูลหลายชุดของทุก window
       RAW          ไม่ทำ feature: ค่าเฉลี่ยทุก RAW_BLOCK_SEC วินาทีใน window
       FEATURE      ทำ feature: 02.compute_features() โดเมนเวลา (FEATURE_DOMAINS) ตัดคอลัมน์ว่าง/คงที่แบบเดียวกับ 03.py
       TOP_LS       feature อันดับดี TOP_K ตัว ตามอันดับของ 04.py แยกเกณฑ์ (Laplacian Score)
       TOP_Mon      ... (Monotonicity)
       TOP_Corr     ... (Correlation)
       TOP_Rob      ... (Robustness)
       TOP_overall  ... (อันดับรวม = mean_rank ของ 04.py)
       อันดับอ่านจาก output/ranking/<STEM>/time/<STEM>_time_scores.csv (ต้องรัน 02-04 ด้วย window ชุดเดียวกันก่อน)
  3. ใช้ตัวตรวจจับตัวเดียวกัน (Isolation Forest) ให้คะแนนความผิดปกติของทุก window ทุกชุด
     และติดธงเฉพาะ window ที่คะแนนสูงผิดปกติเมื่อเทียบกับ window อื่นของวันนั้น
     (robust z-score ของคะแนน > Z_THRESHOLD) จำนวนธงจึงขึ้นกับข้อมูล อาจเป็น 0 ได้
  4. เทียบผล: window ที่ถูกติดธง, ธงที่ตรงกับ RAW / FEATURE, ความสอดคล้องของคะแนน (Spearman ρ),
     และโครงสร้างข้อมูลใน 2 มิติ (PCA)

ข้อมูลจริงไม่มีป้ายกำกับ ผลจึงเป็นการเทียบว่าแต่ละแบบ "มองว่าอะไรผิดปกติ" ให้ดูประกอบกับกราฟสัญญาณ
เช่น RAW มักติดธง window ที่มีจุดหยุดเครื่องหรือระดับที่ไม่ค่อยเกิด ส่วน FEATURE ติดธงเมื่อรูปแบบของสัญญาณเปลี่ยน

Output: output/evaluation/<STEM>/06_scores.csv             คะแนน, robust z และธงของทุก window ทุกชุด
        output/evaluation/<STEM>/06_summary.csv            1 แถว = 1 ชุด: จำนวนคอลัมน์, จำนวนธง, ธงที่ตรงกับ RAW / FEATURE, ρ
        output/evaluation/<STEM>/06_selected_features.csv  รายชื่อ feature ของแต่ละชุด TOP_*
        รูปแยกตามชุด (<SET> = FEATURE, TOP_LS, TOP_Mon, TOP_Corr, TOP_Rob, TOP_overall)
          FEATURE เทียบกับ RAW, TOP_* เทียบกับ RAW และ FEATURE
        output/evaluation/<STEM>/06_<SET>_timeline.png     สัญญาณ + window ที่ติดธง (แถวละชุด) + คะแนน (robust z)
        output/evaluation/<STEM>/06_<SET>_pca.png          window ใน 2 มิติ (PCA)
        output/evaluation/<STEM>/06_<SET>_top_windows.png  window ที่คะแนนสูงสุด

รัน:  python 06.py                                   ใช้ STEM ด้านล่าง
      python 06.py 20240527_CSPEED 20240527_RTORQUE  หลายชุดต่อกัน
ติดตั้ง:  pip install numpy pandas scipy matplotlib scikit-learn PyWavelets
"""

import importlib.util
import re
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
STEMS = ["20240605_RTORQUE"]
RAW_DIR = BASE_DIR / "output" / "raw"
FEAT_DIR = BASE_DIR / "output" / "features"
RANK_ROOT = BASE_DIR / "output" / "ranking"
OUT_ROOT = BASE_DIR / "output" / "evaluation"

FEATURE_DOMAINS = ["time"]   # domain ของ feature ที่ใช้เทียบ (ตาม 02.py) ใช้เฉพาะโดเมนเวลา
FEATURE_GROUPS = ["T", "TSA", "TS", "FB", "SP"]   # กลุ่มในโดเมนเวลาที่ใช้ (ทั้ง FEATURE และ TOP_*)
#   T   = Statistical functions (T1-T28)        TSA = Time synchronous averaging
#   TS  = Time series regressive models (AR/MA/ARMA/ARIMA)
#   FB  = Filter-based (demodulation, Prony, ANC)  SP = Stochastic parameter (Lyapunov, thresholding)
#   เช่น ["T"] = ใช้เฉพาะ Statistical functions
RAW_BLOCK_SEC = 10     # RAW: เฉลี่ยทุก 10 วินาที
MIN_WINDOWS = 20       # Isolation Forest ต้องมี window มากพอ
Z_THRESHOLD = 3.0      # ติดธงเมื่อ (คะแนน − median) / (1.4826 · MAD) เกินค่านี้ (3 ≈ ห่างจากส่วนใหญ่ 3 เท่าของความแปรปรวนปกติ)
MAX_FLAGS = None       # จำกัดจำนวนธงสูงสุดต่อแบบ เช่น 10 (None = ไม่จำกัด)
TOP_N = 3              # จำนวน window คะแนนสูงสุดที่แสดงในรูป
TOP_K = 10             # จำนวน feature อันดับดีที่เลือกจาก 04.py ในแต่ละชุด TOP_*
RANK_SETS = {          # ชื่อชุด -> คอลัมน์อันดับใน <STEM>_time_scores.csv (ค่าน้อย = อันดับดี)
    "TOP_LS": "LS_rank", "TOP_Mon": "Mon_rank", "TOP_Corr": "Corr_rank", "TOP_Rob": "Rob_rank",
    "TOP_overall": "mean_rank",
}
SEED = 0

# ---------------- ใช้ค่าและฟังก์ชันจาก 02.py / 03.py ----------------
def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, BASE_DIR / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fe02 = _load("fe02", "02.py")          # 02.py / 03.py มี if __name__ == "__main__" จึงไม่รัน main()
REL_EPS = _load("fe03", "03.py").REL_EPS


def raw_vector(x: np.ndarray, fs: float) -> np.ndarray:
    b = max(1, int(round(RAW_BLOCK_SEC * fs)))
    m = len(x) // b
    with np.errstate(all="ignore"):
        return np.nanmean(x[: m * b].reshape(m, b), axis=1)


def standardize(df: pd.DataFrame) -> np.ndarray:
    """ตัดคอลัมน์ที่มี NaN/inf หรือค่าคงที่ (เกณฑ์เดียวกับ 03.py) แล้วปรับเป็น z-score"""
    d = df.replace([np.inf, -np.inf], np.nan)
    d = d.loc[:, d.notna().all()]
    sd = d.std(ddof=0)
    d = d.loc[:, (sd > 0) & (sd > REL_EPS * d.abs().mean())]
    return ((d - d.mean()) / d.std(ddof=0)).to_numpy()


def score(X: np.ndarray) -> np.ndarray:
    return -IsolationForest(n_estimators=500, random_state=SEED).fit(X).score_samples(X)


def robust_z(s: np.ndarray) -> np.ndarray:
    """z-score ที่ไม่ถูกดึงโดยค่าสุดขั้ว: (s − median) / (1.4826 · MAD)"""
    mad = 1.4826 * np.median(np.abs(s - np.median(s)))
    return (s - np.median(s)) / (mad if mad > 0 else s.std() or 1.0)


def group_of(name: str) -> str:
    m = re.match(r"^(?:[A-Z]+_)?([A-Z]+)\d", name)
    return m.group(1) if m else ""


def time_only(cols, ch: str) -> list:
    """เก็บเฉพาะ feature โดเมนเวลาตาม 02.py (DOMAIN_PATTERNS['time']) และอยู่ใน FEATURE_GROUPS"""
    pat = fe02.DOMAIN_PATTERNS["time"]
    keep = []
    for c in cols:
        full = c if c.startswith(f"{ch}_") else f"{ch}_{c}"
        in_time = any(re.search(p, full) or re.search(p, c) for p in (pat if isinstance(pat, (list, tuple)) else [pat]))
        if in_time and group_of(c) in FEATURE_GROUPS:
            keep.append(c)
    return keep


def ranked_sets(stem: str, ch: str, n_windows: int) -> dict:
    """feature อันดับดี TOP_K ตัวของแต่ละเกณฑ์จาก 04.py (ชื่อไม่มี prefix ช่อง เช่น T3_rms)"""
    f = RANK_ROOT / stem / "time" / f"{stem}_time_scores.csv"
    if not f.exists():
        print(f"  ไม่พบ {f} -> ข้ามชุด TOP_* (ให้รัน 02-04 ก่อน)")
        return {}
    feat_csv = FEAT_DIR / f"{stem}_time_features.csv"
    if feat_csv.exists():
        n02 = len(pd.read_csv(feat_csv, usecols=["window"]))
        if n02 != n_windows:
            print(f"  คำเตือน: 02.py ได้ {n02} window แต่ 06.py ได้ {n_windows} window "
                  "-> อันดับจาก 04.py มาจาก window คนละชุด ให้รัน 02-04 ใหม่ด้วยค่าปัจจุบัน")
    sc = pd.read_csv(f, index_col="feature")
    sc.index = [i.removeprefix(f"{ch}_") for i in sc.index]
    sc = sc.loc[time_only(sc.index, ch)]                      # เลือก k ตัวจาก feature โดเมนเวลาเท่านั้น
    out = {}
    for name, col in RANK_SETS.items():
        if col in sc.columns:
            out[name] = list(sc[col].sort_values(kind="stable").index[:TOP_K])
    return out


def flag(s: np.ndarray) -> np.ndarray:
    z = robust_z(s)
    f = z > Z_THRESHOLD
    if MAX_FLAGS is not None and f.sum() > MAX_FLAGS:
        keep = np.argsort(z)[::-1][:MAX_FLAGS]
        f = np.zeros(len(s), bool); f[keep] = True
    return f


def run(stem: str):
    t0 = time.time()
    raw = pd.read_csv(RAW_DIR / f"{stem}.csv")
    x_all = pd.to_numeric(raw["value"], errors="coerce").to_numpy(dtype=float)
    t = raw["time"].to_numpy(dtype=float)
    fs = 1 / np.median(np.diff(t))
    dt = pd.to_datetime(raw["datetime"]) if "datetime" in raw else pd.Series(pd.NaT, index=raw.index)
    ch = stem.split("_")[-1]
    rpm = fe02.read_rpm(stem, ch)

    # window เดียวกับ 02.py
    W = fe02.window_size(len(x_all), fs)
    starts = [s0 for s0 in fe02.window_starts(len(x_all), W, fe02.OVERLAP)
              if np.isnan(x_all[s0:s0 + W]).mean() <= fe02.MAX_MISSING]
    n = len(starts)
    if n < MIN_WINDOWS:
        raise ValueError(f"{stem}: ได้ {n} window (ขนาด {W / fs:.0f} s) น้อยกว่า MIN_WINDOWS = {MIN_WINDOWS}\n"
                         "ให้ตั้งใน 02.py เช่น WINDOW_FRACTION = None, WINDOW_SEC = 900 แล้วรัน 02-05 ใหม่")
    wins = [x_all[s0:s0 + W] for s0 in starts]
    t_start = [dt.iloc[s0] for s0 in starts]
    out = OUT_ROOT / stem
    out.mkdir(parents=True, exist_ok=True)

    # สร้างข้อมูลแต่ละชุด
    R = pd.DataFrame([raw_vector(w, fs) for w in wins])
    state = {"res_var": [], "res_var0": None}               # ลำดับ window เหมือน 02.py (NA4 ใช้ window ก่อนหน้า)
    F = pd.DataFrame([fe02.compute_features(w, fs, rpm, ch, state, FEATURE_DOMAINS) for w in wins])
    F = F[time_only(F.columns, ch)]
    groups = sorted({group_of(c) for c in F.columns})
    sets = {"RAW": standardize(R), "FEATURE": standardize(F)}
    picks = ranked_sets(stem, ch, n)
    for name, cols in picks.items():
        cols = [c for c in cols if c in F.columns]
        sets[name] = standardize(F[cols])
    pd.DataFrame({k: pd.Series(v) for k, v in picks.items()}).to_csv(out / "06_selected_features.csv",
                                                                       index_label="rank")
    names = list(sets)

    # ตัวตรวจจับเดียวกันทุกชุด
    S = {k: score(X) for k, X in sets.items()}
    Zs = {k: robust_z(v) for k, v in S.items()}
    FL = {k: flag(v) for k, v in S.items()}

    res = pd.DataFrame({"window": range(n), "t_start": t_start,
                        "median": [np.median(w) for w in wins], "min": [w.min() for w in wins],
                        "std": [w.std() for w in wins]})
    for k in names:
        res[f"{k}_score"], res[f"{k}_z"], res[f"{k}_flag"] = S[k], Zs[k], FL[k]
    res.to_csv(out / "06_scores.csv", index=False)
    summ = pd.DataFrame([{
        "set": k, "dims": sets[k].shape[1], "flags": int(FL[k].sum()),
        "flags_also_RAW": int((FL[k] & FL["RAW"]).sum()),
        "flags_also_FEATURE": int((FL[k] & FL["FEATURE"]).sum()),
        "rho_vs_RAW": round(spearmanr(S[k], S["RAW"]).correlation, 3),
        "rho_vs_FEATURE": round(spearmanr(S[k], S["FEATURE"]).correlation, 3),
        "flag_times": ", ".join(t_start[i].strftime("%H:%M") if pd.notna(t_start[i]) else str(i)
                                for i in np.flatnonzero(FL[k])),
    } for k in names])
    summ.insert(1, "window_sec", round(W / fs))
    summ.to_csv(out / "06_summary.csv", index=False)

    COL = {"RAW": "tab:red", "FEATURE": "tab:green"}
    tops = [k for k in names if k not in COL]
    tt = t / 3600
    wc = np.array([t[s0] + W / fs / 2 for s0 in starts]) / 3600
    label = {"RAW": "RAW (no feature extraction)", "FEATURE": "FEATURE (all time-domain features)"}

    # แต่ละรูป: FEATURE เทียบ RAW, TOP_* เทียบ RAW และ FEATURE
    for k in ["FEATURE"] + tops:
        show = ["RAW", "FEATURE"] + ([k] if k in tops else [])
        col = dict(COL, **{k: "tab:purple"} if k in tops else {})
        lab = dict(label, **{k: f"{k} (top {TOP_K} features by {RANK_SETS[k]})"} if k in tops else {})
        tag = k
        np_ = len(show)

        # ---------- กราฟ 1: timeline ----------
        fig, ax = plt.subplots(np_ + 1, 1, figsize=(14, 2.6 * np_ + 2.6), sharex=True,
                               gridspec_kw={"height_ratios": [2] * np_ + [1.4]})
        for a, m in zip(ax, show):
            a.plot(tt, x_all, lw=0.5, color="tab:blue")
            for i in np.flatnonzero(FL[m]):
                a.axvspan(t[starts[i]] / 3600, t[min(starts[i] + W, len(t) - 1)] / 3600, color=col[m], alpha=0.3)
            a.set_title(f"{lab[m]}: {int(FL[m].sum())} flagged windows", fontsize=10, loc="left")
            a.set_ylabel("value"); a.grid(alpha=0.3)
        for m in show:
            ax[-1].plot(wc, Zs[m], color=col[m], marker=".", lw=1, label=f"{m} score")
        ax[-1].axhline(Z_THRESHOLD, color="k", ls="--", lw=1, label=f"threshold z = {Z_THRESHOLD:g}")
        ax[-1].set_ylabel("anomaly score\n(robust z)"); ax[-1].set_xlabel("hours from start")
        ax[-1].grid(alpha=0.3); ax[-1].legend(fontsize=8, loc="upper left", ncol=len(show) + 1)
        both = int((FL[k] & FL["RAW"]).sum())
        rho = spearmanr(S[k], S["RAW"]).correlation
        extra = ""
        if k in tops:
            extra = (f", same as FEATURE {int((FL[k] & FL['FEATURE']).sum())}, "
                     f"ρ vs FEATURE = {spearmanr(S[k], S['FEATURE']).correlation:.2f}")
        fig.suptitle(f"{stem}: Isolation Forest, {k} vs RAW  (flagged {k} {int(FL[k].sum())}, "
                     f"RAW {int(FL['RAW'].sum())}, both {both}, ρ vs RAW = {rho:.2f}{extra})", fontsize=11)
        fig.tight_layout(); fig.savefig(out / f"06_{tag}_timeline.png", dpi=130); plt.close(fig)

        # ---------- กราฟ 2: PCA ----------
        fig, ax = plt.subplots(1, np_, figsize=(6 * np_, 5), squeeze=False)
        med = res["median"].to_numpy()
        sc = None
        for a, m in zip(ax[0], show):
            X = sets[m]
            if X.shape[1] < 2:
                a.set_title(f"{m}: < 2 columns", fontsize=10); a.axis("off"); continue
            pc = PCA(2, random_state=SEED).fit(X)
            P = pc.transform(X)
            sc = a.scatter(P[:, 0], P[:, 1], c=med, cmap="viridis", s=25)
            a.scatter(P[FL[m], 0], P[FL[m], 1], s=110, facecolors="none", edgecolors="red", lw=1.5, label="flagged")
            ev = pc.explained_variance_ratio_
            a.set_title(f"{m} ({X.shape[1]} dims)  PC1+PC2 = {ev.sum():.0%} of variance", fontsize=10)
            a.set_xlabel(f"PC1 ({ev[0]:.0%})"); a.set_ylabel(f"PC2 ({ev[1]:.0%})"); a.grid(alpha=0.3)
            a.legend(fontsize=8)
        if sc is not None:
            fig.colorbar(sc, ax=ax, label="window median value")
        fig.suptitle(f"{stem}: each point = 1 window (colour = operating level)", fontsize=11)
        fig.savefig(out / f"06_{tag}_pca.png", dpi=130, bbox_inches="tight"); plt.close(fig)

        # ---------- กราฟ 3: window คะแนนสูงสุด ----------
        fig, ax = plt.subplots(np_, TOP_N, figsize=(4.2 * TOP_N, 2.75 * np_), sharey=True, squeeze=False)
        for r, m in enumerate(show):
            for c, i in enumerate(np.argsort(S[m])[::-1][:TOP_N]):
                a = ax[r, c]
                a.plot(np.arange(len(wins[i])) / fs / 60, wins[i], lw=0.7, color=col[m])
                ts = t_start[i].strftime("%H:%M") if pd.notna(t_start[i]) else f"window {i}"
                zi = Zs[m][i]
                a.set_title(f"{m} #{c + 1}: {ts}  z = {zi:.1f}" + ("  FLAG" if zi > Z_THRESHOLD else ""),
                            fontsize=9, color="black" if zi > Z_THRESHOLD else "0.5")
                a.grid(alpha=0.3)
            ax[r, 0].set_ylabel(f"{m}\nvalue")
        for a in ax[-1]:
            a.set_xlabel("minutes in window")
        fig.suptitle(f"{stem}: windows with the highest anomaly score", fontsize=11)
        fig.tight_layout(); fig.savefig(out / f"06_{tag}_top_windows.png", dpi=120); plt.close(fig)

    print(f"{stem}: {n} windows x {W / fs:.0f} s | FEATURE groups: {' '.join(groups)} | TOP_K = {TOP_K}")
    print(summ.drop(columns="window_sec").to_string(index=False))
    for k, cols in picks.items():
        print(f"  {k:12s} {', '.join(cols)}")
    print(f"  บันทึกที่ {out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    for s in (sys.argv[1:] or STEMS):
        run(s.removesuffix(".csv"))
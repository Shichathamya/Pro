"""
07.py - I-chart ของ feature อันดับดี (TOP_K จาก 06.py) และอธิบายว่า window ที่ Isolation Forest ติดธง
        มี feature ไหนออกนอกเส้นควบคุมบ้าง

ขั้นตอน
  1. อ่านผลของ 06.py
       output/evaluation/<STEM>/06_scores.csv             ธงและ robust z ของ Isolation Forest ทุก window
       output/evaluation/<STEM>/06_selected_features.csv  feature ของแต่ละชุด TOP_* (เลือกจากอันดับของ 04.py)
     และค่า feature ของทุก window จาก 02.py: output/features/<STEM>_time_features.csv
  2. ทำ I-chart (individuals chart) ของ feature แต่ละตัว
       MR_i = |x_i - x_(i-1)|,  CL = mean(x),  UCL/LCL = CL ± 2.66 · mean(MR)     (2.66 = 3 / d2, d2 = 1.128)
     ค่า CL และ MR คิดจากช่วงอ้างอิง (PHASE1_FRACTION) แล้วใช้เส้นเดียวกันกับทุก window
     LIMITS = "robust" ใช้ median ± 3 · 1.4826 · MAD แทน (ทนต่อค่าผิดปกติในช่วงอ้างอิงมากกว่า)
  3. สำหรับทุก window ที่ Isolation Forest ของชุดนั้นติดธง ดูว่า feature ไหนเกิน UCL หรือต่ำกว่า LCL
     และห่างจากเส้นกลางกี่ sigma (sigma = mean(MR) / 1.128)

Output: output/evaluation/<STEM>/07_limits.csv          เส้นควบคุมของ feature แต่ละตัว + จำนวนจุดที่ออกนอกเส้น
        output/evaluation/<STEM>/07_flag_explain.csv    1 แถว = 1 window ที่ติดธง: feature ที่ออกนอกเส้น
        output/evaluation/<STEM>/07_out_points.csv      ทุกจุดที่ออกนอกเส้น (ทั้ง window ที่ติดธงและไม่ติดธง)
        output/evaluation/<STEM>/07_<SET>_ichart.png    I-chart ของ feature ในชุดนั้น (แถบสี = window ที่ IF ติดธง)

รัน:  python 07.py                     (รัน 02, 03, 04, 06 ก่อน ด้วย window ชุดเดียวกัน)
      python 07.py 20240527_CSPEED
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------- ตั้งค่า ----------------
BASE_DIR = Path(__file__).resolve().parent
STEMS = ["20240605_RTORQUE"]
FEAT_DIR = BASE_DIR / "output" / "features"
EVAL_ROOT = BASE_DIR / "output" / "evaluation"

SETS = ["TOP_LS", "TOP_Mon", "TOP_Corr", "TOP_Rob", "TOP_overall"]   # ชุดจาก 06.py ที่จะทำ I-chart
LIMITS = "imr"            # "imr" = CL ± 2.66·MR̄ (I-MR chart มาตรฐาน), "robust" = median ± 3·1.4826·MAD
PHASE1_FRACTION = 1.0     # สัดส่วน window ช่วงแรกที่ใช้คำนวณเส้นควบคุม (1.0 = ทั้งวัน, 0.5 = ครึ่งวันแรก)
D2 = 1.128                # ค่าคงที่ d2 ของ moving range ขนาด 2
L = 3.0                   # เส้นควบคุมที่ ± L sigma (3 -> 2.66 = 3 / 1.128)


def limits(x: np.ndarray) -> tuple[float, float, float, float]:
    """คืน (CL, sigma, LCL, UCL) จากช่วงอ้างอิง"""
    ref = x[: max(2, int(round(len(x) * PHASE1_FRACTION)))]
    ref = ref[np.isfinite(ref)]
    if LIMITS == "robust":
        cl = np.median(ref)
        sigma = 1.4826 * np.median(np.abs(ref - cl))
    else:
        cl = ref.mean()
        sigma = np.abs(np.diff(ref)).mean() / D2
    return cl, sigma, cl - L * sigma, cl + L * sigma


def run(stem: str):
    ev = EVAL_ROOT / stem
    sc = pd.read_csv(ev / "06_scores.csv")
    sel = pd.read_csv(ev / "06_selected_features.csv")
    ch = stem.split("_")[-1]
    F = pd.read_csv(FEAT_DIR / f"{stem}_time_features.csv")
    F.columns = [c.removeprefix(f"{ch}_") for c in F.columns]
    if len(F) != len(sc):
        raise ValueError(f"{stem}: 02.py มี {len(F)} window แต่ 06.py มี {len(sc)} window "
                         "-> รัน 02, 03, 04, 06 ใหม่ด้วยค่า window เดียวกัน")
    t_lab = pd.to_datetime(sc["t_start"], errors="coerce")
    tlabel = [t.strftime("%H:%M") if pd.notna(t) else f"w{w}" for t, w in zip(t_lab, sc["window"])]
    x_h = np.arange(len(sc)) if t_lab.isna().all() else \
        ((t_lab - t_lab.iloc[0]).dt.total_seconds() / 3600).to_numpy()

    sets = [s for s in SETS if s in sel.columns and f"{s}_flag" in sc.columns]
    lim_rows, out_rows, exp_rows = [], [], []
    for s in sets:
        feats = [f for f in sel[s].dropna() if f in F.columns]
        flag = sc[f"{s}_flag"].astype(bool).to_numpy()
        z_if = sc[f"{s}_z"].to_numpy()
        info = {}
        for f in feats:
            x = F[f].to_numpy(dtype=float)
            cl, sg, lcl, ucl = limits(x)
            hi, lo = x > ucl, x < lcl
            info[f] = (x, cl, sg, lcl, ucl, hi, lo)
            lim_rows.append({"set": s, "feature": f, "CL": cl, "sigma": sg, "LCL": lcl, "UCL": ucl,
                             "n_out": int((hi | lo).sum()), "n_out_on_IF_flag": int(((hi | lo) & flag).sum())})
            for i in np.flatnonzero(hi | lo):
                out_rows.append({"set": s, "window": i, "t_start": tlabel[i], "feature": f, "value": x[i],
                                 "LCL": lcl, "UCL": ucl, "side": "above UCL" if hi[i] else "below LCL",
                                 "sigma_from_CL": (x[i] - cl) / sg if sg > 0 else np.nan,
                                 "IF_flag": bool(flag[i])})

        # ---------- ตารางอธิบาย window ที่ติดธง ----------
        for i in np.flatnonzero(flag):
            hits = []
            for f, (x, cl, sg, lcl, ucl, hi, lo) in info.items():
                if hi[i] or lo[i]:
                    d = (x[i] - cl) / sg if sg > 0 else np.nan
                    hits.append((abs(d), f"{f} {'↑' if hi[i] else '↓'} ({d:+.1f}σ)"))
            hits.sort(reverse=True)
            exp_rows.append({"set": s, "window": i, "t_start": tlabel[i], "IF_z": round(z_if[i], 2),
                             "n_features_out": len(hits), "n_features": len(feats),
                             "features_out": ", ".join(h for _, h in hits) or "- (ไม่มี feature เดี่ยวออกนอกเส้น)"})

        # ---------- กราฟ I-chart ----------
        nc = 2
        nr = int(np.ceil(len(feats) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(15, 2.3 * nr + 0.8), sharex=True, squeeze=False)
        for a, f in zip(axs.ravel(), feats):
            x, cl, sg, lcl, ucl, hi, lo = info[f]
            for i in np.flatnonzero(flag):
                a.axvspan(x_h[i] - 0.12, x_h[i] + 0.12, color="tab:purple", alpha=0.25, lw=0)
            a.plot(x_h, x, color="tab:blue", lw=0.9, marker=".", ms=3)
            a.axhline(cl, color="k", lw=0.8)
            a.axhline(ucl, color="tab:red", ls="--", lw=0.9)
            a.axhline(lcl, color="tab:red", ls="--", lw=0.9)
            out = hi | lo
            a.scatter(x_h[out], x[out], color="tab:red", s=22, zorder=3)
            a.set_title(f"{f}  (out of limits {int(out.sum())}, on IF flags {int((out & flag).sum())})",
                        fontsize=9, loc="left")
            a.tick_params(labelsize=7); a.grid(alpha=0.3)
        for a in axs.ravel()[len(feats):]:
            a.axis("off")
        for a in axs[-1]:
            a.set_xlabel("hours from start", fontsize=8)
        lname = "CL ± 2.66·MR̄" if LIMITS == "imr" else "median ± 3·1.4826·MAD"
        fig.suptitle(f"{stem}: I-chart of {s} features  (limits {lname}, Phase I = first "
                     f"{PHASE1_FRACTION:.0%} of windows; purple band = Isolation Forest flag, red dot = out of limits)",
                     fontsize=10)
        fig.tight_layout(); fig.savefig(ev / f"07_{s}_ichart.png", dpi=120); plt.close(fig)

    pd.DataFrame(lim_rows).to_csv(ev / "07_limits.csv", index=False)
    pd.DataFrame(out_rows).to_csv(ev / "07_out_points.csv", index=False)
    exp = pd.DataFrame(exp_rows)
    exp.to_csv(ev / "07_flag_explain.csv", index=False)

    print(f"{stem}: I-chart ({LIMITS}, Phase I {PHASE1_FRACTION:.0%}) ของ {', '.join(sets) or '-'}")
    for s in sets:
        e = exp[exp["set"] == s] if len(exp) else exp
        print(f"\n  {s}: Isolation Forest ติดธง {len(e)} window")
        for _, r in e.iterrows():
            print(f"    {r.t_start}  IF z = {r.IF_z:5.2f}  ออกนอกเส้น {r.n_features_out}/{r.n_features}: {r.features_out}")
    print(f"\n  บันทึกที่ {ev}")


if __name__ == "__main__":
    for st in (sys.argv[1:] or STEMS):
        run(st.removesuffix(".csv"))
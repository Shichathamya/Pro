"""
00.py - เลือกชุดข้อมูลใน output/raw แล้วแสดงเป็นกราฟ

Input : output/raw/<ชื่อไฟล์>.csv (จาก 01.py) คอลัมน์ time, value (และ datetime ถ้ามี)
Output: pict/<ชื่อไฟล์>.png                         กราฟสัญญาณทั้งชุด
        pict/<ชื่อไฟล์>/A0_windows.png              สัญญาณที่แบ่ง window แล้ว (ขนาด window ตาม 02.py)
        pict/<ชื่อไฟล์>/windows_summary.csv         ช่วงเวลาและค่าสรุปของทุก window
        pict/<ชื่อไฟล์>/statistical_by_window.csv   ค่า Statistical functions ของทุก window (1 แถว = 1 window)
        pict/<ชื่อไฟล์>/S0_statistical_by_window.png  ค่า Statistical functions แต่ละตัวเทียบกันข้าม window
        pict/<ชื่อไฟล์>/W00/, W01/, ...             1 folder = 1 window
            data.csv                                ข้อมูลของ window นั้น (time, value)
            signal.png                              สัญญาณของ window
            statistical.csv                         ค่า Statistical functions (T1–T28) ของ window
            S1a_level_spread.png                    Mean, STD, Variance, RMS, Standard error
            S1b_extremes.png                        Peak amplitude, Peak-to-peak (Max/Min), Histogram LB / UB
            S1c_distribution.png                    Histogram, Skewness, Kurtosis, Entropy
            S2_counting.png                         Zero crossing, Slope sign change, Willison amplitude (ช่วงขยาย)
            S3_factors_moments.png                  ค่าไร้หน่วย: factor 5 ตัว + skewness, kurtosis, HOM5–9, cumulant
            S4_table.png                            ตารางค่า T1–T28
            A1_tsa.png                              Time synchronous averaging (rpm, TSA_PERIOD_S หรือคาบจาก autocorrelation)
            A2_time_series.png                      Time series regressive models (AR)
            A3_demodulation.png                     Filter-based: Demodulation (envelope)
            A4_prony.png                            Filter-based: Prony model
            A5_stochastic.png                       Stochastic: phase space (chaos, correlation dimension)
            A6_thresholding.png                     Stochastic: thresholding

วิธีเลือกไฟล์:
  แก้ RAW_FILE ด้านล่าง หรือระบุตอนรัน:  python 00.py 20240522_RTORQUE

ค่าที่ใช้ (ขนาด window, อันดับ AR, Prony, embedding, wavelet ฯลฯ) อ่านจาก 02.py
เพื่อให้กราฟตรงกับ feature ที่ 02.py คำนวณ
"""

import importlib.util
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import hilbert

# ---------------- ตั้งค่า ----------------
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "output" / "raw"
PICT_DIR = BASE_DIR / "pict"
PICT_DIR.mkdir(parents=True, exist_ok=True)

RAW_FILE = "20240527_CSPEED.csv"   # เลือก 1 ไฟล์ใน output/raw    20240608_RSPEED  20240608_CSPEED

PLOT_ADVANCED = True    # สร้าง folder ของแต่ละ window พร้อมกราฟ Advanced techniques
WINDOWS = None          # window ที่จะสร้าง เช่น [0, 5, 9]  (None = ทุก window)
ZOOM_POINTS = 300       # จำนวนจุดที่แสดงในกราฟ demodulation และ time series
TSA_PERIOD_S = None     # คาบ (วินาที) ที่ใช้ทำ TSA เมื่อไม่มี rpm เช่น 60  (None = ประมาณจาก autocorrelation)
TSA_ACF_MIN = 0.2       # ค่า autocorrelation ขั้นต่ำของยอดที่ถือว่าเป็นคาบจริง
SHOW = True             # เปิดหน้าต่างกราฟสัญญาณทั้งชุดหลังรันเสร็จ


def load_02():
    """โหลด 02.py เป็น module (ชื่อไฟล์ขึ้นต้นด้วยตัวเลข จึง import ตรง ๆ ไม่ได้)"""
    spec = importlib.util.spec_from_file_location("fe02", BASE_DIR / "02.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------- กราฟสัญญาณทั้งชุด ----------------
def plot_raw(df: pd.DataFrame, stem: str):
    if "datetime" in df.columns:
        x, xlabel = pd.to_datetime(df["datetime"]), "Time"
    else:
        x, xlabel = df["time"], "Time (s)"
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.plot(x, df["value"], lw=0.6)
    ax.set(title=stem, xlabel=xlabel, ylabel=stem.split("_")[-1])
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    out = PICT_DIR / f"{stem}.png"
    fig.savefig(out, dpi=130)
    print(f"บันทึกรูป: {out}")
    return fig


# ---------------- คาบที่ใช้ทำ TSA ----------------
def estimate_period(x: np.ndarray, fs: float):
    """ประมาณคาบ (จำนวนจุด) จาก autocorrelation: ยอดแรกหลังจากค่าตัดศูนย์ครั้งแรก"""
    c = x - x.mean()
    n = len(c)
    F = np.fft.rfft(c, 2 * n)
    acf = np.fft.irfft(F * np.conj(F))[: n // 2]
    acf = acf / acf[0]
    neg = np.flatnonzero(acf < 0)
    if not len(neg):
        return None
    lag = neg[0] + int(np.argmax(acf[neg[0]:]))
    return float(lag) if acf[lag] >= TSA_ACF_MIN else None


def tsa_period(seg, fs, rpm):
    """คืน (จำนวนจุดต่อคาบ, ที่มาของคาบ) เรียงตาม rpm -> TSA_PERIOD_S -> ประมาณจาก autocorrelation"""
    if rpm and not np.isnan(rpm):
        return fs * 60 / rpm, f"rpm = {rpm:.0f}"
    if TSA_PERIOD_S:
        return fs * TSA_PERIOD_S, f"period = {TSA_PERIOD_S:g} s (TSA_PERIOD_S)"
    T = estimate_period(seg, fs)
    if T is None:
        return None, "หาคาบจาก autocorrelation ไม่ได้ (สัญญาณไม่เป็นคาบชัด)"
    return T, f"period = {T / fs:.4g} s (estimated from autocorrelation)"


# ---------------- กราฟของ 1 window ----------------
def plot_window(seg, tseg, fs, rpm, m, out: Path, tag: str, stat_rows=None):
    """สร้างกราฟทุกเทคนิคของ window เดียว ลงใน folder out  คืน (รายการรูปที่สร้าง, หมายเหตุ)"""
    stat_rows = [] if stat_rows is None else stat_rows
    x = seg - seg.mean()
    z = x / seg.std()
    nan_sp = {"SP1_lyapunov_exponent": np.nan, "SP2_correlation_dimension": np.nan,
              "SP5_threshold_coeff_fraction": np.nan}
    try:
        f_sp = m.stochastic_features(seg, fs)
    except (ValueError, IndexError, np.linalg.LinAlgError):
        f_sp = nan_sp

    def p_signal():
        fig, ax = plt.subplots(figsize=(10, 3.2))
        ax.plot(tseg, seg, lw=0.5)
        ax.set(title=f"{tag}: signal", xlabel="Time (s)")
        ax.grid(alpha=0.3)
        save(fig, out / "signal.png")

    def p_stat():
        f = m.statistical_features(seg)
        pd.DataFrame({"feature": list(f), "value": list(f.values())}).to_csv(out / "statistical.csv", index=False)
        stat_rows.append(f)
        mean, std, rms = f["T2_mean_amplitude"], f["T7_std"], f["T3_rms"]

        def sig_fig(lines, title, fname, band=None, extra=None, notes=()):
            """สัญญาณของ window + เส้นค่าสถิติ (legend อยู่ใต้กราฟ)"""
            fig, ax = plt.subplots(figsize=(14, 4.6))
            ax.plot(tseg, seg, lw=0.4, color="0.6")
            if band is not None:
                yb, ylo, yhi, lab = band
                ax.plot(tseg, yb, color="tab:orange", lw=1.3, label=lab)
                ax.fill_between(tseg, ylo, yhi, color="tab:orange", alpha=0.15)
            for yv, c, ls, lab in lines:
                ax.axhline(yv, color=c, ls=ls, lw=1.2, label=lab)
            for txt in notes:
                ax.plot([], [], " ", label=txt)
            if extra:
                extra(ax)
            ax.set(title=f"{tag}: {title}", xlabel="Time (s)", ylabel="Value")
            ax.grid(alpha=0.3)
            fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=9, frameon=False)
            fig.tight_layout(rect=(0, 0.12, 1, 1))
            fig.savefig(out / fname, dpi=120)
            plt.close(fig)

        # S1a: ระดับและการกระจายรอบค่าเฉลี่ย (5 ค่า)
        i = np.arange(len(seg))
        b1, b0 = np.polyfit(i, seg, 1)
        trend = b1 * i + b0
        se = f["T8_standard_error"]
        sig_fig([(mean, "tab:blue", "-", f"Mean amplitude = {mean:.4g}"),
                 (mean + std, "tab:green", "--", f"Mean ± STD  (STD = {std:.4g})"),
                 (mean - std, "tab:green", "--", None),
                 (rms, "tab:purple", "-.", f"RMS amplitude = {rms:.4g}")],
                "Mean, STD, Variance, RMS, Standard error", "S1a_level_spread.png",
                band=(trend, trend - se, trend + se, f"Regression line ± Standard error  (SE = {se:.4g})"),
                notes=[f"Variance = STD² = {f['T6_variance']:.4g}"])

        # S1b: ค่าสุดขั้วของสัญญาณ (4 ค่า)
        mx, mn = seg.max(), seg.min()
        mid = (mx + mn) / 2

        def arrows(ax):
            x_r = tseg[-1] + (tseg[-1] - tseg[0]) * 0.02
            x_r2 = tseg[-1] + (tseg[-1] - tseg[0]) * 0.06
            ax.annotate("", (x_r, mx), (x_r, mn), arrowprops=dict(arrowstyle="<->", color="tab:red", lw=1.4))
            ax.annotate("", (x_r2, mx), (x_r2, mid), arrowprops=dict(arrowstyle="<->", color="tab:orange", lw=1.4))
            ax.text(x_r, mid, " P2P", color="tab:red", fontsize=8, va="center", ha="right", rotation=90)
            ax.text(x_r2, (mx + mid) / 2, " Peak", color="tab:orange", fontsize=8, va="center", ha="left")
            ax.set_xlim(tseg[0], tseg[-1] + (tseg[-1] - tseg[0]) * 0.1)

        sig_fig([(mx, "tab:red", "-", f"Max = {mx:.4g}"),
                 (mn, "tab:red", "-", f"Min = {mn:.4g}"),
                 (mid, "tab:orange", ":", f"(Max + Min) / 2 = {mid:.4g}"),
                 (f["T26_hist_lower_bound"], "k", "--", f"Histogram LB / UB = {f['T26_hist_lower_bound']:.4g} / "
                                                         f"{f['T27_hist_upper_bound']:.4g}"),
                 (f["T27_hist_upper_bound"], "k", "--", None)],
                "Peak amplitude, Peak-to-peak, Histogram lower / upper bound", "S1b_extremes.png",
                extra=arrows,
                notes=[f"Peak-to-peak = Max − Min = {f['T4_peak_to_peak']:.4g}",
                       f"Peak amplitude = (Max − Min) / 2 = {f['T1_peak_amplitude']:.4g}"])

        # S1c: รูปร่างการกระจาย (4 ค่า)
        fig, ax = plt.subplots(figsize=(10, 4.8))
        cnt, edges, _ = ax.hist(seg, bins=m.ENT_BINS, color="tab:purple", alpha=0.6, label=f"Histogram ({m.ENT_BINS} bins)")
        xx = np.linspace(edges[0], edges[-1], 300)
        bw = edges[1] - edges[0]
        ax.plot(xx, len(seg) * bw * np.exp(-0.5 * ((xx - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi)),
                color="k", lw=1, ls="--", label="Normal distribution (same mean, STD)")
        ax.axvline(mean, color="tab:blue", lw=1.2, label="Mean")
        ax.plot([], [], " ", label=f"Skewness = {f['T17_skewness']:.3g}   (normal = 0)")
        ax.plot([], [], " ", label=f"Kurtosis = {f['T18_kurtosis']:.3g}   (normal = 3)")
        ax.plot([], [], " ", label=f"Entropy = {f['T28_entropy']:.3g}   (max = ln {m.ENT_BINS} = {np.log(m.ENT_BINS):.3g})")
        ax.set(title=f"{tag}: Histogram, Skewness, Kurtosis, Entropy", xlabel="Value", ylabel="Count")
        ax.legend(fontsize=9, loc="upper right")
        ax.grid(alpha=0.3)
        save(fig, out / "S1c_distribution.png")

        # S2: ค่าที่ได้จากการนับ (แสดงบนช่วงขยาย เพราะจุดเล็กเกินจะเห็นทั้ง window)
        k = min(ZOOM_POINTS, len(seg))
        xs, ts = seg[:k], tseg[:k]
        d = np.diff(xs)
        tau_wa = m.WAMP_P * (std if m.THRESHOLD_MODE == "std" else 1.0)
        tau_ssc = m.SSC_P * (std if m.THRESHOLD_MODE == "std" else 1.0)
        zc = np.flatnonzero(((xs[1:] > 0) & (xs[:-1] < 0)) | ((xs[1:] < 0) & (xs[:-1] > 0))) + 1
        ssc = np.flatnonzero((xs[1:-1] - xs[:-2]) * (xs[1:-1] - xs[2:]) >= tau_ssc) + 1
        wa = np.flatnonzero(np.abs(d) >= tau_wa) + 1
        fig, ax = plt.subplots(figsize=(14, 4.4))
        ax.plot(ts, xs, lw=0.8, color="0.4", label=f"signal (Wavelength = {f['T10_wavelength']:.4g} over the whole window)")
        ax.axhline(0, color="k", lw=0.6)
        ax.plot(ts[zc], xs[zc], "o", ms=5, mfc="none", color="tab:blue", label=f"Zero crossing (window: {f['T9_zero_crossing']:.0f})")
        ax.plot(ts[ssc], xs[ssc], ".", ms=4, color="tab:red", label=f"Slope sign change, τ = {tau_ssc:g} (window: {f['T12_slope_sign_change']:.0f})")
        ax.plot(ts[wa], xs[wa], "x", ms=5, color="tab:green", label=f"Willison amplitude, τ = {tau_wa:g} (window: {f['T11_willison_amplitude']:.0f})")
        ax.set(title=f"{tag}: Statistical functions - counting features (first {k} points)", xlabel="Time (s)")
        ax.legend(fontsize=8, loc="upper right", framealpha=0.85)
        ax.grid(alpha=0.3)
        save(fig, out / "S2_counting.png")

        # S3: ค่าไร้หน่วย (factor และ moment) -> คนละสเกลกับแอมพลิจูด จึงแยกเป็นกราฟแท่ง
        fac = {"Crest": f["T5_crest_factor"], "Impulse": f["T13_impulse_factor"], "Margin": f["T14_margin_factor"],
               "Shape": f["T15_shape_factor"], "Clearance": f["T16_clearance_factor"]}
        mom = {"Skewness": f["T17_skewness"], "Kurtosis": f["T18_kurtosis"], "HOM5": f["T19_hom5"], "HOM6": f["T20_hom6"],
               "HOM7": f["T21_hom7"], "HOM8": f["T22_hom8"], "HOM9": f["T23_hom9"], "CU3": f["T24_cumulant_cu3"],
               "CU4": f["T25_cumulant_cu4"]}
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1, 1.6]})
        for ax, dct, ttl in [(a1, fac, "Waveform factors"), (a2, mom, "Moments and cumulants (symlog scale)")]:
            bars = ax.bar(list(dct), list(dct.values()), color="tab:blue" if ax is a1 else "tab:purple")
            for bb, val in zip(bars, dct.values()):
                ax.annotate(f"{val:.3g}", (bb.get_x() + bb.get_width() / 2, val), ha="center",
                            va="bottom" if val >= 0 else "top", fontsize=8)
            ax.set_title(ttl)
            ax.grid(alpha=0.3, axis="y")
            ax.tick_params(axis="x", labelsize=8)
        a1.axhline(np.sqrt(2), color="k", lw=0.8, ls="--", label="sine wave crest = 1.414")
        a1.legend(fontsize=8)
        a2.set_yscale("symlog", linthresh=1)
        a2.axhline(0, color="k", lw=0.6)
        fig.suptitle(f"{tag}: Statistical functions - dimensionless values")
        save(fig, out / "S3_factors_moments.png")

        # ตาราง: แยกเป็นรูปของตัวเอง
        cells = [[k_.split("_", 1)[0], k_.split("_", 1)[1].replace("_", " "), f"{v_:.6g}"] for k_, v_ in f.items()]
        fig, ax = plt.subplots(figsize=(6.5, 0.3 * len(cells) + 1))
        ax.axis("off")
        tb = ax.table(cellText=cells, colLabels=["ID", "Function", "Value"], cellLoc="left",
                      colWidths=[0.14, 0.56, 0.30], bbox=[0, 0, 1, 1])
        tb.auto_set_font_size(False)
        tb.set_fontsize(9)
        for (r, _), cell in tb.get_celld().items():
            cell.set_edgecolor("#cccccc")
            if r == 0:
                cell.set_text_props(weight="bold", color="white")
                cell.set_facecolor("#333333")
            elif r % 2 == 0:
                cell.set_facecolor("#f5f5f5")
        ax.set_title(f"{tag}: Statistical functions", fontsize=10)
        save(fig, out / "S4_table.png")

    def p_tsa():
        T, src = tsa_period(seg, fs, rpm)
        if T is None:
            return src
        R, L = int(len(x) // T), int(round(T))
        if R < m.TSA_MIN_REVS or L < 8:
            return f"คาบ {T / fs:.4g} s ได้แค่ {R} รอบ (ต้อง ≥ {m.TSA_MIN_REVS}) หรือ < 8 จุดต่อรอบ"
        pos = np.arange(R)[:, None] * T + np.arange(L)[None, :] * T / L
        sync = np.interp(pos.ravel(), np.arange(len(x)), x).reshape(R, L)
        tsa = sync.mean(axis=0)
        ph = np.arange(L) / L * 360
        f = m.tsa_features(seg, fs, 60 * fs / T, {"res_var": [], "res_var0": None})
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.6))
        for r in sync[: min(R, 30)]:
            a1.plot(ph, r, lw=0.3, color="0.75")
        a1.plot(ph, tsa, lw=1.3, color="tab:blue", label="TSA")
        a1.set(title=f"Synchronised periods (gray) and TSA ({R} periods)", xlabel="Phase in one period (deg)")
        a1.legend(fontsize=8)
        a2.plot(ph, (sync - tsa)[0], lw=0.6, color="tab:red", label="RES (period 1)")
        a2.set(title=f"Residual | NA4 = {f['TSA2_res_na4']:.2f}, FM4 = {f['TSA4_difs_fm4']:.2f}",
               xlabel="Phase in one period (deg)")
        a2.legend(fontsize=8)
        for a in (a1, a2):
            a.grid(alpha=0.3)
        fig.suptitle(f"{tag}: Time synchronous averaging ({src})")
        save(fig, out / "A1_tsa.png")

    def p_ar():
        a, s2 = m._yule_walker(z, m.AR_ORDER)
        tt = np.arange(m.AR_ORDER, len(z))
        pred = m._lags(z, tt, m.AR_ORDER) @ a
        k = min(ZOOM_POINTS, len(tt))
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [3, 1]})
        a1.plot(tt[:k], z[tt[:k]], lw=0.8, color="0.3", label="actual")
        a1.plot(tt[:k], pred[:k], lw=0.8, color="tab:red", label="AR prediction")
        a1.set(title=f"Actual vs one-step prediction (noise ratio = {s2:.3f})", xlabel="Sample")
        a1.legend(fontsize=8)
        a2.bar([f"a{i + 1}" for i in range(len(a))], a)
        a2.set(title="AR coefficients")
        for ax in (a1, a2):
            ax.grid(alpha=0.3)
        fig.suptitle(f"{tag}: Time series regressive model AR({m.AR_ORDER})")
        save(fig, out / "A2_time_series.png")

    def p_demod():
        env = np.abs(hilbert(x))
        k = min(ZOOM_POINTS, len(x))
        fig, ax = plt.subplots(figsize=(10, 3.6))
        ax.plot(np.arange(k) / fs, x[:k], lw=0.6, color="0.4", label="signal")
        ax.plot(np.arange(k) / fs, env[:k], lw=1.1, color="tab:red", label="envelope")
        ax.set(title=f"{tag}: Demodulation | AM index = {env.std() / env.mean():.3f}", xlabel="Time in window (s)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        save(fig, out / "A3_demodulation.png")

    def p_prony():
        sp = x[: m.PRONY_N]
        p = m.PRONY_ORDER
        tp = np.arange(p, len(sp))
        lp = np.linalg.lstsq(m._lags(sp, tp, p), sp[tp], rcond=None)[0]
        roots = np.roots(np.r_[1.0, -lp])
        V = roots[None, :] ** np.arange(len(sp))[:, None]
        h = np.linalg.lstsq(V, sp.astype(complex), rcond=None)[0]
        fit = (V @ h).real
        err = ((sp - fit) ** 2).mean() / (sp ** 2).mean()
        fig, ax = plt.subplots(figsize=(10, 3.6))
        ax.plot(sp, lw=0.6, color="0.4", label="signal")
        ax.plot(fit, lw=0.9, color="tab:green", label="Prony fit")
        ax.set(title=f"{tag}: Prony model ({p} modes, first {len(sp)} points) | fit error = {err:.3f}", xlabel="Sample")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        save(fig, out / "A4_prony.png")

    def p_phase():
        zs = z[: m.SP_N]
        tau = m.EMB_TAU or m._auto_tau(zs)
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot(zs[:-tau], zs[tau:], lw=0.3, color="tab:purple")
        ax.set(title=f"{tag}: phase space (tau = {tau})\nLLE = {f_sp['SP1_lyapunov_exponent']:.3g}, "
                     f"CD = {f_sp['SP2_correlation_dimension']:.2f}", xlabel="x(t)", ylabel="x(t + tau)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)
        save(fig, out / "A5_stochastic.png")

    def p_thr():
        if m.pywt is None:
            return "ไม่พบ PyWavelets"
        levels = m.pywt.wavedec(z, m.WP_WAVELET, level=m.TH_LEVEL)[1:]
        fig, ax = plt.subplots(figsize=(10, 3.6))
        x0 = 0
        for dj in levels:
            sj = np.median(np.abs(dj - np.median(dj))) / 0.6745
            thr = sj * np.sqrt(2 * np.log(len(dj)))
            xs = np.arange(x0, x0 + len(dj))
            big = np.abs(dj) > thr
            ax.plot(xs, dj, lw=0.3, color="0.6")
            ax.plot(xs[big], dj[big], ".", ms=3, color="tab:red")
            ax.hlines([thr, -thr], x0, x0 + len(dj), colors="tab:blue", lw=0.9)
            x0 += len(dj)
        ax.set(title=f"{tag}: thresholding (wavelet {m.WP_WAVELET}, level {m.TH_LEVEL}) | "
                     f"above threshold = {f_sp['SP5_threshold_coeff_fraction']:.1%}",
               xlabel="Detail coefficients (coarse → fine)")
        ax.grid(alpha=0.3)
        save(fig, out / "A6_thresholding.png")

    saved, notes = [], []
    for name, func in [("signal", p_signal), ("S1–S4", p_stat), ("A1", p_tsa), ("A2", p_ar), ("A3", p_demod),
                       ("A4", p_prony), ("A5", p_phase), ("A6", p_thr)]:
        try:
            msg = func()
        except Exception as e:                       # กราฟใดกราฟหนึ่งพัง ไม่ให้หยุดทั้งโปรแกรม
            plt.close("all")
            msg = f"error: {type(e).__name__}"
        if msg:
            notes.append(f"{name}: {msg}")
        else:
            saved.append(name)
    return saved, notes


# ---------------- Statistical functions ข้าม window ----------------
def plot_stat_by_window(st: pd.DataFrame, stem: str, root: Path):
    st.to_csv(root / "statistical_by_window.csv")
    cols = list(st.columns)
    nc = 5
    nr = int(np.ceil(len(cols) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.1 * nr + 0.8), squeeze=False)
    xs = np.arange(len(st))
    for ax, c in zip(axes.ravel(), cols):
        ax.plot(xs, st[c].to_numpy(dtype=float), "o-", ms=3, lw=1)
        ax.set_title(c.replace("_", " ", 1).replace("_", " "), fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_xticks(xs if len(xs) <= 12 else xs[:: max(1, len(xs) // 10)])
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(cols):]:
        ax.axis("off")
    fig.suptitle(f"{stem}: Statistical functions by window (x = window number)")
    save(fig, root / "S0_statistical_by_window.png")


# ---------------- แบ่ง window และสร้าง folder ----------------
def plot_advanced(df: pd.DataFrame, stem: str, m):
    t = df["time"].to_numpy()
    v = df["value"].to_numpy(dtype=float)
    fs = 1 / np.median(np.diff(t))
    n_points = len(v)
    size = int(n_points * m.WINDOW_FRACTION) if m.WINDOW_FRACTION else m.WINDOW_POINTS
    starts = m.window_starts(n_points, size, m.OVERLAP)
    rpm = m.read_rpm(stem, stem.split("_")[-1])
    idx = list(range(len(starts))) if WINDOWS is None else [w for w in WINDOWS if w < len(starts)]

    root = PICT_DIR / stem
    root.mkdir(parents=True, exist_ok=True)
    width = max(2, len(str(len(starts) - 1)))
    print(f"\nwindow = {size:,} จุด ({size / fs:.2f} s) -> {len(starts)} windows, สร้าง folder {len(idx)} window")
    if not (rpm and not np.isnan(rpm)):
        print("ไม่มี rpm -> TSA ใช้ " + (f"TSA_PERIOD_S = {TSA_PERIOD_S} s" if TSA_PERIOD_S
                                        else "คาบที่ประมาณจาก autocorrelation ของแต่ละ window"))

    # A0: การแบ่ง window
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(t, v, lw=0.4, color="0.4")
    top = np.nanmax(v)
    for w, s0 in enumerate(starts):
        e0 = min(s0 + size, n_points) - 1
        ax.axvspan(t[s0], t[e0], color="tab:orange" if w % 2 == 0 else "tab:green", alpha=0.25, lw=0)
        ax.axvline(t[s0], color="k", lw=0.6, ls="--")
        if len(starts) <= 40:
            ax.text((t[s0] + t[e0]) / 2, top, f"W{w:0{width}d}", fontsize=8, ha="center", va="bottom")
    ax.axvline(t[min(starts[-1] + size, n_points) - 1], color="k", lw=0.6, ls="--")
    ax.set(title=f"{stem}: {len(starts)} windows x {size:,} points", xlabel="Time (s)", ylabel=stem.split("_")[-1])
    ax.grid(alpha=0.3, axis="y")
    save(fig, root / "A0_windows.png")

    rows, stats = [], []
    for w in idx:
        s0, e0 = starts[w], starts[w] + size
        seg_raw = v[s0:e0]
        name = f"W{w:0{width}d}"
        out = root / name
        out.mkdir(exist_ok=True)
        wdf = pd.DataFrame({"time": t[s0:e0], "value": seg_raw})
        if "datetime" in df.columns:
            wdf["datetime"] = df["datetime"].iloc[s0:e0].to_numpy()
        wdf.to_csv(out / "data.csv", index=False)

        ok = ~np.isnan(seg_raw)
        seg, tseg = seg_raw[ok], t[s0:e0][ok]
        row = {"window": name, "start_idx": int(s0), "t_start": t[s0], "t_end": t[e0 - 1],
               "n_points": len(seg_raw), "missing": int((~ok).sum())}
        if len(seg) > 10 and seg.std() > 0 and (~ok).mean() <= m.MAX_MISSING:
            with np.errstate(all="ignore"):
                srow = []
                saved, notes = plot_window(seg, tseg, fs, rpm, m, out, f"{stem} {name}", srow)
                if srow:
                    stats.append({"window": name, **srow[0]})
            row.update({"mean": seg.mean(), "std": seg.std(), "plots": ", ".join(saved),
                        "notes": " | ".join(notes)})
        else:
            row["plots"] = "ข้าม (ค่าหายเกินหรือค่าคงที่)"
        rows.append(row)
        print(f"  {name}: {row['plots']}" + (f"   [{row['notes']}]" if row.get("notes") else ""))
    pd.DataFrame(rows).to_csv(root / "windows_summary.csv", index=False)
    if stats:
        plot_stat_by_window(pd.DataFrame(stats).set_index("window"), stem, root)
    print(f"folder: {root}")


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else RAW_FILE
    if not name.endswith(".csv"):
        name += ".csv"
    raw_file = RAW_DIR / name
    if not raw_file.exists():
        have = ", ".join(sorted(p.stem for p in RAW_DIR.glob("*.csv") if not p.stem.endswith("_info")))
        raise FileNotFoundError(f"ไม่พบ {raw_file}\nไฟล์ที่มีใน raw: {have or '-'}")

    df = pd.read_csv(raw_file)
    fig = plot_raw(df, raw_file.stem)
    if PLOT_ADVANCED:
        plot_advanced(df, raw_file.stem, load_02())
    if SHOW and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
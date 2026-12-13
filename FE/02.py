"""
02.py - แบ่ง window และสกัด feature แยกตาม domain และกลุ่มฟีเจอร์

Input : ไฟล์เดียวจาก FE/output/raw/ (จาก 01.py) เช่น 97_DE.csv, 294_BA.csv  คอลัมน์ time, value
        เลือกที่ RAW_FILE ด้านล่าง หรือระบุตอนรัน:  python 02.py 294_DE.csv
Output: FE/output/features/<ชื่อไฟล์>_time_features.csv             Time domain
        FE/output/features/<ชื่อไฟล์>_frequency_features.csv        Frequency domain
        FE/output/features/<ชื่อไฟล์>_time_frequency_features.csv   Time-frequency domain
        FE/output/features/<ชื่อไฟล์>_all_features.csv              ทุก domain รวมกัน
        FE/output/features/<ชื่อไฟล์>_feature_groups.csv            feature -> domain -> กลุ่ม
        1 แถว = 1 window, ชื่อคอลัมน์นำหน้าด้วยช่อง เช่น DE_T4_rms, DE_EN2_env_rms
        ใน 03.py และ 04.py ให้ตั้ง STEM = "<ชื่อไฟล์>" เช่น STEM = "97_DE"

รหัส feature: T, F = Sánchez et al. (2024) | TR = Trend | EN = Envelope | CF = Characteristic frequency
              TF = Time-frequency

============================== TIME DOMAIN (118) ==============================
Statistical (94)
  T1 Mean, T2 Variance, T3 STD, T4 RMS, T5 Max, T6 Kurtosis, T7 Skewness,
  T8 Energy operator, T9 Mean abs., T10 SRAV, T11 Shape factor, T12 Impulse factor,
  T13 Crest factor, T14 Clearance factor, T15 CPT1, T16 CPT2, T17 CPT3, T18 MSE,
  T19 LLR, T20 SDIF, T21 FIFTHM, T22 SIXTHM, T23 NM, T24 KTHCM, T25 Pulse index,
  T26 Margin index, T27 MDR, T29 Min, T30 Peak, T31 Peak to peak,
  T32 Hist. lower bound, T33 Hist. upper bound, T34 Latitude factor, T35 NNNL,
  T36 Waveform indicators, T42 Slope sign change, T43 Zero crossing, T44 Wilson amplitude,
  T45 MYOP, T47 Log detector, T49 Energy, T50 Integrated signal, T51 MMAV1, T52 MMAV2,
  T55 RSSQ, T56 WSSRA, T57 Log RMS, T58 CVS, T61 V-ORDER 3, T64 TM, T65 ACF, T66 ADF,
  T67 NROT, T70 MSBP, T71 NRZDIN, T72 Rpm, T73 Rvm, T75 NPP, T76 Sm, T77 PC, T78 PSF,
  T80 Rp, T81 SFP, T84 Mean of inflection points, T85 NRZISO, T87 AGGA, T88 C3, T89 CAM,
  T90 CBM, T91 FLOM, T92 FLOMIN, T93 HD, T94 HDMAX, T95 HDMIN, T96 LSD, T97 LLOM,
  T98 LLOMIN, T99 LSAM, T100 LSBM, T102 PRDAD, T103 PRVAV, T104 RC, T105 RBRS,
  T106 SORDP, T107 SORV, T108 Factor B, T109 Talaf, T110 Thikat, T111 Siana,
  T112 Inthar, T116 SSI, T117 LAT, T122 INDI, T123 Factor A
Entropy (5)
  T37 Shannon entropy, T38 Log energy entropy, T39 Threshold entropy, T40 Sure entropy,
  T41 Norm entropy
Trend / Rate of change (19)
  T28 DVARV, T46 Wavelength, T48 MA, T59 AAC, T62 MFL, T63 DASDV, T68 SOP,
  T69 meanWavelength, T79 RLP, T82 SlopeRMS, T83 SMR, T86 WF, T101 MSDC,
  TR1 Linear slope, TR2 Trend R2, TR3 Max rate of rise, TR4 Max rate of fall,
  TR5 Half-window mean change, TR6 Half-window RMS change

============================ FREQUENCY DOMAIN (54) ============================
Frequency (36)
  F1 Mean frequency, F2 Variance, F3 Skewness, F4 Kurtosis, F5 Central frequency,
  F6 STDF, F7 RMSF, F8 CP1, F9 CP2, F10 CP3, F11 CP4, F12 CP5, F13 Spectral centroid,
  F14 Spectral spread, F15 Spectral entropy, F16 Total power, F17 Median frequency,
  F18 Peak frequency, F19 First spectral moment, F20 Second spectral moment,
  F21 Third spectral moment, F22 Fourth spectral moment, F23 VCF,
  F24 Frequency deformation, F25 Frequency ratio, F31 Frequency centre, F32 MSF,
  F33 RMSF, F34 Grand mean, F35 STDA, F36 C factor, F37 D factor, F38 E factor,
  F39 G factor, F44 SNR, F45 Spectral rolloff
Envelope (8)
  EN1 Envelope mean, EN2 Envelope RMS, EN3 Envelope STD, EN4 Envelope kurtosis,
  EN5 Envelope crest factor, EN6 Envelope spectrum peak frequency,
  EN7 Envelope spectrum peak amplitude, EN8 Envelope spectral centroid
Characteristic frequency (10)   ต้องมี rpm (อ่านจาก raw/<ไฟล์>_info.csv ของ 01.py)
  CF1 1X amplitude, CF2 2X amplitude, CF3 3X amplitude, CF4 BPFO amplitude,
  CF5 BPFI amplitude, CF6 BSF amplitude, CF7 FTF amplitude, CF8 BPFO harmonics (1-3X),
  CF9 BPFI harmonics (1-3X), CF10 BSF harmonics (1-3X)

========================= TIME-FREQUENCY DOMAIN (12) ==========================
Time-frequency (12)
  TF1-TF8 Wavelet packet energy ratio (level 3, band 1-8), TF9 Wavelet energy entropy,
  TF10 STFT spectral flux, TF11 STFT centroid variation, TF12 STFT energy variation
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt, stft

try:
    import pywt                                    # pip install PyWavelets
except ImportError:
    pywt = None

# ---------------- ตั้งค่า ----------------
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "output" / "raw"
RAW_FILE = "294_BA.csv"    # เลือก 1 ไฟล์ใน output/raw เช่น "97_DE.csv", "97_FE.csv", "294_BA.csv"
OUT_DIR = BASE_DIR / "output" / "features"
OUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_FRACTION = 0.10  # ขนาด window = 10% ของความยาวสัญญาณ -> ได้ 10 windows (เมื่อ OVERLAP = 0)
                        # ตั้งเป็น None ถ้าต้องการใช้จำนวนจุดคงที่จาก WINDOW_POINTS แทน
WINDOW_POINTS = 2048    # ใช้เมื่อ WINDOW_FRACTION = None (2048 จุด ที่ 12 kHz ≈ 0.17 s)
OVERLAP = 0.0           # 0 = ไม่ซ้อนทับ (ลดปัญหา data leakage ตอนแบ่ง train/test)
MAX_MISSING = 0.2       # ข้าม window ที่มีค่าหายเกินสัดส่วนนี้

# ---- พารามิเตอร์ของ feature ----
THRESHOLD_MODE = "absolute"   # "absolute" = ใช้ค่า p ตามบทความตรง ๆ (หน่วยเดียวกับสัญญาณ เช่น g)
                              # "std"      = ใช้ p × STD ของ window (ปรับตามขนาดสัญญาณ)
WAMP_P = 0.2            # T44 Wilson amplitude (บทความ p = 0.2)
MYOP_P = 0.2            # T45 MYOP (บทความ p = 0.2)
SSC_P = 0.0             # T42 Slope sign change (บทความไม่ระบุค่า p)
ENT_P = 0.2             # T39 Threshold entropy, T40 Sure entropy (บทความ p = 0.2)
NORM_P = 0.2            # T41 Norm entropy (บทความ p = 0.2)
TM_M = 3                # T64 Higher order temporal moment (บทความ m = 3)
NROT_RATIO = 0.7        # T67 High spot count (บทความ 70% ของค่าสูงสุด)
# ---- พารามิเตอร์ที่บทความไม่ระบุ (ใช้ค่าเริ่มต้นแบบ tsfresh) ----
AGGA_LAG = 1            # T87 lag ของ autocorrelation
C3_LAG = 1              # T88 lag ของ C3
LSD_R = 0.25            # T96 Large standard deviation: STD > r·(max − min)
RBRS_R = 1.0            # T105 Ratio beyond r sigma
RC_LB, RC_UB = -1.0, 1.0  # T104 Range count: นับจุดที่ lb ≤ y < ub
ROLLOFF = 0.85          # F45 Spectral rolloff (บทความใช้ 0.85)

# ---- Envelope ----
ENV_BAND = None         # ช่วงความถี่ก่อนทำ envelope เช่น (2000, 5000) Hz, None = ไม่กรอง
ENV_FMAX = 500          # Hz ดู envelope spectrum ไม่เกินความถี่นี้ (EN6–EN8)

# ---- Characteristic frequency ----
RPM_DEFAULT = None      # ใช้เมื่อไม่พบ rpm ใน raw/<ไฟล์>_info.csv
CF_TOL = 0.02           # ค้นหายอดในช่วง ±2% ของความถี่เป้าหมาย (อย่างน้อย ±2 เส้นสเปกตรัม)
# ตัวคูณของความถี่หมุน (fr = rpm/60) จากตาราง bearing ของ CWRU
BEARINGS = {
    "DE": {"BPFO": 3.5848, "BPFI": 5.4152, "BSF": 4.7135, "FTF": 0.39828},  # SKF 6205-2RS JEM
    "FE": {"BPFO": 3.0530, "BPFI": 4.9469, "BSF": 3.9874, "FTF": 0.3817},   # SKF 6203-2RS JEM
}
BEARING_FOR_CH = {"BA": "DE"}   # ช่องที่ไม่มี bearing ของตัวเอง ใช้ค่าของ bearing ที่ใกล้ที่สุด

# ---- Time-frequency ----
WP_WAVELET = "db4"      # wavelet ของ wavelet packet (TF1–TF9)
WP_LEVEL = 3            # ระดับ -> 2^3 = 8 ย่านความถี่
STFT_NPERSEG = 256      # ความยาวช่วงย่อยของ STFT (TF10–TF12)


# ---------------- Windowing ----------------
def window_starts(n_points: int, size: int, overlap: float) -> np.ndarray:
    if not 0 <= overlap < 1:
        raise ValueError("OVERLAP ต้องอยู่ในช่วง 0 ถึง < 1")
    if n_points < size:
        raise ValueError(f"ข้อมูลมี {n_points} จุด น้อยกว่าขนาด window = {size}")
    step = max(1, int(size * (1 - overlap)))
    return np.arange(0, n_points - size + 1, step)


# ---------------- Time-domain features ----------------
def time_features(x: np.ndarray) -> dict:
    x = x[~np.isnan(x)]
    n = len(x)
    d = np.diff(x)                             # y(i+1) - y(i)

    # ---- ค่าพื้นฐานที่ใช้ซ้ำ ----
    T1 = x.mean()
    c = x - T1
    T2 = (c ** 2).mean()                       # population variance (ddof=0)
    T3 = np.sqrt(T2)
    T4 = np.sqrt((x ** 2).mean())
    T5, T29 = x.max(), x.min()
    T9 = np.abs(x).mean()
    T10 = np.sqrt(np.abs(x)).mean() ** 2
    T6 = (c ** 4).mean() / T2 ** 2             # ไม่ลบ 3
    T12, T13 = T5 / T9, T5 / T4
    T30 = 0.5 * (T5 - T29)
    T68 = np.abs(d).sum() / (n - 1)
    ax = np.abs(x)
    y2 = x ** 2
    log_y2 = np.log(np.where(y2 > 0, y2, 1.0))           # log(0) = 0 ตาม PDF

    # ---- threshold ----
    scale = T3 if THRESHOLD_MODE == "std" else 1.0
    p_wamp, p_myop, p_ssc, p_ent = WAMP_P * scale, MYOP_P * scale, SSC_P * scale, ENT_P * scale

    # ---- T8: energy operator ของ (y(i+1)^2 - y(i)^2) ----
    eo = x[1:] ** 2 - x[:-1] ** 2
    eo = eo - eo.mean()

    # ---- จุดยอด/หุบของ profile (T70–T86) [ตีความ]: local max เหนือ mean / local min ใต้ mean ----
    is_pk = (x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:])
    is_vl = (x[1:-1] < x[:-2]) & (x[1:-1] <= x[2:])
    pk_idx = np.where(is_pk)[0] + 1
    rp = c[pk_idx][c[pk_idx] > 0]                          # ความสูงยอดจาก mean line
    rv = c[np.where(is_vl)[0] + 1]
    rv = rv[rv < 0]                                        # ความลึกหุบ (ค่าลบ)
    m = min(len(rp), len(rv))
    up = np.where((c[:-1] < 0) & (c[1:] >= 0))[0]           # จุดตัด mean line ขาขึ้น
    T76 = np.diff(up).mean() if len(up) > 1 else np.nan    # Sm (หน่วย: จำนวนจุด)
    d2 = np.diff(x, 2)

    # ---- ค่าซ้ำ (T93–T107) ----
    vals, counts = np.unique(x, return_counts=True)
    rep_vals = vals[counts > 1]
    is_rep = np.isin(x, rep_vals)

    # ---- longest strike ----
    def _longest(mask):                                    # ความยาวช่วงต่อเนื่องที่ยาวที่สุดของ True
        if not mask.any():
            return 0
        m_ = np.concatenate(([0], mask.astype(int), [0]))
        e_ = np.flatnonzero(np.diff(m_))
        return int((e_[1::2] - e_[::2]).max())

    lag = AGGA_LAG
    lag3 = C3_LAG
    f = {
        "T1_mean": T1,
        "T2_variance": T2,
        "T3_std": T3,
        "T4_rms": T4,
        "T5_max": T5,
        "T6_kurtosis": T6,
        "T7_skewness": (c ** 3).mean() / T2 ** 1.5,     # [ตีความ] PDF พิมพ์ N·Σ(...)³/T3³ ใช้ (1/N) ตามนิยามมาตรฐาน
        "T8_energy_operator": n ** 2 * (eo ** 4).sum() / ((eo ** 2).sum() ** 2),
        "T9_mean_abs": T9,
        "T10_srav": T10,
        "T11_shape_factor": T4 / T9,
        "T12_impulse_factor": T12,
        "T13_crest_factor": T13,
        "T14_clearance_factor": T5 / y2.mean(),
        "T15_cpt1": np.log(ax + 1).sum() / (n * np.log(T3 + 1)),
        "T16_cpt2": np.exp(x).sum() / (n * np.exp(T3)),
        "T17_cpt3": np.sqrt(ax).sum() / (n * T2),
        "T18_mse": (c ** 2).mean(),
        "T19_llr": np.log(ax + 1).sum() / np.log(T3),
        "T20_sdif": T3 / T9,
        "T21_fifthm": (c ** 5).sum(),
        "T22_sixthm": (c ** 6).sum(),
        "T23_nm": (c ** 5).mean() / np.sqrt(T2 ** 5),
        "T24_kthcm": (c ** 3).mean(),                    # k = 3
        "T25_pulse_index": T5 / T1,
        "T26_margin_index": T5 / T10,
        "T27_mdr": T1 / T3,
        "T28_dvarv": (d ** 2).sum() / (n - 2),
        "T29_min": T29,
        "T30_peak": T30,
        "T31_peak_to_peak": T5 - T29,
        "T32_hist_lower_bound": T29 - 0.5 * (T5 - T29) / (n - 1),
        "T33_hist_upper_bound": T5 + 0.5 * (T5 - T29) / (n - 1),
        "T34_latitude_factor": ax.max() / T10,
        "T35_nnnl": np.log(T3 / T4),
        "T36_waveform_indicator": T4 / T1,
        "T37_shannon_entropy": -(y2 * log_y2).sum(),
        "T38_log_energy_entropy": log_y2.sum(),
        "T39_threshold_entropy": int((ax > p_ent).sum()),
        # [ตีความ] PDF พิมพ์ไม่ครบ ("+ ......") ใช้นิยาม SURE entropy มาตรฐาน
        "T40_sure_entropy": n - int((ax <= p_ent).sum()) + np.minimum(y2, p_ent ** 2).sum(),
        "T41_norm_entropy": (ax ** NORM_P).sum(),
        "T42_slope_sign_change": int(((x[1:-1] - x[:-2]) * (x[1:-1] - x[2:]) >= p_ssc).sum()),
        "T43_zero_crossing": float(np.where(x[:-1] * x[1:] < 0, 1.0,
                                            np.where(x[:-1] * x[1:] == 0, 0.5, 0.0)).sum()),
        "T44_wilson_amplitude": int((np.abs(d) >= p_wamp).sum()),
        "T45_myop": float((x >= p_myop).mean()),
        "T46_wavelength": np.abs(d).sum(),
        # [ตีความ] PDF พิมพ์ exp(1/N)·Σlog|y| ใช้ exp(mean log|y|) ตามนิยามมาตรฐาน (ไม่นับจุดที่ y = 0)
        "T47_log_detector": np.exp(np.log(ax[ax > 0]).mean()),
        "T48_ma": (x[:-1] - x[1:]).sum(),
        "T49_energy": y2.sum(),
        "T50_integrated_signal": ax.sum(),
        "T51_mmav1": (np.where((np.arange(1, n + 1) >= 0.25 * n) & (np.arange(1, n + 1) <= 0.75 * n),
                               1.0, 0.5) * ax).mean(),
        "T52_mmav2": (np.select([np.arange(1, n + 1) < 0.25 * n, np.arange(1, n + 1) > 0.75 * n],
                                [4 * np.arange(1, n + 1) / n, 4 * (np.arange(1, n + 1) - n) / n],
                                1.0) * ax).mean(),
        "T55_rssq": np.sqrt(y2.sum()),
        "T56_wssra": np.sqrt(ax).sum() ** 2 / n,
        "T57_log_rms": np.log(T4),
        "T58_cvs": y2.sum() / (n - 1),
        "T59_aac": np.abs(d).sum() / n,
        "T61_v_order3": np.cbrt((x ** 3).mean()),
        "T62_mfl": np.log10(np.sqrt((d ** 2).sum())),
        "T63_dasdv": np.sqrt((d ** 2).sum() / (n - 1)),
        "T64_tm": np.abs((x ** TM_M).mean()),
        "T65_acf": (x[1:] * x[:-1]).sum() / (n - 1),
        "T66_adf": np.sqrt(2 * np.pi * T3) * np.exp((T5 - T29) / (2 * T2)),
        "T67_nrot": float((x > NROT_RATIO * T5).mean()),   # [ตีความ] สัดส่วนจุดที่เกิน 70% ของค่าสูงสุด
        "T68_sop": T68,
        "T69_mean_wavelength": 2 * np.pi * T1 / T68,
        "T70_msbp": np.diff(pk_idx).mean() if len(pk_idx) > 1 else np.nan,   # ระยะห่างเฉลี่ยระหว่างยอด (จุด)
        "T71_nrzdin": (rp[:m] - rv[:m]).sum() / (2 * m) if m else np.nan,
        "T72_rpm": rp.mean() if len(rp) else np.nan,
        "T73_rvm": rv.mean() if len(rv) else np.nan,
        "T75_npp": len(rp),
        "T76_sm": T76,
        "T77_pc": 1 / T76,
        "T78_psf": T29 / T5,
        "T79_rlp": np.sqrt(d ** 2 + 1).sum() / n,
        "T80_rp": ((2 * x[1:-1] - x[:-2] - x[2:]) / n ** 2).sum() / (n - 2),
        "T81_sfp": T1 / T76,
        "T82_slope_rms": np.sqrt(((d - d.mean()) ** 2).sum() / (n - 1)),
        "T83_smr": np.arctan(d).sum() / (n - 1),
        "T84_mean_inflection": int((d2[:-1] * d2[1:] < 0).sum()) / n,   # จุดเปลี่ยนเครื่องหมายของอนุพันธ์อันดับสอง
        "T85_nrziso": (rp[:m] - rv[:m]).sum() / m if m else np.nan,
        "T86_wf": np.sqrt(d ** 2 + 1).sum() / T1,
        "T87_agga": (c[:-lag] * c[lag:]).sum() / ((n - lag) * T2 ** 2),
        "T88_c3": (x[2 * lag3:] ** 2 * x[lag3:-lag3] * x[:-2 * lag3]).sum() / (n - 2 * lag3),
        "T89_cam": int((x > T1).sum()),
        "T90_cbm": int((x < T1).sum()),
        "T91_flom": T5 / n,                              # ตาม PDF (T5/N)
        "T92_flomin": T29 / n,                           # ตาม PDF (T29/N)
        "T93_has_duplicate": int(len(vals) < n),
        "T94_has_duplicate_max": int((x == T5).sum() >= 2),
        "T95_has_duplicate_min": int((x == T29).sum() >= 2),
        "T96_lsd": int(T3 > LSD_R * (T5 - T29)),
        "T97_llom": (n - 1 - np.argmax(x[::-1])) / n,     # ตำแหน่งสุดท้ายของค่าสูงสุด
        "T98_llomin": (n - 1 - np.argmin(x[::-1])) / n,
        "T99_lsam": _longest(x > T1),
        "T100_lsbm": _longest(x < T1),
        "T101_msdc": (0.5 * d2).sum() / n,
        "T102_prdad": is_rep.sum() / n,
        "T103_prvav": len(rep_vals) / len(vals),
        "T104_rc": int(((x >= RC_LB) & (x < RC_UB)).sum()),
        "T105_rbrs": float((np.abs(c) > RBRS_R * T3).mean()),
        "T106_sordp": x[is_rep].sum(),                   # [ตีความ] ผลรวมของทุกจุดที่มีค่าซ้ำ
        "T107_sorv": rep_vals.sum(),                     # [ตีความ] ผลรวมของค่าที่ซ้ำ (นับค่าละครั้ง)
        "T108_ffbb": T6 * T13 / T3,
        "T109_talaf": np.log(T6 + T4),
        "T110_thikat": np.log(T6 ** T13 + T4 ** T30),
        "T111_siana": np.log(T13 ** T6 / T30 ** T4),
        "T112_inthar": np.log(T30 ** T6 / T13 ** T4 * T12),
        "T116_ssi": y2.sum(),
        # [ตีความ] ใช้ค่าสัมบูรณ์ของผลต่างตำแหน่ง เพราะ log ของค่าลบไม่นิยาม
        "T117_lat": np.log10(abs(int(np.argmax(x)) - int(np.argmin(x))) or 1),
        "T122_indi": T4 / T3,
        "T123_ffaa": T5 / (T3 * T2 ** 2),
    }
    return f


# ---------------- Frequency-domain features ----------------
def freq_features(x: np.ndarray, fs: float) -> dict:
    """
    สเปกตรัมจาก FFT ของ window:
      Y = แอมพลิจูดสเปกตรัมด้านเดียว, P = Y^2 (power), f = ความถี่ของแต่ละเส้น (Hz)
    """
    x = x[~np.isnan(x)]
    n = len(x)
    Y = np.abs(np.fft.rfft(x)) * 2 / n
    P = Y ** 2
    f = np.fft.rfftfreq(n, d=1 / fs)
    k = np.arange(len(Y))                     # ลำดับเส้นสเปกตรัม
    K = len(Y)
    sY, sP = Y.sum(), P.sum()

    F1 = Y.mean()
    F2 = ((Y - F1) ** 2).sum() / (K - 1)
    F5 = (f * Y).sum() / sY
    F6 = np.sqrt(((f - F5) ** 2 * Y).sum() / sY)
    F19, F20 = (P * f).sum(), (P * f ** 2).sum()
    F34 = (f * Y).sum() / sY
    F35 = np.sqrt(((f - F34) ** 2 * Y).sum() / K)       # [ตีความ] PDF อ้าง F35 ในสูตรของตัวเอง ใช้ F34 แทน
    F36 = np.sqrt((f ** 2 * Y).sum() / sY)
    F13 = (k * Y).sum() / sY

    # ความถี่ที่พลังงานสะสมถึงสัดส่วนที่กำหนด
    cumP, cumY = np.cumsum(P), np.cumsum(Y)
    f_median = f[np.searchsorted(cumP, 0.5 * sP)]
    f_rolloff = f[np.searchsorted(cumY, ROLLOFF * sY)]

    # F31–F33 คำนวณจากสัญญาณเวลา (นิยามของ Lei et al.)
    d = np.diff(x)
    F31 = (d * x[:-1]).sum() / (2 * np.pi * (x ** 2).sum())   # x'_k = x(k+1) - x_k คูณกับ x_k
    F32 = (d ** 2).sum() / (4 * np.pi ** 2 * (x ** 2).sum())

    half = f.max() / 2                                    # F25: แบ่งย่านต่ำ/สูงที่ครึ่งหนึ่งของความถี่สูงสุด
    return {
        "F1_mean_frequency": F1,
        "F2_variance": F2,
        "F3_skewness": ((Y - F1) ** 3).sum() / (K * F2 ** 1.5),
        "F4_kurtosis": ((Y - F1) ** 4).sum() / (K * F2 ** 2),     # [ตีความ] PDF พิมพ์ K(F2)^4 ใช้ F2² (= STD⁴)
        "F5_central_frequency": F5,
        "F6_stdf": F6,
        "F7_rmsf": np.sqrt((f ** 2 * Y).sum() / sY),
        "F8_cp1": ((f - F5) ** 3 * Y).sum() / (K * F6 ** 3),
        "F9_cp2": F6 / F5,
        "F10_cp3": (np.sqrt(np.abs(f - F5)) * Y).sum() / (K * np.sqrt(F6)),  # [ตีความ] ใส่ |·| ก่อนถอดราก
        "F11_cp4": ((f - F5) ** 3 * Y).sum() / (F6 ** 2 * K),
        "F12_cp5": np.sqrt((f ** 4 * Y).sum() / (f ** 2 * Y).sum()),
        "F13_spectral_centroid": F13,
        "F14_spectral_spread": np.sqrt(((k - F13) ** 2 * Y).sum() / sY),
        "F15_spectral_entropy": float(-(Y / sY * np.log2(Y / sY + 1e-300)).sum()),
        "F16_total_power": sP,
        "F17_median_frequency": f_median,   # [ตีความ] PDF = ½ΣP (= F16/2) ใช้ความถี่ที่พลังงานสะสมถึง 50%
        "F18_peak_frequency": P.max(),                          # max(P) ตาม PDF
        "F19_spectral_moment1": F19,
        "F20_spectral_moment2": F20,
        "F21_spectral_moment3": (P * f ** 3).sum(),
        "F22_spectral_moment4": (P * f ** 4).sum(),
        "F23_vcf": F20 / sP - (F19 / sP) ** 2,
        "F24_frequency_deformation": np.sqrt(F20 / sP) / (F19 / sP),
        "F25_frequency_ratio": P[f <= half].sum() / P[f > half].sum(),
        "F31_frequency_centre": F31,
        "F32_msf": F32,
        "F33_rmsf": np.sqrt(F32),
        "F34_grand_mean": F34,
        "F35_stda": F35,
        "F36_c_factor": F36,
        "F37_d_factor": np.sqrt((f ** 4 * Y).sum() / (f ** 2 * Y).sum()),
        "F38_e_factor": (f ** 2 * Y).sum() / np.sqrt(sY * (f ** 4 * Y).sum()),
        "F39_g_factor": F36 / F35,
        "F44_snr": F1 / F36,
        "F45_spectral_rolloff": f_rolloff,  # [ตีความ] PDF = 0.85Σ|Y| ใช้ความถี่ที่แอมพลิจูดสะสมถึง 85%
    }


# ---------------- Trend / Rate of change (TR) ----------------
def trend_features(x: np.ndarray, fs: float) -> dict:
    """แนวโน้มและอัตราการเปลี่ยนภายใน window"""
    x = x[~np.isnan(x)]
    n = len(x)
    t = np.arange(n) / fs
    slope, icpt = np.polyfit(t, x, 1)
    resid = x - (slope * t + icpt)
    d = np.diff(x) * fs                                   # อัตราการเปลี่ยน (หน่วย/วินาที)
    h1, h2 = x[: n // 2], x[n // 2:]
    rms = lambda a: np.sqrt((a ** 2).mean())
    return {
        "TR1_linear_slope": slope,
        "TR2_trend_r2": 1 - (resid ** 2).sum() / ((x - x.mean()) ** 2).sum(),
        "TR3_max_rate_rise": d.max(),
        "TR4_max_rate_fall": d.min(),
        "TR5_half_mean_change": h2.mean() - h1.mean(),
        "TR6_half_rms_change": rms(h2) - rms(h1),
    }


# ---------------- Envelope (EN) ----------------
def envelope(x: np.ndarray, fs: float) -> np.ndarray:
    x = x[~np.isnan(x)] - np.nanmean(x)
    if ENV_BAND is not None:
        sos = butter(4, ENV_BAND, btype="bandpass", fs=fs, output="sos")
        x = sosfiltfilt(sos, x)
    return np.abs(hilbert(x))


def envelope_spectrum(env: np.ndarray, fs: float):
    e = env - env.mean()
    E = np.abs(np.fft.rfft(e)) * 2 / len(e)
    return np.fft.rfftfreq(len(e), d=1 / fs), E


def envelope_features(x: np.ndarray, fs: float) -> dict:
    env = envelope(x, fs)
    fe, E = envelope_spectrum(env, fs)
    band = (fe > 0) & (fe <= ENV_FMAX)
    fb, Eb = fe[band], E[band]
    c = env - env.mean()
    rms = np.sqrt((env ** 2).mean())
    return {
        "EN1_env_mean": env.mean(),
        "EN2_env_rms": rms,
        "EN3_env_std": env.std(),
        "EN4_env_kurtosis": (c ** 4).mean() / (c ** 2).mean() ** 2,
        "EN5_env_crest_factor": env.max() / rms,
        "EN6_env_peak_frequency": fb[np.argmax(Eb)],
        "EN7_env_peak_amplitude": Eb.max(),
        "EN8_env_spectral_centroid": (fb * Eb).sum() / Eb.sum(),
    }


# ---------------- Characteristic frequency (CF) ----------------
def amp_at(f: np.ndarray, Y: np.ndarray, target: float) -> float:
    """แอมพลิจูดสูงสุดในช่วง target ± CF_TOL (อย่างน้อย ±2 เส้นสเปกตรัม)"""
    if np.isnan(target) or target <= 0 or target > f[-1]:
        return np.nan
    tol = max(CF_TOL * target, 2 * (f[1] - f[0]))
    m = np.abs(f - target) <= tol
    return Y[m].max() if m.any() else np.nan


def char_freq_features(x: np.ndarray, fs: float, rpm: float, ch: str) -> dict:
    """1X–3X จากสเปกตรัมของสัญญาณ, ความถี่ bearing จาก envelope spectrum"""
    fr = rpm / 60 if rpm and not np.isnan(rpm) else np.nan
    mult = BEARINGS.get(BEARING_FOR_CH.get(ch, ch), {})
    xc = x[~np.isnan(x)]
    f = np.fft.rfftfreq(len(xc), d=1 / fs)
    Y = np.abs(np.fft.rfft(xc - xc.mean())) * 2 / len(xc)
    fe, E = envelope_spectrum(envelope(x, fs), fs)
    bf = {k: mult.get(k, np.nan) * fr for k in ["BPFO", "BPFI", "BSF", "FTF"]}
    harm = lambda k: np.nansum([amp_at(fe, E, h * bf[k]) for h in (1, 2, 3)]) if not np.isnan(bf[k]) else np.nan
    return {
        "CF1_1x_amplitude": amp_at(f, Y, fr),
        "CF2_2x_amplitude": amp_at(f, Y, 2 * fr),
        "CF3_3x_amplitude": amp_at(f, Y, 3 * fr),
        "CF4_bpfo_amplitude": amp_at(fe, E, bf["BPFO"]),
        "CF5_bpfi_amplitude": amp_at(fe, E, bf["BPFI"]),
        "CF6_bsf_amplitude": amp_at(fe, E, bf["BSF"]),
        "CF7_ftf_amplitude": amp_at(fe, E, bf["FTF"]),
        "CF8_bpfo_harmonics": harm("BPFO"),
        "CF9_bpfi_harmonics": harm("BPFI"),
        "CF10_bsf_harmonics": harm("BSF"),
    }


# ---------------- Time-frequency (TF) ----------------
def tf_features(x: np.ndarray, fs: float) -> dict:
    x = x[~np.isnan(x)]
    out = {}
    n_band = 2 ** WP_LEVEL
    if pywt is not None:
        wp = pywt.WaveletPacket(x, WP_WAVELET, mode="symmetric", maxlevel=WP_LEVEL)
        energy = np.array([(node.data ** 2).sum() for node in wp.get_level(WP_LEVEL, "freq")])
        ratio = energy / energy.sum()
        out.update({f"TF{i + 1}_wp_energy_band{i + 1}": r for i, r in enumerate(ratio)})
        out[f"TF{n_band + 1}_wp_energy_entropy"] = float(-(ratio * np.log2(ratio + 1e-300)).sum())
    k = n_band + 2
    f, _, Z = stft(x - x.mean(), fs=fs, nperseg=min(STFT_NPERSEG, len(x)))
    S = np.abs(Z) ** 2                                    # power (ความถี่ x เวลา)
    Sn = S / (S.sum(axis=0, keepdims=True) + 1e-300)      # สเปกตรัมของแต่ละช่วงเวลา (รวม = 1)
    centroid = (f[:, None] * Sn).sum(axis=0)
    band_e = S.sum(axis=0)
    out.update({
        f"TF{k}_stft_spectral_flux": np.sqrt((np.diff(Sn, axis=1) ** 2).sum(axis=0)).mean(),
        f"TF{k + 1}_stft_centroid_variation": centroid.std(),
        f"TF{k + 2}_stft_energy_variation": band_e.std() / band_e.mean(),
    })
    return out


# ---------------- กลุ่มฟีเจอร์ (ตามหัวข้อ) ----------------
GROUP_ORDER = ["Statistical", "Entropy", "Trend / Rate of change", "Frequency", "Envelope",
               "Characteristic frequency", "Time-frequency"]
RATE_T = {28, 46, 48, 59, 62, 63, 68, 69, 79, 82, 83, 86, 101}   # T ที่คำนวณจากผลต่าง y(i+1) - y(i)
ENTROPY_T = {37, 38, 39, 40, 41}
DOMAIN_PATTERNS = {                          # ชื่อไฟล์ -> รหัสที่อยู่ใน domain นั้น
    "time": r"^[A-Z]+_(T|TR)\d",
    "frequency": r"^[A-Z]+_(F|EN|CF)\d",
    "time_frequency": r"^[A-Z]+_TF\d",
    "all": r"^[A-Z]+_[A-Z]+\d",              # ทุก domain รวมกัน
}


def feature_group(col: str) -> tuple[str, str, str]:
    """DE_T4_rms -> ("T4", "Time domain", "Statistical")"""
    pre, num = re.match(r"^[A-Z]+_([A-Z]+)(\d+)", col).groups()
    fid, num = f"{pre}{num}", int(num)
    if pre == "T":
        grp = "Entropy" if num in ENTROPY_T else "Trend / Rate of change" if num in RATE_T else "Statistical"
        return fid, "Time domain", grp
    return fid, *{"TR": ("Time domain", "Trend / Rate of change"),
                  "F": ("Frequency domain", "Frequency"),
                  "EN": ("Frequency domain", "Envelope"),
                  "CF": ("Frequency domain", "Characteristic frequency"),
                  "TF": ("Time-frequency domain", "Time-frequency")}[pre]


def read_rpm(stem: str, ch: str) -> float:
    info = RAW_DIR / f"{stem.rsplit('_', 1)[0]}_info.csv"
    if info.exists():
        df = pd.read_csv(info)
        row = df[df["channel"] == ch]
        if len(row) and not pd.isna(row["rpm"].iloc[0]):
            return float(row["rpm"].iloc[0])
    return float(RPM_DEFAULT) if RPM_DEFAULT else np.nan


def main():
    raw_name = sys.argv[1] if len(sys.argv) > 1 else RAW_FILE
    if not raw_name.endswith(".csv"):
        raw_name += ".csv"
    raw_file = RAW_DIR / raw_name
    if not raw_file.exists():
        have = ", ".join(sorted(p.name for p in RAW_DIR.glob("*.csv") if not p.stem.endswith("_info")))
        raise FileNotFoundError(f"ไม่พบ {raw_file}\nไฟล์ที่มีใน raw: {have or '-'} (ให้รัน 01.py ก่อน)")
    stem = raw_file.stem                                 # เช่น 97_DE
    ch = stem.split("_")[-1]                             # เช่น DE (ใช้นำหน้าชื่อคอลัมน์)

    signals = {ch: pd.read_csv(raw_file)}
    n_points = len(signals[ch])
    t = signals[ch]["time"].to_numpy()
    fs = 1 / np.median(np.diff(t))

    if WINDOW_FRACTION is not None:
        if not 0 < WINDOW_FRACTION <= 1:
            raise ValueError("WINDOW_FRACTION ต้องอยู่ในช่วง 0 ถึง 1")
        window_size = int(n_points * WINDOW_FRACTION)
    else:
        window_size = WINDOW_POINTS
    starts = window_starts(n_points, window_size, OVERLAP)

    print(f"ไฟล์: {raw_file.name} (ช่อง {ch}) | {n_points:,} จุด")
    print(f"Window = {window_size:,} จุด ({window_size / fs:.2f} s"
          + (f", {WINDOW_FRACTION:.0%} ของสัญญาณ" if WINDOW_FRACTION else "")
          + f"), OVERLAP = {OVERLAP:.0%} -> {len(starts)} windows")
    print(f"Threshold mode = {THRESHOLD_MODE} (WAMP p={WAMP_P}, MYOP p={MYOP_P}, SSC p={SSC_P})")
    rpm = read_rpm(stem, ch)
    bearing = BEARING_FOR_CH.get(ch, ch)
    print(f"rpm = {rpm:.0f} (1X = {rpm / 60:.2f} Hz), bearing = {bearing if bearing in BEARINGS else '-'}"
          if not np.isnan(rpm) else "ไม่พบ rpm -> Characteristic frequency (CF) จะเป็น NaN (ตั้ง RPM_DEFAULT)")
    if pywt is None:
        print("ไม่พบ PyWavelets -> ข้าม TF1–TF9 (ติดตั้ง: pip install PyWavelets)")

    rows, skipped = [], 0
    for s in starts:
        e = s + window_size
        segs = {ch: df["value"].to_numpy(dtype=float)[s:e] for ch, df in signals.items()}
        if any(np.isnan(seg).mean() > MAX_MISSING for seg in segs.values()):
            skipped += 1
            continue
        row = {"window": len(rows), "start_idx": int(s), "t_start": t[s], "t_end": t[e - 1]}
        for ch, seg in segs.items():
            row.update({f"{ch}_{k}": v for k, v in time_features(seg).items()})
            row.update({f"{ch}_{k}": v for k, v in trend_features(seg, fs).items()})
            row.update({f"{ch}_{k}": v for k, v in freq_features(seg, fs).items()})
            row.update({f"{ch}_{k}": v for k, v in envelope_features(seg, fs).items()})
            row.update({f"{ch}_{k}": v for k, v in char_freq_features(seg, fs, rpm, ch).items()})
            row.update({f"{ch}_{k}": v for k, v in tf_features(seg, fs).items()})
        rows.append(row)

    result = pd.DataFrame(rows)
    meta_cols = ["window", "start_idx", "t_start", "t_end"]
    pd.set_option("display.width", 140, "display.max_rows", 200)
    print(f"ได้ {len(result)} windows (ข้าม {skipped})")

    # ---------- ตาราง feature -> domain -> กลุ่ม ----------
    feat_cols = [c for c in result.columns if c not in meta_cols]
    groups = pd.DataFrame([(c, *feature_group(c)) for c in feat_cols],
                          columns=["feature", "id", "domain", "group"])
    groups["group"] = pd.Categorical(groups["group"], GROUP_ORDER, ordered=True)
    groups = groups.sort_values("group", kind="stable")
    groups.to_csv(OUT_DIR / f"{stem}_feature_groups.csv", index=False)

    # ---------- บันทึกแยกตาม domain ----------
    for name, pattern in DOMAIN_PATTERNS.items():
        cols = [c for c in feat_cols if re.match(pattern, c)]
        out_csv = OUT_DIR / f"{stem}_{name}_features.csv"
        result[meta_cols + cols].to_csv(out_csv, index=False)
        g = groups[groups["feature"].isin(cols)]
        print(f"\n{'=' * 60}\n{name.upper().replace('_', '-')} DOMAIN: {len(cols)} features -> {out_csv.name}\n{'=' * 60}")
        if name == "all":                        # ชุดรวม: แสดงแค่จำนวนต่อกลุ่ม (ค่าสถิติแสดงแล้วในแต่ละ domain)
            print(g.groupby(["domain", "group"], sort=False, observed=True).size().to_string())
            continue
        for grp in GROUP_ORDER:
            sub = g[g["group"] == grp]
            if sub.empty:
                continue
            print(f"\n[{grp}] {len(sub)} features")
            print(result[sub["feature"]].describe().T[["mean", "std", "min", "max"]].round(5))


if __name__ == "__main__":
    main()
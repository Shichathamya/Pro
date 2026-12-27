"""
02.py - แบ่ง window และสกัด feature แยกตาม domain และกลุ่มฟีเจอร์

Input : ไฟล์เดียวจาก output/raw/ (จาก 01.py) เช่น 20240527_CSPEED.csv  คอลัมน์ time, value, datetime
        เลือกที่ RAW_FILE ด้านล่าง หรือระบุตอนรัน:  python 02.py 20240527_CSPEED
Output: output/features/<STEM>_time_features.csv             Time domain
        output/features/<STEM>_frequency_features.csv        Frequency domain
        output/features/<STEM>_time_frequency_features.csv   Time-frequency domain
        output/features/<STEM>_all_features.csv              ทุก domain รวมกัน
        output/features/<STEM>_feature_groups.csv            feature -> domain -> category -> กลุ่ม
        (สร้างเฉพาะ domain ที่อยู่ใน DOMAINS)
        1 แถว = 1 window, ชื่อคอลัมน์นำหน้าด้วยช่อง เช่น CSPEED_T3_rms, CSPEED_TS1_ar_a1

ค่าที่ใช้ร่วมกันทุกไฟล์ (ตั้งที่ไฟล์นี้ที่เดียว):
  ขนาด window (WINDOW_FRACTION / WINDOW_SEC / WINDOW_POINTS, OVERLAP, MAX_MISSING)  -> 00.py, 06.py
  domain ที่สกัด (DOMAINS)                                                          -> 03.py, 04.py, 05.py
  การหาคาบของ TSA (TSA_PERIOD_S, TSA_ACF_MIN)                                       -> 00.py, 06.py
  ฟังก์ชันสกัด feature ของ 1 window (compute_features)                             -> 06.py

============================== TIME DOMAIN ==============================
จัดกลุ่มตาม Ahmed & Nandi (2020) Condition Monitoring with Vibration Signals, Ch. 3, Fig. 3.3

Statistical functions (T, 28)                                         
  T1 Peak amplitude, T2 Mean amplitude, T3 RMS, T4 Peak-to-peak,      
  T5 Crest factor, T6 Variance, T7 STD, T8 Standard error,             
  T9 Zero crossing, T10 Wavelength, T11 Willison amplitude,            
  T12 Slope sign change, T13 Impulse factor, T14 Margin factor,        
  T15 Shape factor, T16 Clearance factor, T17 Skewness, T18 Kurtosis,   
  T19–T23 Higher-order moments HOM5–HOM9,                               
  T24 Cumulant CU3, T25 Cumulant CU4,                                   
  T26 Histogram lower bound, T27 Histogram upper bound, T28 Entropy     

Advanced techniques
  Time synchronous averaging (TSA, 6)  คาบจาก rpm -> TSA_PERIOD_S -> autocorrelation ของ window   3.3
    TSA1 TSA energy ratio, TSA2 RES NA4, TSA3 RES NA4*, TSA4 DIFS FM4, TSA5 DIFS M6A, TSA6 DIFS M8A
  Time series regressive models (TS)                                    3.4
    AR(p) สัมประสิทธิ์ a1..ap + noise ratio, MA(q) b1..bq, ARMA(p,q), ARIMA(p,d,q)
    (ค่าเริ่มต้น AR(4), MA(2), ARMA(2,1), ARIMA(1,1,1) -> 12 features)
  Filter-based methods (FB, 8)                                          3.5
    Demodulation: FB1 AM index, FB2 Instantaneous freq. mean, FB3 Instantaneous freq. STD
    Prony model : FB4 Dominant mode frequency, FB5 Dominant mode damping, FB6 Prony fit error
    ANC (single-sensor / adaptive line enhancer): FB7 Periodic power ratio, FB8 Residual kurtosis
  Stochastic parameter techniques (SP, 5)                                3.6
    Chaos: SP1 Largest Lyapunov exponent | Correlation: SP2 Correlation dimension
    Thresholding: SP3 Hard-threshold energy ratio, SP4 Soft-threshold energy ratio, SP5 Coefficients above threshold
  Blind source separation (3.7): ไม่สกัด เพราะต้องใช้หลายเซนเซอร์พร้อมกัน และเป็นขั้นเตรียมสัญญาณ ไม่ใช่ feature

ตัดออกจากเวอร์ชันก่อน (ไม่อยู่ในรูป): feature ของ Sánchez ที่ไม่ตรงกับหัวข้อในรูป, กลุ่ม Trend / Rate of change,
Entropy อื่นนอกจาก Shannon และ Normal/Weibull negative log-likelihood (3.2.20 ไม่อยู่ในรูป)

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
from scipy.linalg import solve_toeplitz
from scipy.signal import butter, hilbert, sosfiltfilt, stft
from scipy.spatial.distance import cdist

try:
    import pywt                                    # pip install PyWavelets
except ImportError:
    pywt = None

# ---------------- ตั้งค่า ----------------
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "output" / "raw"
RAW_FILE = "20240605_RTORQUE.csv"    # เลือก 1 ไฟล์ใน output/raw (ชื่อจาก 01.py) เช่น "20240527_RTORQUE.csv"
OUT_DIR = BASE_DIR / "output" / "features"
OUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_FRACTION = None # 0.10  # ขนาด window = 10% ของความยาวสัญญาณ -> ได้ 10 windows (เมื่อ OVERLAP = 0)
                        # ตั้งเป็น None เพื่อใช้ WINDOW_SEC หรือ WINDOW_POINTS แทน
WINDOW_SEC = 600       # ใช้เมื่อ WINDOW_FRACTION = None เช่น 900 (15 นาที ที่ 1 Hz -> 96 windows ต่อวัน)

WINDOW_POINTS = 2048    # ใช้เมื่อ WINDOW_FRACTION และ WINDOW_SEC เป็น None
OVERLAP = 0.0           # 0 = ไม่ซ้อนทับ (ลดปัญหา data leakage ตอนแบ่ง train/test)
MAX_MISSING = 0.2       # ข้าม window ที่มีค่าหายเกินสัดส่วนนี้

DOMAINS = ["time", "frequency", "time_frequency", "all"]   # domain ที่สกัดและบันทึก เช่น ["time"] = โดเมนเวลาอย่างเดียว

# ---- Statistical functions (3.2) ----
THRESHOLD_MODE = "absolute"   # "absolute" = ใช้ค่า τ ตรง ๆ (หน่วยเดียวกับสัญญาณ)
                              # "std"      = ใช้ τ × STD ของ window (ปรับตามขนาดสัญญาณ)
WAMP_P = 0.2            # T11 Willison amplitude: τ
SSC_P = 0.0             # T12 Slope sign change: τ
HOC_NORMALIZE = True    # T24–T25: ปรับสัญญาณเป็น mean 0, variance 1 ก่อนคำนวณ cumulant (หนังสือแนะนำ)
ENT_BINS = 64           # T28: จำนวนช่อง histogram ที่ใช้ประมาณความน่าจะเป็น

# ---- Time synchronous averaging (3.3) ----
TSA_MIN_REVS = 3        # ต้องมีอย่างน้อยกี่รอบใน window จึงคำนวณ TSA
TSA_PERIOD_S = None     # คาบ (วินาที) เมื่อไม่มี rpm เช่น 60  (None = ประมาณจาก autocorrelation ของแต่ละ window)
TSA_ACF_MIN = 0.2       # ค่า autocorrelation ขั้นต่ำของยอดที่ถือว่าเป็นคาบจริง
REGULAR_ORDERS = [1, 2, 3]   # order ของความถี่หมุนที่ถือเป็น "regular" และตัดออกเพื่อสร้าง DIFS
GEAR_TEETH = None       # จำนวนฟันเฟือง (ถ้ามี) -> ตัด mesh order และ sideband ±1 เพิ่ม
MESH_HARMONICS = 2      # ตัด mesh harmonic 1..ค่านี้

# ---- Time series regressive models (3.4) ----
AR_ORDER = 4            # AR(p)
MA_ORDER = 2            # MA(q)
ARMA_ORDER = (2, 1)     # ARMA(p, q)
ARIMA_ORDER = (1, 1, 1) # ARIMA(p, d, q)
HR_LONG_AR = 20         # อันดับ AR ยาวที่ใช้ประมาณ noise ในวิธี Hannan–Rissanen (MA/ARMA/ARIMA)

# ---- Filter-based methods (3.5) ----
PRONY_ORDER = 16        # จำนวน mode ของ Prony model
PRONY_N = 512           # ใช้กี่จุดแรกของ window ในการ fit Prony
ANC_TAPS = 32           # ความยาว adaptive filter
ANC_DELAY = 10          # delay ของ reference (ALE) ต้องยาวกว่าความยาวที่ noise ยังสัมพันธ์กัน
ANC_MU = 0.01           # step size ของ NLMS

# ---- Stochastic parameter techniques (3.6) ----
SP_N = 1000             # ใช้กี่จุดแรกของ window (Lyapunov และ correlation dimension ใช้เวลา O(N²))
EMB_DIM = 5             # embedding dimension
EMB_TAU = None          # time delay (จุด), None = หาเองจาก autocorrelation < 1/e
EMB_TAU_MAX = 50
THEILER = 10            # ไม่นับคู่จุดที่อยู่ใกล้กันในเวลาน้อยกว่าค่านี้
LLE_STEPS = 20          # จำนวนก้าวที่ติดตามการแยกตัวของเพื่อนบ้าน (Rosenstein)
TH_LEVEL = 4            # ระดับ wavelet decomposition สำหรับ thresholding (ใช้ WP_WAVELET)

# ---- Envelope ----
ENV_BAND = None         # ช่วงความถี่ก่อนทำ envelope เช่น (2000, 5000) Hz, None = ไม่กรอง
ENV_FMAX = 500          # Hz ดู envelope spectrum ไม่เกินความถี่นี้ (EN6–EN8)
ROLLOFF = 0.85          # F45 Spectral rolloff (บทความใช้ 0.85)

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
WP_WAVELET = "db4"      # wavelet ของ wavelet packet (TF1–TF9) และ thresholding (SP3–SP5)
WP_LEVEL = 3            # ระดับ -> 2^3 = 8 ย่านความถี่
STFT_NPERSEG = 256      # ความยาวช่วงย่อยของ STFT (TF10–TF12)


# ---------------- Windowing ----------------
def window_size(n_points: int, fs: float) -> int:
    """ขนาด window (จำนวนจุด) ตาม WINDOW_FRACTION -> WINDOW_SEC -> WINDOW_POINTS"""
    if WINDOW_FRACTION is not None:
        if not 0 < WINDOW_FRACTION <= 1:
            raise ValueError("WINDOW_FRACTION ต้องอยู่ในช่วง 0 ถึง 1")
        return int(n_points * WINDOW_FRACTION)
    if WINDOW_SEC is not None:
        return int(round(WINDOW_SEC * fs))
    return WINDOW_POINTS


def window_starts(n_points: int, size: int, overlap: float) -> np.ndarray:
    if not 0 <= overlap < 1:
        raise ValueError("OVERLAP ต้องอยู่ในช่วง 0 ถึง < 1")
    if n_points < size:
        raise ValueError(f"ข้อมูลมี {n_points} จุด น้อยกว่าขนาด window = {size}")
    step = max(1, int(size * (1 - overlap)))
    return np.arange(0, n_points - size + 1, step)


# ================= TIME DOMAIN: Statistical functions (3.2) =================
def statistical_features(x: np.ndarray) -> dict:
    x = x[~np.isnan(x)]
    n = len(x)
    d = np.diff(x)
    xmax, xmin = x.max(), x.min()
    xp = 0.5 * (xmax - xmin)                               # (3.1) peak amplitude
    mean = x.mean()
    c = x - mean
    rms = np.sqrt((x ** 2).mean())                         # (3.5)
    var = (c ** 2).sum() / (n - 1)                         # (3.7) หาร N−1
    std = np.sqrt(var)                                     # (3.8)
    ax = np.abs(x)
    mabs = ax.mean()
    msr = np.sqrt(ax).mean() ** 2                          # (mean √|x|)² ใช้ใน margin/clearance factor

    # (3.9) standard error ของการถดถอยเชิงเส้น [ตีความ] x = ลำดับเวลา, y = สัญญาณ
    i = np.arange(n) - (n - 1) / 2
    se = np.sqrt(max((c ** 2).sum() - (i * c).sum() ** 2 / (i ** 2).sum(), 0) / (n - 1))

    scale = std if THRESHOLD_MODE == "std" else 1.0
    tau_wa, tau_ssc = WAMP_P * scale, SSC_P * scale

    # (3.28)–(3.31) cumulant จาก raw moment
    z = c / std if HOC_NORMALIZE else x
    m1, m2, m3, m4 = [(z ** k).mean() for k in (1, 2, 3, 4)]
    cu3 = m3 - 3 * m2 * m1 + 2 * m1 ** 3
    cu4 = m4 - 3 * m2 ** 2 - 4 * m3 * m1 + 12 * m2 * m1 ** 2 - 6 * m1 ** 4

    # (3.37) entropy จาก histogram [ตีความ] ใส่เครื่องหมายลบตามนิยาม Shannon (หนังสือพิมพ์ไม่มี)
    cnt, _ = np.histogram(x, bins=ENT_BINS)
    p = cnt[cnt > 0] / n

    f = {
        "T1_peak_amplitude": xp,
        "T2_mean_amplitude": mean,                                         # (3.3)
        "T3_rms": rms,
        "T4_peak_to_peak": xmax - xmin,
        "T5_crest_factor": xp / rms,                                       # (3.6)
        "T6_variance": var,
        "T7_std": std,
        "T8_standard_error": se,
        "T9_zero_crossing": int((((x[1:] > 0) & (x[:-1] < 0)) | ((x[1:] < 0) & (x[:-1] > 0))).sum()),  # (3.10)
        "T10_wavelength": np.abs(d).sum(),                                 # (3.13)
        "T11_willison_amplitude": int((np.abs(d) >= tau_wa).sum()),        # (3.15)
        "T12_slope_sign_change": int(((x[1:-1] - x[:-2]) * (x[1:-1] - x[2:]) >= tau_ssc).sum()),  # (3.16)
        "T13_impulse_factor": xp / mabs,                                   # (3.17)
        "T14_margin_factor": xp / msr,                                     # (3.18)
        "T15_shape_factor": rms / mabs,                                    # (3.19)
        "T16_clearance_factor": xmax / msr,                                # (3.20)
        "T17_skewness": (c ** 3).sum() / (n * std ** 3),                   # (3.21)
        "T18_kurtosis": (c ** 4).sum() / (n * std ** 4),                   # (3.22)
    }
    for k, num in zip(range(5, 10), range(19, 24)):                        # (3.23)–(3.27)
        f[f"T{num}_hom{k}"] = (c ** k).sum() / (n * std ** k)
    f.update({
        "T24_cumulant_cu3": cu3,
        "T25_cumulant_cu4": cu4,
        "T26_hist_lower_bound": xmin - 0.5 * (xmax - xmin) / (n - 1),      # (3.32)
        # (3.33) [ตีความ] หนังสือพิมพ์ xmax − 0.5(...) ใช้ + ให้เป็นขอบบนที่สมมาตรกับขอบล่าง
        "T27_hist_upper_bound": xmax + 0.5 * (xmax - xmin) / (n - 1),
        "T28_entropy": float(-(p * np.log(p)).sum()),
    })
    return f


# ================= TIME DOMAIN: Time synchronous averaging (3.3) =================
TSA_KEYS = ["TSA1_tsa_energy_ratio", "TSA2_res_na4", "TSA3_res_na4_star",
            "TSA4_difs_fm4", "TSA5_difs_m6a", "TSA6_difs_m8a"]


def estimate_period(x: np.ndarray):
    """ประมาณคาบ (จำนวนจุด) จาก autocorrelation: ยอดแรกหลังจากค่าตัดศูนย์ครั้งแรก"""
    c = x - x.mean()
    n = len(c)
    F = np.fft.rfft(c, 2 * n)
    acf = np.fft.irfft(F * np.conj(F))[: n // 2]
    if acf[0] <= 0:
        return None
    acf = acf / acf[0]
    neg = np.flatnonzero(acf < 0)
    if not len(neg):
        return None
    lag = neg[0] + int(np.argmax(acf[neg[0]:]))
    return float(lag) if acf[lag] >= TSA_ACF_MIN else None


def tsa_period(x: np.ndarray, fs: float, rpm: float):
    """คืน (จำนวนจุดต่อคาบ, ที่มาของคาบ) เรียงตาม rpm -> TSA_PERIOD_S -> ประมาณจาก autocorrelation"""
    if rpm and not np.isnan(rpm):
        return fs * 60 / rpm, f"rpm = {rpm:.0f}"
    if TSA_PERIOD_S:
        return fs * TSA_PERIOD_S, f"period = {TSA_PERIOD_S:g} s (TSA_PERIOD_S)"
    T = estimate_period(x[~np.isnan(x)])
    if T is None:
        return None, "หาคาบจาก autocorrelation ไม่ได้ (สัญญาณไม่เป็นคาบชัด)"
    return T, f"period = {T / fs:.4g} s (estimated from autocorrelation)"


def tsa_features(x: np.ndarray, fs: float, rpm: float, state: dict) -> dict:
    """
    แบ่งสัญญาณเป็นรอบ (คาบจาก tsa_period) แล้ว resample ทุกรอบให้มีจำนวนจุดเท่ากัน
      TSA  = ค่าเฉลี่ยของทุกรอบ (3.38)
      RES  = สัญญาณที่ซิงก์แล้ว − TSA (3.3.2)
      DIFS = TSA ที่ตัด regular orders (1X–3X และ mesh ถ้ามี) ออก (3.3.3)
    state เก็บ variance ของ RES จาก window ก่อนหน้า ใช้กับ NA4 และ NA4*
    """
    out = dict.fromkeys(TSA_KEYS, np.nan)
    x = x[~np.isnan(x)]
    x = x - x.mean()
    T, _ = tsa_period(x, fs, rpm)                          # จำนวนจุดต่อรอบ (ไม่จำเป็นต้องเป็นจำนวนเต็ม)
    if T is None:
        return out
    R = int(len(x) // T)
    L = int(round(T))
    if R < TSA_MIN_REVS or L < 8:
        return out
    pos = np.arange(R)[:, None] * T + np.arange(L)[None, :] * T / L
    sync = np.interp(pos.ravel(), np.arange(len(x)), x).reshape(R, L)
    tsa = sync.mean(axis=0)

    r = (sync - tsa).ravel()
    rc = r - r.mean()
    m4, v = (rc ** 4).mean(), (rc ** 2).mean()
    state["res_var"].append(v)
    if state.get("res_var0") is None:
        state["res_var0"] = v                              # [ตีความ] window แรก = สภาพปกติ (healthy)

    S = np.fft.rfft(tsa)
    S[0] = 0
    orders = set(REGULAR_ORDERS)
    if GEAR_TEETH:
        for h in range(1, MESH_HARMONICS + 1):
            orders |= {h * GEAR_TEETH - 1, h * GEAR_TEETH, h * GEAR_TEETH + 1}
    for k in orders:
        if 0 < k < len(S):
            S[k] = 0
    dsig = np.fft.irfft(S, n=L)
    dc = dsig - dsig.mean()
    s2 = (dc ** 2).sum()

    out.update({
        "TSA1_tsa_energy_ratio": np.sqrt((tsa ** 2).mean() / (sync ** 2).mean()),   # [ตีความ] สัดส่วนส่วนที่ซิงก์กับรอบ
        "TSA2_res_na4": m4 / np.mean(state["res_var"]) ** 2,                         # (3.39)
        "TSA3_res_na4_star": m4 / state["res_var0"] ** 2,                            # (3.40)
        "TSA4_difs_fm4": L * (dc ** 4).sum() / s2 ** 2,                              # (3.41)
        "TSA5_difs_m6a": L ** 2 * (dc ** 6).sum() / s2 ** 3,                         # (3.42)
        "TSA6_difs_m8a": L ** 3 * (dc ** 8).sum() / s2 ** 4,                         # (3.43)
    })
    return out


# ================= TIME DOMAIN: Time series regressive models (3.4) =================
def _lags(y: np.ndarray, t: np.ndarray, k: int) -> np.ndarray:
    """คอลัมน์ y[t−1], y[t−2], ..., y[t−k]"""
    return np.column_stack([y[t - i] for i in range(1, k + 1)]) if k else np.empty((len(t), 0))


def _yule_walker(y: np.ndarray, p: int):
    n = len(y)
    r = np.array([(y[: n - k] * y[k:]).sum() / n for k in range(p + 1)])
    a = solve_toeplitz(r[:p], r[1:])
    return a, r[0] - a @ r[1:]


def _hannan_rissanen(y: np.ndarray, p: int, q: int):
    """ประมาณ ARMA(p, q) แบบ 2 ขั้น: (1) AR ยาวเพื่อหา noise (2) least squares บน lag ของ y และ noise"""
    n = len(y)
    m = max(HR_LONG_AR, p + q + 1)
    a_long, _ = _yule_walker(y, m)
    t1 = np.arange(m, n)
    e = np.zeros(n)
    e[m:] = y[m:] - _lags(y, t1, m) @ a_long
    t2 = np.arange(m + max(p, q), n)
    X = np.hstack([_lags(y, t2, p), _lags(e, t2, q)])
    coef = np.linalg.lstsq(X, y[t2], rcond=None)[0]
    return coef[:p], coef[p:]


def ts_model_features(x: np.ndarray) -> dict:
    """สัมประสิทธิ์ของแบบจำลองเป็น feature, สัญญาณถูกปรับเป็น mean 0, variance 1 ก่อน fit"""
    x = x[~np.isnan(x)]
    std = lambda v: (v - v.mean()) / v.std()
    y = std(x)
    a, s2 = _yule_walker(y, AR_ORDER)                       # (3.44) Yule-Walker
    b_ma = _hannan_rissanen(y, 0, MA_ORDER)[1]              # (3.45)
    a_arma, b_arma = _hannan_rissanen(y, *ARMA_ORDER)       # (3.46)
    p, dd, q = ARIMA_ORDER
    a_arima, b_arima = _hannan_rissanen(std(np.diff(x, n=dd)), p, q)   # (3.47) ทำ differencing D ครั้ง

    vals = ([(f"ar_a{i + 1}", v) for i, v in enumerate(a)] + [("ar_noise_ratio", s2)]
            + [(f"ma_b{i + 1}", v) for i, v in enumerate(b_ma)]
            + [(f"arma_a{i + 1}", v) for i, v in enumerate(a_arma)]
            + [(f"arma_b{i + 1}", v) for i, v in enumerate(b_arma)]
            + [(f"arima_a{i + 1}", v) for i, v in enumerate(a_arima)]
            + [(f"arima_b{i + 1}", v) for i, v in enumerate(b_arima)])
    return {f"TS{k + 1}_{name}": v for k, (name, v) in enumerate(vals)}


# ================= TIME DOMAIN: Filter-based methods (3.5) =================
def _ale(c: np.ndarray):
    """Adaptive line enhancer (ANC แบบเซนเซอร์เดียว): reference = สัญญาณเดิมที่หน่วง ANC_DELAY จุด, NLMS"""
    L, D, mu = ANC_TAPS, ANC_DELAY, ANC_MU
    n = len(c)
    w = np.zeros(L)
    y, e = np.zeros(n), np.zeros(n)
    for t in range(L + D - 1, n):
        u = c[t - D - L + 1: t - D + 1][::-1]
        y[t] = w @ u
        e[t] = c[t] - y[t]
        w += mu * e[t] * u / (u @ u + 1e-12)
    s = L + D - 1
    return y[s:], e[s:]


def filter_features(x: np.ndarray, fs: float) -> dict:
    x = x[~np.isnan(x)]
    c = x - x.mean()

    # Demodulation (3.5.1): AM = envelope, FM = instantaneous frequency จาก analytic signal
    zsig = hilbert(c)
    env = np.abs(zsig)
    inst_f = np.diff(np.unwrap(np.angle(zsig))) * fs / (2 * np.pi)

    # Prony model (3.5.2): linear prediction -> ราก -> ความถี่และ damping ของแต่ละ mode
    seg = c[:PRONY_N]
    p = PRONY_ORDER
    t = np.arange(p, len(seg))
    lp = np.linalg.lstsq(_lags(seg, t, p), seg[t], rcond=None)[0]
    roots = np.roots(np.r_[1.0, -lp])
    V = roots[None, :] ** np.arange(len(seg))[:, None]
    h = np.linalg.lstsq(V, seg.astype(complex), rcond=None)[0]
    fit = (V @ h).real
    freqs = np.angle(roots) * fs / (2 * np.pi)
    damp = np.log(np.abs(roots)) * fs
    k = np.argmax(np.where(freqs >= 0, np.abs(h), -1))

    # ANC (3.5.3) [ตีความ] ไม่มี reference sensor จึงใช้แบบ self-adaptive (ALE)
    y_hat, e = _ale(c)
    ec = e - e.mean()

    return {
        "FB1_am_index": env.std() / env.mean(),
        "FB2_inst_freq_mean": inst_f.mean(),
        "FB3_inst_freq_std": inst_f.std(),
        "FB4_prony_dom_freq": abs(freqs[k]),
        "FB5_prony_dom_damping": damp[k],
        "FB6_prony_fit_error": ((seg - fit) ** 2).mean() / (seg ** 2).mean(),
        "FB7_anc_periodic_ratio": y_hat.var() / c.var(),
        "FB8_anc_residual_kurtosis": (ec ** 4).mean() / (ec ** 2).mean() ** 2,
    }


# ================= TIME DOMAIN: Stochastic parameter techniques (3.6) =================
def _auto_tau(z: np.ndarray) -> int:
    n = len(z)
    F = np.fft.rfft(z, 2 * n)
    acf = np.fft.irfft(F * np.conj(F))[:n]
    acf = acf / acf[0]
    below = np.flatnonzero(acf[1:EMB_TAU_MAX + 1] < 1 / np.e)
    return int(below[0] + 1) if len(below) else EMB_TAU_MAX


def stochastic_features(x: np.ndarray, fs: float) -> dict:
    x = x[~np.isnan(x)]
    z = (x - x.mean()) / x.std()
    seg = z[:SP_N]
    tau = EMB_TAU or _auto_tau(seg)
    M = len(seg) - (EMB_DIM - 1) * tau
    Y = np.column_stack([seg[i * tau: i * tau + M] for i in range(EMB_DIM)])
    D = cdist(Y, Y)
    idx = np.arange(M)
    near = np.abs(idx[:, None] - idx[None, :]) <= THEILER
    Dn = np.where(near, np.inf, D)

    # Chaos: largest Lyapunov exponent (Rosenstein) หน่วย 1/s
    nn = np.argmin(Dn, axis=1)
    div = []
    for k in range(LLE_STEPS):
        ok = (idx + k < M) & (nn + k < M)
        dk = D[idx[ok] + k, nn[ok] + k]
        dk = dk[dk > 0]
        div.append(np.log(dk).mean() if len(dk) else np.nan)
    div = np.array(div)
    good = ~np.isnan(div)
    lle = np.polyfit(np.arange(LLE_STEPS)[good], div[good], 1)[0] * fs if good.sum() > 2 else np.nan

    # Correlation dimension (Grassberger–Procaccia): ความชันของ log C(r) กับ log r
    dv = D[np.triu(~near, 1)]
    dv = dv[dv > 0]
    r = np.logspace(np.log10(np.percentile(dv, 2)), np.log10(np.percentile(dv, 20)), 10)
    C = np.array([(dv < ri).mean() for ri in r])
    corr_dim = np.polyfit(np.log(r), np.log(C), 1)[0] if (C > 0).all() else np.nan

    # Thresholding: universal threshold (Donoho) แยกแต่ละระดับ detail ของ wavelet
    # [ตีความ] ใช้ σ ของแต่ละระดับ (level-dependent) เพราะ σ จากระดับละเอียดสุดระดับเดียว
    # จะสูงเกินไปเมื่อพลังงานของสัญญาณอยู่ในย่านสูง (ทุก coefficient ต่ำกว่า threshold)
    if pywt is not None:
        levels = pywt.wavedec(z, WP_WAVELET, level=TH_LEVEL)[1:]
    else:
        levels = [z]
    det, thr = [], []
    for dj in levels:
        sj = np.median(np.abs(dj - np.median(dj))) / 0.6745
        det.append(dj)
        thr.append(np.full(len(dj), sj * np.sqrt(2 * np.log(len(dj)))))
    det, thr = np.concatenate(det), np.concatenate(thr)
    E = (det ** 2).sum()
    big = np.abs(det) > thr
    return {
        "SP1_lyapunov_exponent": lle,
        "SP2_correlation_dimension": corr_dim,
        "SP3_hard_threshold_energy": (det[big] ** 2).sum() / E,
        "SP4_soft_threshold_energy": (np.maximum(np.abs(det) - thr, 0) ** 2).sum() / E,
        "SP5_threshold_coeff_fraction": float(big.mean()),
    }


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
# prefix -> (domain, category, group)   category = ชั้นบนของ Fig. 3.3 (Statistical functions / Advanced techniques)
PREFIX_GROUP = {
    "T": ("Time domain", "Statistical functions", "Statistical functions"),
    "TSA": ("Time domain", "Advanced techniques", "Time synchronous averaging"),
    "TS": ("Time domain", "Advanced techniques", "Time series regressive models"),
    "FB": ("Time domain", "Advanced techniques", "Filter-based methods"),
    "SP": ("Time domain", "Advanced techniques", "Stochastic parameter techniques"),
    "F": ("Frequency domain", "Frequency domain", "Frequency"),
    "EN": ("Frequency domain", "Frequency domain", "Envelope"),
    "CF": ("Frequency domain", "Frequency domain", "Characteristic frequency"),
    "TF": ("Time-frequency domain", "Time-frequency domain", "Time-frequency"),
}
GROUP_ORDER = [g for _, _, g in PREFIX_GROUP.values()]
DOMAIN_PATTERNS = {                          # ชื่อไฟล์ -> รหัสที่อยู่ใน domain นั้น
    "time": r"^[A-Z]+_(TSA|TS|FB|SP|T)\d",
    "frequency": r"^[A-Z]+_(F|EN|CF)\d",
    "time_frequency": r"^[A-Z]+_TF\d",
    "all": r"^[A-Z]+_[A-Z]+\d",              # ทุก domain รวมกัน
}


def feature_group(col: str) -> tuple[str, str, str, str]:
    """DE_T3_rms -> ("T3", "Time domain", "Statistical functions", "Statistical functions")"""
    pre, num = re.match(r"^[A-Z]+_([A-Z]+)(\d+)", col).groups()
    return f"{pre}{num}", *PREFIX_GROUP[pre]


def read_rpm(stem: str, ch: str) -> float:
    info = RAW_DIR / f"{stem.rsplit('_', 1)[0]}_info.csv"
    if info.exists():
        df = pd.read_csv(info)
        row = df[df["channel"] == ch]
        if len(row) and not pd.isna(row["rpm"].iloc[0]):
            return float(row["rpm"].iloc[0])
    return float(RPM_DEFAULT) if RPM_DEFAULT else np.nan


# ---------------- feature ของ 1 window (ใช้ร่วมกับ 06.py) ----------------
DOMAIN_FUNCS = {                                  # domain -> ฟังก์ชันที่ใช้
    "time": ["statistical", "tsa", "ts_model", "filter", "stochastic"],
    "frequency": ["freq", "envelope", "char_freq"],
    "time_frequency": ["tf"],
}
_TEMPLATES = {}


def _call(name: str, seg: np.ndarray, fs: float, rpm: float, ch: str, state: dict) -> dict:
    return {
        "statistical": lambda: statistical_features(seg),
        "tsa": lambda: tsa_features(seg, fs, rpm, state),
        "ts_model": lambda: ts_model_features(seg),
        "filter": lambda: filter_features(seg, fs),
        "stochastic": lambda: stochastic_features(seg, fs),
        "freq": lambda: freq_features(seg, fs),
        "envelope": lambda: envelope_features(seg, fs),
        "char_freq": lambda: char_freq_features(seg, fs, rpm, ch),
        "tf": lambda: tf_features(seg, fs),
    }[name]()


def _template(name: str, fs: float, rpm: float, ch: str) -> list:
    """ชื่อ feature ของแต่ละฟังก์ชัน (ใช้เติม NaN เมื่อ window คำนวณไม่ได้ เช่น สัญญาณคงที่)"""
    key = (name, fs, ch)
    if key not in _TEMPLATES:
        if name == "tsa":
            _TEMPLATES[key] = TSA_KEYS
        else:
            demo = np.random.default_rng(0).standard_normal(max(2048, SP_N))
            with np.errstate(all="ignore"):
                _TEMPLATES[key] = list(_call(name, demo, fs, rpm, ch, {"res_var": [], "res_var0": None}))
    return _TEMPLATES[key]


def domain_funcs(domains=None) -> list:
    """ฟังก์ชันที่ต้องเรียกสำหรับ domain ที่เลือก ("all" = ทุก domain)"""
    domains = DOMAINS if domains is None else domains
    if "all" in domains:
        domains = list(DOMAIN_FUNCS)
    return [f for d in DOMAIN_FUNCS if d in domains for f in DOMAIN_FUNCS[d]]


def compute_features(seg: np.ndarray, fs: float, rpm: float, ch: str, tsa_state: dict, domains=None) -> dict:
    """feature ทั้งหมดของ 1 window (ไม่มี prefix ช่อง) ฟังก์ชันไหนคำนวณไม่ได้ให้เป็น NaN"""
    feats = {}
    with np.errstate(all="ignore"):              # window ที่ค่าคงที่ -> หารศูนย์ได้ NaN/inf (03.py ตัดทิ้ง)
        for name in domain_funcs(domains):
            try:
                feats.update(_call(name, seg, fs, rpm, ch, tsa_state))
            except (ValueError, np.linalg.LinAlgError, FloatingPointError, IndexError, ZeroDivisionError):
                feats.update(dict.fromkeys(_template(name, fs, rpm, ch), np.nan))
    return feats


def main():
    raw_name = sys.argv[1] if len(sys.argv) > 1 else RAW_FILE
    if not raw_name.endswith(".csv"):
        raw_name += ".csv"
    raw_file = RAW_DIR / raw_name
    if not raw_file.exists():
        have = ", ".join(sorted(p.name for p in RAW_DIR.glob("*.csv") if not p.stem.endswith("_info")))
        raise FileNotFoundError(f"ไม่พบ {raw_file}\nไฟล์ที่มีใน raw: {have or '-'} (ให้รัน 01.py ก่อน)")
    stem = raw_file.stem                                 # เช่น 20240527_CSPEED
    ch = stem.split("_")[-1]                             # เช่น CSPEED (ใช้นำหน้าชื่อคอลัมน์)

    signals = {ch: pd.read_csv(raw_file)}
    n_points = len(signals[ch])
    t = signals[ch]["time"].to_numpy()
    fs = 1 / np.median(np.diff(t))

    size = window_size(n_points, fs)
    starts = window_starts(n_points, size, OVERLAP)

    print(f"ไฟล์: {raw_file.name} (ช่อง {ch}) | {n_points:,} จุด | fs = {fs:,.3g} Hz")
    print(f"Window = {size:,} จุด ({size / fs:.2f} s"
          + (f", {WINDOW_FRACTION:.0%} ของสัญญาณ" if WINDOW_FRACTION else "")
          + f"), OVERLAP = {OVERLAP:.0%} -> {len(starts)} windows")
    print(f"Threshold mode = {THRESHOLD_MODE} (Willison τ={WAMP_P}, SSC τ={SSC_P})")
    rpm = read_rpm(stem, ch)
    bearing = BEARING_FOR_CH.get(ch, ch)
    print(f"rpm = {rpm:.0f} (1X = {rpm / 60:.2f} Hz), bearing = {bearing if bearing in BEARINGS else '-'}"
          if not np.isnan(rpm) else "ไม่พบ rpm -> TSA ใช้ " + (f"TSA_PERIOD_S = {TSA_PERIOD_S} s" if TSA_PERIOD_S
                                    else "คาบจาก autocorrelation ของแต่ละ window") + ", CF1–CF10 จะเป็น NaN")
    print(f"DOMAINS = {DOMAINS}")
    if pywt is None:
        print("ไม่พบ PyWavelets -> ข้าม TF1–TF9 และใช้ thresholding บนสัญญาณตรง ๆ (ติดตั้ง: pip install PyWavelets)")

    tsa_state = {"res_var": [], "res_var0": None}
    rows, skipped = [], 0
    for s in starts:
        e = s + size
        segs = {ch: df["value"].to_numpy(dtype=float)[s:e] for ch, df in signals.items()}
        if any(np.isnan(seg).mean() > MAX_MISSING for seg in segs.values()):
            skipped += 1
            continue
        row = {"window": len(rows), "start_idx": int(s), "t_start": t[s], "t_end": t[e - 1]}
        for ch, seg in segs.items():
            feats = compute_features(seg, fs, rpm, ch, tsa_state)
            row.update({f"{ch}_{k}": v for k, v in feats.items()})
        rows.append(row)
        print(f"  window {row['window']:>3} เสร็จ", end="\r")

    result = pd.DataFrame(rows)
    meta_cols = ["window", "start_idx", "t_start", "t_end"]
    pd.set_option("display.width", 140, "display.max_rows", 200)
    print(f"\nได้ {len(result)} windows (ข้าม {skipped})")

    # ---------- ตาราง feature -> domain -> category -> กลุ่ม ----------
    feat_cols = [c for c in result.columns if c not in meta_cols]
    groups = pd.DataFrame([(c, *feature_group(c)) for c in feat_cols],
                          columns=["feature", "id", "domain", "category", "group"])
    groups["group"] = pd.Categorical(groups["group"], GROUP_ORDER, ordered=True)
    groups = groups.sort_values("group", kind="stable")
    groups.to_csv(OUT_DIR / f"{stem}_feature_groups.csv", index=False)

    # ---------- บันทึกแยกตาม domain ----------
    for name, pattern in DOMAIN_PATTERNS.items():
        if name not in DOMAINS:
            continue
        cols = [c for c in feat_cols if re.match(pattern, c)]
        out_csv = OUT_DIR / f"{stem}_{name}_features.csv"
        result[meta_cols + cols].to_csv(out_csv, index=False)
        g = groups[groups["feature"].isin(cols)]
        print(f"\n{'=' * 60}\n{name.upper().replace('_', '-')} DOMAIN: {len(cols)} features -> {out_csv.name}\n{'=' * 60}")
        if name == "all":                        # ชุดรวม: แสดงแค่จำนวนต่อกลุ่ม (ค่าสถิติแสดงแล้วในแต่ละ domain)
            print(g.groupby(["domain", "category", "group"], sort=False, observed=True).size().to_string())
            continue
        for grp in GROUP_ORDER:
            sub = g[g["group"] == grp]
            if sub.empty:
                continue
            print(f"\n[{grp}] {len(sub)} features")
            print(result[sub["feature"]].describe().T[["mean", "std", "min", "max"]].round(5))


if __name__ == "__main__":
    main()
"""
00.py - สำรวจชุดข้อมูลที่เลือกจาก raw แล้วสร้างตารางและรูป (ไม่แปลงไฟล์)

Input : ไฟล์เดียวจาก FE/output/raw/ (จาก 01.py) เช่น 97_DE.csv, 294_BA.csv
        และไฟล์ .mat ต้นทางใน FE/dataset/ เช่น 294.mat
Output: FE/output/info/mat_files.csv        ตารางระดับไฟล์ (1 แถว = 1 ไฟล์)
        FE/output/info/mat_variables.csv    ตารางระดับตัวแปร (1 แถว = 1 ตัวแปรในไฟล์)
        FE/output/info/mat_preview.csv      ค่า N จุดแรกของทุกช่องสัญญาณ
        FE/output/info/mat_overview.png     ตารางสรุปเป็นรูปภาพ (ใช้ใส่สไลด์/รายงาน)
        FE/pict/1a_<STEM>_<CH>_original.png  รูปที่ 1a: ข้อมูลตั้งต้นใน .mat ของช่องที่เลือก (แกน x = ลำดับจุด)
        FE/pict/1b_<STEM>_<CH>_converted.png รูปที่ 1b: ข้อมูลที่แปลงแล้ว raw/<STEM>_<CH>.csv (แกน x = เวลา)
        FE/pict/2a_<STEM>_<CH>_fft.png       รูปที่ 2a: Frequency domain - สเปกตรัม FFT (ทั้งย่าน + ขยายย่านต่ำ, เส้น 1X 2X 3X)
        FE/pict/2b_<STEM>_<CH>_envelope.png  รูปที่ 2b: Envelope - สัญญาณกับ envelope + envelope spectrum (เส้น BPFO BPFI BSF FTF)
        FE/pict/2c_<STEM>_<CH>_stft.png      รูปที่ 2c: Time-frequency - spectrogram (STFT)
        FE/pict/2d_<STEM>_<CH>_wavelet.png   รูปที่ 2d: Time-frequency - CWT scalogram + พลังงาน wavelet packet 8 ย่าน
        FE/pict/3a_<STEM>_<CH>_feature_summary.png ตารางที่ 3a: จำนวน feature ต่อกลุ่ม หลังสกัด (02) และหลังคัดกรอง (03)
        FE/pict/3b_<STEM>_<CH>_feature_values.png  ตารางที่ 3b: ค่า feature ตัวแรกของแต่ละกลุ่ม ในแต่ละ window
        FE/pict/4a–4d_<STEM>_<CH>_top10_<ชุด>.png    ตารางที่ 4: Top 10 จาก 04.py (time, frequency, time_frequency, all)
        (ตาราง 3–4 ต้องรัน 02.py, 03.py, 04.py ของไฟล์เดียวกันก่อน และบันทึกเป็น .csv คู่กันใน pict)
        FE/output/info/raw_csv_files.csv    ตารางไฟล์ raw CSV จาก 01.py (output/raw/<STEM>_<CH>.csv)
        FE/output/info/raw_csv_head.csv     N แถวแรกของแต่ละไฟล์ raw CSV

วิธีเลือกไฟล์:
  แก้ RAW_FILE ด้านล่าง เช่น "294_BA.csv" หรือระบุตอนรัน:  python 00.py 294_BA
  ตาราง .mat แสดงทุกตัวแปรของไฟล์ต้นทาง (เช่น 294.mat) ส่วนรูปแสดงเฉพาะช่องที่เลือก (เช่น BA)
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import hilbert, stft

try:
    import pywt                                  # pip install PyWavelets (ใช้กับรูป 2d)
except ImportError:
    pywt = None

# ---------------- ตั้งค่า ----------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
RAW_DIR = BASE_DIR / "output" / "raw"     # ไฟล์ที่ได้จาก 01.py
OUT_DIR = BASE_DIR / "output" / "info"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PICT_DIR = BASE_DIR / "pict"                # โฟลเดอร์เก็บรูป
PICT_DIR.mkdir(parents=True, exist_ok=True)

RAW_FILE = "294_BA.csv"     # เลือก 1 ไฟล์ใน output/raw เช่น "97_DE.csv", "97_FE.csv", "294_BA.csv"
FS_DEFAULT = 12_000         # Hz (ต้องตรงกับ 01.py)
FS_MAP = {}                 # sampling rate รายไฟล์ เช่น {"122": 48_000}
PREVIEW_N = 5               # จำนวนจุดแรกที่แสดงในตาราง preview
PLOT_RAW = True             # วาดรูปที่ 1: ข้อมูลตั้งต้น (.mat) และข้อมูลที่แปลงแล้ว (raw CSV) แยกกัน ของช่องที่เลือก
SHOW_RAW_CSV = True         # แสดงตารางไฟล์ raw CSV (ต้องรัน 01.py ก่อน)
ZOOM_S = 0.1                # ความยาวช่วงขยาย (วินาที) ทางขวาของกราฟ เช่น 0.1 s ≈ 3 รอบที่ 1797 rpm

# ---- รูปที่ 2: หลัง transform (ค่าเดียวกับ 02.py) ----
PLOT_TRANSFORM = True       # วาดรูปที่ 2a–2d
FFT_FMAX = 1000             # Hz ช่วงขยายของสเปกตรัม FFT (รูป 2a ขวา)
ENV_FMAX = 500              # Hz ช่วงของ envelope spectrum (รูป 2b)
STFT_NPERSEG = 256          # ความยาวช่วงย่อยของ STFT (รูป 2c)
WP_WAVELET, WP_LEVEL = "db4", 3   # wavelet packet (รูป 2d ขวา)
CWT_WAVELET = "morl"        # wavelet ของ CWT (รูป 2d ซ้าย, ใช้ช่วง ZOOM_S แรก)
BEARINGS = {                # ตัวคูณของความถี่หมุน (fr = rpm/60) ตาราง bearing ของ CWRU
    "DE": {"BPFO": 3.5848, "BPFI": 5.4152, "BSF": 4.7135, "FTF": 0.39828},  # SKF 6205-2RS JEM
    "FE": {"BPFO": 3.0530, "BPFI": 4.9469, "BSF": 3.9874, "FTF": 0.3817},   # SKF 6203-2RS JEM
}
BEARING_FOR_CH = {"BA": "DE"}

# ---- ตารางที่ 3–4: ผลจาก 02–04 ----
PLOT_TABLES = True          # สร้างตารางที่ 3 (หลัง feature extraction) และ 4 (Top 10)
FEAT_DIR = BASE_DIR / "output" / "features"
SEL_DIR = BASE_DIR / "output" / "selection"
RANK_DIR = BASE_DIR / "output" / "ranking"
FEATURE_SETS = {"time": "Time domain", "frequency": "Frequency domain",
                "time_frequency": "Time-frequency domain", "all": "All domain"}
VALUE_WINDOWS = 5           # จำนวน window ที่แสดงในตาราง 3b

CHANNEL_NAMES = {"DE": "Drive End", "FE": "Fan End", "BA": "Base"}


def load_mat(path: Path) -> tuple[dict, str]:
    try:
        raw = loadmat(path)
    except Exception as e:
        raise ValueError(f"อ่านไฟล์ไม่ได้: {path.name} (อาจเป็นไฟล์ที่บันทึกจากหน้าเว็บเป็นข้อความ "
                         "ให้ดาวน์โหลดใหม่ด้วย 'Save link as...')") from e
    header = raw.get("__header__", b"")
    header = header.decode(errors="ignore") if isinstance(header, bytes) else str(header)
    return {k: v for k, v in raw.items() if not k.startswith("__")}, header


def var_kind(key: str) -> str:
    if key.endswith("_time"):
        return "signal"
    if key.endswith("RPM"):
        return "rpm"
    return "other"


def inspect(stem: str, sel_ch: str) -> tuple[dict, list, dict]:
    path = DATA_DIR / f"{stem}.mat"
    if not path.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์: {path}")
    fs = FS_MAP.get(stem, FS_DEFAULT)
    data, header = load_mat(path)

    rpm_key = next((k for k in data if k.endswith("RPM")), None)
    rpm = float(data[rpm_key].ravel()[0]) if rpm_key else np.nan

    rows, preview, channels, signals = [], {}, [], {}
    for key, arr in data.items():
        kind = var_kind(key)
        row = {"file": path.name, "variable": key, "kind": kind,
               "shape": "x".join(map(str, arr.shape)), "dtype": str(arr.dtype)}
        if kind == "signal":
            ch = key.split("_")[-2]
            x = arr.ravel().astype(float)
            row.update({"channel": ch, "position": CHANNEL_NAMES.get(ch, ch),
                        "n_points": len(x), "fs_hz": fs, "duration_s": round(len(x) / fs, 3),
                        "min": x.min(), "max": x.max(), "mean": x.mean(),
                        "std": x.std(), "rms": np.sqrt((x ** 2).mean())})
            if ch in channels:
                row["note"] = f"ช่อง {ch} ซ้ำ (01.py ใช้ตัวแรก)"
            else:
                channels.append(ch)
                preview[f"{stem}_{ch}"] = x[:PREVIEW_N]
                if ch == sel_ch:
                    signals[key] = x
        elif kind == "rpm":
            row.update({"value": float(arr.ravel()[0])})
        rows.append(row)

    file_row = {"file": path.name, "size_kb": round(path.stat().st_size / 1024, 1),
                "n_variables": len(data), "channels": ", ".join(channels) or "-",
                "rpm": rpm, "fs_hz": fs,
                "n_points": max((r.get("n_points", 0) for r in rows), default=0),
                "duration_s": max((r.get("duration_s", 0) for r in rows), default=0),
                "header": header.split(",")[0].strip()}
    if PLOT_RAW and signals:
        rpm_txt = f", RPM = {rpm:.0f}" if not np.isnan(rpm) else ""
        series = {k: (np.arange(len(x)), x) for k, x in signals.items()}
        plot_signals(series, f"{stem}.mat - original data (variables in .mat{rpm_txt})",
                     "Sample index", int(ZOOM_S * fs), PICT_DIR / f"1a_{stem}_{sel_ch}_original.png")
    return file_row, rows, preview


def plot_signals(series: dict, title: str, xlabel: str, n_zoom: int, path: Path):
    """แถวละ 1 สัญญาณ: ซ้าย = ทั้งสัญญาณ, ขวา = n_zoom จุดแรก (แถบสีส้มในกราฟซ้าย)"""
    n = len(series)
    fig, axes = plt.subplots(n, 2, figsize=(12, 2.2 * n + 0.9), squeeze=False,
                             gridspec_kw={"width_ratios": [3, 1]})
    for i, (label, (xa, y)) in enumerate(series.items()):
        nz = min(len(y), max(n_zoom, 2))
        ax_full, ax_zoom = axes[i]
        ax_full.plot(xa, y, lw=0.3)
        ax_full.axvspan(xa[0], xa[nz - 1], color="orange", alpha=0.3)
        ax_full.set_ylabel(label, fontsize=9)
        ax_full.set_xlim(xa[0], xa[-1])
        ax_zoom.plot(xa[:nz], y[:nz], lw=0.8)
        ax_zoom.set_xlim(xa[0], xa[nz - 1])
        ax_zoom.set_ylim(ax_full.get_ylim())
        for ax in (ax_full, ax_zoom):
            ax.grid(alpha=0.3)
    axes[0, 0].set_title("Full signal")
    axes[0, 1].set_title(f"Zoom: first {nz:,} points")
    axes[-1, 0].set_xlabel(xlabel)
    axes[-1, 1].set_xlabel(xlabel)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_converted(raw_file: Path) -> str:
    """รูปที่ 1b: ไฟล์ raw/<stem>_<CH>.csv ที่เลือก (แกน x = เวลา)"""
    df = pd.read_csv(raw_file)
    t, v = df["time"].to_numpy(), df["value"].to_numpy(dtype=float)
    fs = 1 / np.median(np.diff(t))
    ch = raw_file.stem.split("_")[-1]
    out = PICT_DIR / f"1b_{raw_file.stem}_converted.png"
    plot_signals({f"value\n({CHANNEL_NAMES.get(ch, ch)})": (t, v)},
                 f"{raw_file.name} - converted data (columns: time, value | fs = {fs:,.0f} Hz)",
                 "Time (s)", round(ZOOM_S * fs), out)
    return out.name


def read_rpm(stem: str, ch: str) -> float:
    info = RAW_DIR / f"{stem}_info.csv"
    if info.exists():
        df = pd.read_csv(info)
        row = df[df["channel"] == ch]
        if len(row) and not pd.isna(row["rpm"].iloc[0]):
            return float(row["rpm"].iloc[0])
    return np.nan


def mark(ax, freqs: dict, colors=("tab:red", "tab:green", "tab:purple", "tab:brown")):
    """เส้นแนวตั้งที่ความถี่เฉพาะ พร้อมชื่อใน legend"""
    for (name, fq), c in zip(freqs.items(), colors * 3):
        if not np.isnan(fq):
            ax.axvline(fq, color=c, ls="--", lw=0.9, label=f"{name} = {fq:.1f} Hz")


def plot_transforms(raw_file: Path) -> list:
    """รูปที่ 2: สัญญาณที่เลือกหลัง transform แยกไฟล์ละรูป"""
    df = pd.read_csv(raw_file)
    t, x = df["time"].to_numpy(), df["value"].to_numpy(dtype=float)
    x = x[~np.isnan(x)]
    fs = 1 / np.median(np.diff(t))
    stem, ch = raw_file.stem.rsplit("_", 1)
    tag = raw_file.stem
    rpm = read_rpm(stem, ch)
    fr = rpm / 60 if not np.isnan(rpm) else np.nan
    mult = BEARINGS.get(BEARING_FOR_CH.get(ch, ch), {})
    info = f"{raw_file.name} | fs = {fs:,.0f} Hz" + (f" | {rpm:.0f} rpm (1X = {fr:.2f} Hz)" if not np.isnan(fr) else "")
    saved = []

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(PICT_DIR / name, dpi=130)
        plt.close(fig)
        saved.append(name)

    # ---------- 2a FFT ----------
    xc = x - x.mean()
    f = np.fft.rfftfreq(len(xc), d=1 / fs)
    Y = np.abs(np.fft.rfft(xc)) * 2 / len(xc)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [3, 2]})
    a1.plot(f, Y, lw=0.4)
    a1.axvspan(0, FFT_FMAX, color="orange", alpha=0.25)
    a1.set(xlim=(0, fs / 2), title="Full band (0 - fs/2)", xlabel="Frequency (Hz)", ylabel="Amplitude")
    m = f <= FFT_FMAX
    a2.plot(f[m], Y[m], lw=0.6)
    mark(a2, {"1X": fr, "2X": 2 * fr, "3X": 3 * fr})
    a2.set(xlim=(0, FFT_FMAX), title=f"Zoom: 0 - {FFT_FMAX} Hz", xlabel="Frequency (Hz)")
    if not np.isnan(fr):
        a2.legend(fontsize=8, loc="upper right")
    for ax in (a1, a2):
        ax.grid(alpha=0.3)
    fig.suptitle(f"Frequency domain - FFT amplitude spectrum ({info})")
    save(fig, f"2a_{tag}_fft.png")

    # ---------- 2b Envelope ----------
    env = np.abs(hilbert(xc))
    nz = int(ZOOM_S * fs)
    e = env - env.mean()
    fe = np.fft.rfftfreq(len(e), d=1 / fs)
    E = np.abs(np.fft.rfft(e)) * 2 / len(e)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.2))
    tz = np.arange(nz) / fs
    a1.plot(tz, xc[:nz], lw=0.5, label="signal")
    a1.plot(tz, env[:nz], lw=1.0, color="tab:red", label="envelope (Hilbert)")
    a1.set(xlim=(0, tz[-1]), title=f"Signal and envelope: first {ZOOM_S} s", xlabel="Time (s)", ylabel="Amplitude")
    a1.legend(fontsize=8, loc="upper right")
    m = (fe > 0) & (fe <= ENV_FMAX)
    a2.plot(fe[m], E[m], lw=0.7)
    if mult and not np.isnan(fr):
        mark(a2, {k: v * fr for k, v in mult.items()})
        a2.legend(fontsize=8, loc="upper right", title=f"bearing {BEARING_FOR_CH.get(ch, ch)}", title_fontsize=8)
    a2.set(xlim=(0, ENV_FMAX), title=f"Envelope spectrum: 0 - {ENV_FMAX} Hz", xlabel="Frequency (Hz)")
    for ax in (a1, a2):
        ax.grid(alpha=0.3)
    fig.suptitle(f"Envelope - Hilbert transform ({info})")
    save(fig, f"2b_{tag}_envelope.png")

    # ---------- 2c STFT ----------
    fs_, ts_, Z = stft(xc, fs=fs, nperseg=STFT_NPERSEG)
    S = 20 * np.log10(np.abs(Z) + 1e-12)
    fig, ax = plt.subplots(figsize=(14, 4.6))
    im = ax.pcolormesh(ts_, fs_, S, shading="auto", cmap="viridis", vmin=np.percentile(S, 5), vmax=S.max())
    ax.set(title=f"Spectrogram (STFT, nperseg = {STFT_NPERSEG})", xlabel="Time (s)", ylabel="Frequency (Hz)")
    fig.colorbar(im, ax=ax, label="Magnitude (dB)")
    fig.suptitle(f"Time-frequency - STFT ({info})")
    save(fig, f"2c_{tag}_stft.png")

    # ---------- 2d Wavelet ----------
    if pywt is None:
        print("ไม่พบ PyWavelets -> ข้ามรูป 2d (ติดตั้ง: pip install PyWavelets)")
        return saved
    seg = xc[:nz]
    freqs_cwt = np.geomspace(50, fs / 2 * 0.95, 96)
    scales = pywt.central_frequency(CWT_WAVELET) * fs / freqs_cwt
    coef, fq = pywt.cwt(seg, scales, CWT_WAVELET, sampling_period=1 / fs)
    wp = pywt.WaveletPacket(xc, WP_WAVELET, mode="symmetric", maxlevel=WP_LEVEL)
    energy = np.array([(node.data ** 2).sum() for node in wp.get_level(WP_LEVEL, "freq")])
    ratio = energy / energy.sum()
    nb = 2 ** WP_LEVEL
    bw = fs / 2 / nb
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [3, 2]})
    im = a1.pcolormesh(tz, fq, np.abs(coef), shading="auto", cmap="viridis")
    a1.set(yscale="log", title=f"CWT scalogram ({CWT_WAVELET}): first {ZOOM_S} s", xlabel="Time (s)", ylabel="Frequency (Hz)")
    fig.colorbar(im, ax=a1, label="|coefficient|")
    a2.bar(range(1, nb + 1), ratio)
    a2.set_xticks(range(1, nb + 1), [f"{i * bw / 1000:.2g}-{(i + 1) * bw / 1000:.2g}" for i in range(nb)], fontsize=8)
    a2.set(title=f"Wavelet packet energy ratio ({WP_WAVELET}, level {WP_LEVEL})", xlabel="Band (kHz)", ylabel="Energy ratio")
    a2.grid(alpha=0.3, axis="y")
    fig.suptitle(f"Time-frequency - Wavelet ({info})")
    save(fig, f"2d_{tag}_wavelet.png")
    return saved


def render_table(df: pd.DataFrame, title: str, path: Path, col_w: list = None, bold_rows=()):
    """วาด DataFrame เป็นรูปตาราง (หัวตารางสีเข้ม, แถวใน bold_rows ตัวหนา)"""
    n_r, n_c = df.shape
    col_w = col_w or [1.0] * n_c
    head_lines = max(str(c).count("\n") + 1 for c in df.columns)
    units = n_r + head_lines                            # ความสูงเป็นจำนวนบรรทัด
    fig, ax = plt.subplots(figsize=(max(6.0, 1.6 * sum(col_w)), 0.36 * units + 0.5))
    ax.axis("off")
    tbl = ax.table(cellText=df.values, colLabels=df.columns, cellLoc="center",
                   colWidths=[w / sum(col_w) for w in col_w], bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cccccc")
        cell.set_height((head_lines if r == 0 else 1) / units)
        if r == 0:
            cell.set_text_props(weight="bold", color="white")
            cell.set_facecolor("#333333")
        elif r - 1 in bold_rows:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#eeeeee")
    ax.set_title(title, loc="left", fontsize=12, pad=10)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def short(col: str) -> str:
    """FE_T4_rms -> T4_rms (ตัดชื่อช่องออก)"""
    return col.split("_", 1)[1]


def feature_tables(tag: str) -> list:
    """ตารางที่ 3: ผลหลัง feature extraction (02) และหลังคัดกรอง (03)"""
    groups_csv = FEAT_DIR / f"{tag}_feature_groups.csv"
    if not groups_csv.exists():
        print(f"ไม่พบ {groups_csv.name} -> ข้ามตารางที่ 3 (ให้รัน 02.py {tag} ก่อน)")
        return []
    groups = pd.read_csv(groups_csv)
    order = list(dict.fromkeys(groups["group"]))
    kept = {}
    for name in FEATURE_SETS:
        f = SEL_DIR / tag / name / f"{tag}_{name}_selected_features.csv"
        kept[name] = set(pd.read_csv(f, nrows=0).columns) if f.exists() else None

    rows = []
    for dom in groups["domain"].unique():
        g_dom = groups[groups["domain"] == dom]
        set_name = {v: k for k, v in FEATURE_SETS.items()}[dom]
        for grp in [g for g in order if g in set(g_dom["group"])]:
            feats = set(g_dom.loc[g_dom["group"] == grp, "feature"])
            k_dom = len(feats & kept[set_name]) if kept[set_name] is not None else "-"
            k_all = len(feats & kept["all"]) if kept["all"] is not None else "-"
            rows.append([dom, grp, len(feats), k_dom, k_all])
        rows.append([dom, "รวม", len(g_dom),
                     sum(r[3] for r in rows if r[0] == dom and r[1] != "รวม") if kept[set_name] is not None else "-",
                     sum(r[4] for r in rows if r[0] == dom and r[1] != "รวม") if kept["all"] is not None else "-"])
    total = [r for r in rows if r[1] == "รวม"]
    rows.append(["All domain", "รวมทั้งหมด", sum(r[2] for r in total),
                 sum(r[3] for r in total) if kept["time"] is not None else "-",
                 sum(r[4] for r in total) if kept["all"] is not None else "-"])
    summ = pd.DataFrame(rows, columns=["Domain", "Group", "Extracted (02)", "Kept: per domain (03)", "Kept: all domain (03)"])
    summ.to_csv(PICT_DIR / f"3a_{tag}_feature_summary.csv", index=False)
    bold = [i for i, r in enumerate(rows) if r[1] in ("รวม", "รวมทั้งหมด")]
    render_table(summ.replace({"รวม": "Total", "รวมทั้งหมด": "Grand total"}),
                 f"{tag}: features after extraction and selection", PICT_DIR / f"3a_{tag}_feature_summary.png",
                 [2.2, 2.4, 1.4, 1.8, 1.8], bold)

    # 3b: ค่า feature ตัวแรกของแต่ละกลุ่ม ในแต่ละ window
    allf = pd.read_csv(FEAT_DIR / f"{tag}_all_features.csv")
    first = [groups.loc[groups["group"] == g, "feature"].iloc[0] for g in order]
    vals = allf[["window", "t_start"] + first].head(VALUE_WINDOWS).copy()
    vals.to_csv(PICT_DIR / f"3b_{tag}_feature_values.csv", index=False)
    shown = vals.copy()
    shown["t_start"] = shown["t_start"].map(lambda v: f"{v:.2f}")
    for c in first:
        shown[c] = shown[c].map(lambda v: f"{v:.4g}")
    shown.columns = ["Window", "t start (s)"] + [f"{short(c)}\n({g})" for c, g in zip(first, order)]
    render_table(shown, f"{tag}: feature values (first feature of each group, first {VALUE_WINDOWS} windows)",
                 PICT_DIR / f"3b_{tag}_feature_values.png", [0.8, 1.0] + [1.7] * len(first))
    return [f"3a_{tag}_feature_summary.png", f"3b_{tag}_feature_values.png"]


def top10_tables(tag: str) -> list:
    """ตารางที่ 4: Top 10 จาก 04.py แยกตามชุด"""
    groups_csv = FEAT_DIR / f"{tag}_feature_groups.csv"
    grp = pd.read_csv(groups_csv).set_index("feature")["group"] if groups_csv.exists() else pd.Series(dtype=str)
    saved = []
    for letter, (name, label) in zip("abcd", FEATURE_SETS.items()):
        top_csv = RANK_DIR / tag / name / f"{tag}_{name}_top10.csv"
        sc_csv = RANK_DIR / tag / name / f"{tag}_{name}_scores.csv"
        if not top_csv.exists():
            print(f"ไม่พบ {top_csv.name} -> ข้ามตาราง 4{letter} (ให้รัน 04.py {tag} ก่อน)")
            continue
        top = pd.read_csv(top_csv)
        sc = pd.read_csv(sc_csv).set_index("feature")
        t = pd.DataFrame({
            "Rank": top["overall_rank"],
            "Feature": top["feature"].map(short),
            "Group": top["feature"].map(grp).fillna("-"),
            "LS": top["feature"].map(sc["LS"]).map("{:.3f}".format),
            "MON": top["feature"].map(sc["MON"]).map("{:.3f}".format),
            "TRD": top["feature"].map(sc["TRD"]).map("{:.3f}".format),
            "ROB": top["feature"].map(sc["ROB"]).map("{:.3f}".format),
            "Mean rank": top["overall"].map("{:.2f}".format),
        })
        t.to_csv(PICT_DIR / f"4{letter}_{tag}_top10_{name}.csv", index=False)
        render_table(t, f"{tag}: Top 10 - {label}", PICT_DIR / f"4{letter}_{tag}_top10_{name}.png",
                     [0.6, 2.6, 2.0, 0.8, 0.8, 0.8, 0.8, 1.0])
        saved.append(f"4{letter}_{tag}_top10_{name}.png")
    return saved


def save_png(files: pd.DataFrame, variables: pd.DataFrame, path: Path):
    sig = variables[variables["kind"] == "signal"].copy()
    tbl1 = files[["file", "channels", "rpm", "fs_hz", "n_points", "duration_s"]].copy()
    tbl1["rpm"] = tbl1["rpm"].map(lambda v: "-" if pd.isna(v) else f"{v:.0f}")
    tbl1["n_points"] = tbl1["n_points"].map("{:,}".format)
    tbl2 = sig[["file", "variable", "position", "n_points", "min", "max", "mean", "rms"]].copy()
    tbl2["n_points"] = tbl2["n_points"].map(lambda v: f"{int(v):,}")
    for c in ["min", "max", "mean", "rms"]:
        tbl2[c] = tbl2[c].map("{:.4f}".format)

    h = 0.35 * (len(tbl1) + len(tbl2)) + 2.0
    fig, axes = plt.subplots(2, 1, figsize=(11, h),
                             gridspec_kw={"height_ratios": [len(tbl1) + 1, len(tbl2) + 1]})
    for ax, df, title in [(axes[0], tbl1, "File summary"), (axes[1], tbl2, "Signal variables")]:
        ax.axis("off")
        t = ax.table(cellText=df.values, colLabels=df.columns, loc="center", cellLoc="center")
        t.auto_set_font_size(False)
        t.set_fontsize(9)
        t.scale(1, 1.3)
        for (r, _), cell in t.get_celld().items():
            if r == 0:
                cell.set_text_props(weight="bold")
                cell.set_facecolor("#eeeeee")
        ax.set_title(title, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def inspect_raw_csv(stems: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """อ่าน output/raw/<stem>_<CH>.csv ของ stem ที่เลือก (ไม่รวม _info.csv)"""
    rows, heads = [], []
    for stem in stems:
        for f in sorted(RAW_DIR.glob(f"{stem}_*.csv")):
            if f.stem.endswith("_info"):
                continue
            df = pd.read_csv(f)
            t, x = df["time"].to_numpy(), df["value"].to_numpy()
            dt = np.diff(t[:1000]).mean() if len(t) > 1 else np.nan
            rows.append({"file": f.name, "source": f"{stem}.mat", "channel": f.stem.split("_")[-1],
                         "rows": len(df), "columns": ", ".join(df.columns),
                         "t_start": t[0], "t_end": t[-1],
                         "fs_hz": round(1 / dt) if dt and not np.isnan(dt) else np.nan,
                         "missing": int(df["value"].isna().sum()),
                         "min": np.nanmin(x), "max": np.nanmax(x), "mean": np.nanmean(x),
                         "rms": np.sqrt(np.nanmean(x ** 2)),
                         "size_kb": int(round(f.stat().st_size / 1024))})
            h = df.head(PREVIEW_N).copy()
            h.insert(0, "file", f.name)
            heads.append(h)
    return pd.DataFrame(rows), (pd.concat(heads, ignore_index=True) if heads else pd.DataFrame())


def main():
    raw_name = sys.argv[1] if len(sys.argv) > 1 else RAW_FILE
    if not raw_name.endswith(".csv"):
        raw_name += ".csv"
    raw_file = RAW_DIR / raw_name
    if not raw_file.exists():
        have = ", ".join(sorted(p.name for p in RAW_DIR.glob("*.csv") if not p.stem.endswith("_info")))
        raise FileNotFoundError(f"ไม่พบ {raw_file}\nไฟล์ที่มีใน raw: {have or '-'} (ให้รัน 01.py ก่อน)")
    stem, sel_ch = raw_file.stem.rsplit("_", 1)          # เช่น 294_BA -> "294", "BA"
    stems = [stem]
    print(f"ชุดข้อมูลที่เลือก: {raw_file.name} (ไฟล์ต้นทาง {stem}.mat, ช่อง {sel_ch})")

    files, variables, preview = [], [], {}
    f, v, p = inspect(stem, sel_ch)
    files.append(f)
    variables += v
    preview.update(p)

    files = pd.DataFrame(files)
    variables = pd.DataFrame(variables)
    cols = ["file", "variable", "kind", "channel", "position", "shape", "dtype", "n_points",
            "fs_hz", "duration_s", "min", "max", "mean", "std", "rms", "value", "note"]
    variables = variables.reindex(columns=[c for c in cols if c in variables.columns])
    for c in ["n_points", "fs_hz"]:
        variables[c] = variables[c].astype("Int64")
    preview = pd.DataFrame(preview)
    preview.insert(0, "index", range(len(preview)))

    files.to_csv(OUT_DIR / "mat_files.csv", index=False)
    variables.to_csv(OUT_DIR / "mat_variables.csv", index=False)
    preview.to_csv(OUT_DIR / "mat_preview.csv", index=False)
    save_png(files, variables, OUT_DIR / "mat_overview.png")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print("\n" + "=" * 70 + "\nตารางที่ 1: ข้อมูลระดับไฟล์\n" + "=" * 70)
    print(files.drop(columns="header").to_string(index=False))
    print("\n" + "=" * 70 + "\nตารางที่ 2: ตัวแปรในไฟล์\n" + "=" * 70)
    show = [c for c in ["file", "variable", "kind", "position", "shape", "n_points",
                        "duration_s", "min", "max", "mean", "rms", "value", "note"] if c in variables]
    print(variables[show].astype(object).where(variables[show].notna(), "-")
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n" + "=" * 70 + f"\nตารางที่ 3: ค่า {PREVIEW_N} จุดแรกของแต่ละช่องใน .mat\n" + "=" * 70)
    print(preview.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    if SHOW_RAW_CSV:
        raw_files, raw_head = inspect_raw_csv(stems)
        raw_files = raw_files[raw_files["file"] == raw_file.name] if len(raw_files) else raw_files
        raw_head = raw_head[raw_head["file"] == raw_file.name] if len(raw_head) else raw_head
        print("\n" + "=" * 70 + "\nตารางที่ 4: ไฟล์ raw CSV (output/raw จาก 01.py)\n" + "=" * 70)
        if raw_files.empty:
            print(f"ไม่พบไฟล์ใน {RAW_DIR} ให้รัน 01.py ก่อน")
        else:
            raw_files.to_csv(OUT_DIR / "raw_csv_files.csv", index=False)
            raw_head.to_csv(OUT_DIR / "raw_csv_head.csv", index=False)
            print(raw_files.drop(columns=["source", "columns"]).to_string(
                index=False, float_format=lambda v: f"{v:.4f}"))
            print(f"\nคอลัมน์ในไฟล์: {raw_files['columns'].iloc[0]}")
            print("\n" + "=" * 70 + f"\nตารางที่ 5: {PREVIEW_N} แถวแรกของแต่ละไฟล์ raw CSV\n" + "=" * 70)
            for name, g in raw_head.groupby("file", sort=False):
                print(f"\n{name}")
                print(g.drop(columns="file").to_string(index=False, float_format=lambda v: f"{v:.6f}"))

    if PLOT_RAW:
        conv = plot_converted(raw_file)
        print("\n" + "=" * 70 + "\nรูปที่ 1 (โฟลเดอร์ pict)\n" + "=" * 70)
        print(f"1a ข้อมูลตั้งต้น : 1a_{stem}_{sel_ch}_original.png")
        print(f"1b ข้อมูลที่แปลง: {conv}")
    if PLOT_TRANSFORM:
        names = plot_transforms(raw_file)
        print("\n" + "=" * 70 + "\nรูปที่ 2: หลัง transform (โฟลเดอร์ pict)\n" + "=" * 70)
        for n_, d_ in zip(names, ["Frequency domain (FFT)", "Envelope (Hilbert)", "Time-frequency (STFT)",
                                  "Time-frequency (Wavelet)"]):
            print(f"{n_[:2]} {d_:<26}: {n_}")
    if PLOT_TABLES:
        tag = raw_file.stem
        t3, t4 = feature_tables(tag), top10_tables(tag)
        print("\n" + "=" * 70 + "\nตารางที่ 3–4 (โฟลเดอร์ pict, มี .csv คู่กัน)\n" + "=" * 70)
        for n_ in t3 + t4:
            print(n_)
        if t3:
            print("\n" + pd.read_csv(PICT_DIR / f"3a_{tag}_feature_summary.csv").to_string(index=False))
    print(f"\nตาราง: {OUT_DIR}\nรูป  : {PICT_DIR}")


if __name__ == "__main__":
    main()
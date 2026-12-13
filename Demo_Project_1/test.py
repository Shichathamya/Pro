import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

DATASET_DIR = os.path.join(os.path.dirname(__file__), "Dataset")
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================================================================
# CONFIG
# ==============================================================================
START_DATE = "2020-06-05"   # ← เปลี่ยนวันเริ่มต้นได้

# ==============================================================================
# LOAD
# ==============================================================================
df = pd.read_csv(os.path.join(DATASET_DIR, "Plant_1_Joined.csv"))
df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])
df["DATE"]      = df["DATE_TIME"].dt.date
df["TIME_SLOT"] = (df["DATE_TIME"].dt.hour * 60 +
                   df["DATE_TIME"].dt.minute) // 15

start = pd.Timestamp(START_DATE).date()
all_dates = sorted(df["DATE"].unique())

# ดึง 7 วันจาก START_DATE
target_dates = [d for d in all_dates if d >= start][:7]
df_7 = df[df["DATE"].isin(target_dates)].copy()

n_days = len(target_dates)
print(f"  Start date : {START_DATE}")
print(f"  Days found : {n_days}  ({target_dates[0]} -> {target_dates[-1]})")

# ==============================================================================
# FIGURE 1 — Mean AC per TIME_SLOT รวม 7 วัน (เส้นเดียว)
# ==============================================================================
mean_slot = (df_7.groupby("TIME_SLOT")["AC_POWER"]
             .mean().reset_index())
mean_slot["TIME_LABEL"] = mean_slot["TIME_SLOT"].apply(
    lambda s: f"{(s*15)//60:02d}:{(s*15)%60:02d}"
)

tick_slots  = mean_slot["TIME_SLOT"].iloc[::4].values
tick_labels = mean_slot["TIME_LABEL"].iloc[::4].values

fig1, ax = plt.subplots(figsize=(18, 6))
fig1.suptitle(f"Plant 1 — Mean AC Power  "
              f"({target_dates[0]} to {target_dates[-1]}  |  {n_days} days)",
              fontsize=13, fontweight="bold")

ax.plot(mean_slot["TIME_SLOT"], mean_slot["AC_POWER"],
        color="#4C9BE8", linewidth=2.5)
ax.fill_between(mean_slot["TIME_SLOT"], mean_slot["AC_POWER"],
                alpha=0.15, color="#4C9BE8")

# std band
std_slot = (df_7.groupby("TIME_SLOT")["AC_POWER"].std().reset_index()
            .rename(columns={"AC_POWER":"STD"}))
band = pd.merge(mean_slot, std_slot, on="TIME_SLOT")
ax.fill_between(band["TIME_SLOT"],
                band["AC_POWER"] - band["STD"],
                band["AC_POWER"] + band["STD"],
                alpha=0.1, color="#4C9BE8", label="+-1 std")

ax.set_xticks(tick_slots)
ax.set_xticklabels(tick_labels, rotation=45, fontsize=8)
ax.set_xlabel("Time (HH:MM)")
ax.set_ylabel("Mean AC Power (kW)")
ax.legend(fontsize=9)
ax.grid(True, color="#E0E0E0", linewidth=0.6)

plt.tight_layout()
fig1.savefig(os.path.join(OUTPUT_DIR, "AC_Mean_7days_slot.png"),
             dpi=150, bbox_inches="tight")
plt.close(fig1)
print("  [Saved] AC_Mean_7days_slot.png")

# ==============================================================================
# FIGURE 2 — AC per TIME_SLOT แยกต่อวัน เรียงต่อเนื่อง (ไม่ซ้อน)
# ==============================================================================
PALETTE = [plt.cm.Set1(i) for i in range(max(n_days, 1))]

mean_by_day = (df_7.groupby(["DATE","TIME_SLOT"])["AC_POWER"]
               .mean().reset_index())

fig2, ax = plt.subplots(figsize=(22, 7))
fig2.suptitle(f"Plant 1 — AC Power per Day  "
              f"({target_dates[0]} to {target_dates[-1]})",
              fontsize=13, fontweight="bold")

x_offset = 0
x_ticks  = []
x_labels = []
GRAY     = "#AAAAAA"

for i, date in enumerate(target_dates):
    sub = mean_by_day[mean_by_day["DATE"] == date].sort_values("TIME_SLOT")
    if len(sub) == 0:
        continue

    n_slots = len(sub)
    x_vals  = range(x_offset, x_offset + n_slots)

    ax.plot(x_vals, sub["AC_POWER"],
            color=PALETTE[i], linewidth=2,
            alpha=0.85, label=str(date))
    ax.fill_between(x_vals, sub["AC_POWER"],
                    alpha=0.08, color=PALETTE[i])

    # เส้นแบ่งวัน
    ax.axvline(x_offset, color=GRAY, linewidth=0.8,
               linestyle="--", alpha=0.5)

    # tick ที่จุดเริ่มวัน + peak
    x_ticks.append(x_offset)
    x_labels.append(str(date))

    x_offset += n_slots

ax.set_xticks(x_ticks)
ax.set_xticklabels(x_labels, rotation=30, fontsize=9)
ax.set_xlabel("Date")
ax.set_ylabel("Mean AC Power (kW)")
ax.set_title("Each day AC Power (15-min slot, sequential)",
             fontsize=11, fontweight="bold")
ax.legend(fontsize=8, ncol=4, loc="upper right")
ax.grid(True, color="#E0E0E0", linewidth=0.6)

plt.tight_layout()
fig2.savefig(os.path.join(OUTPUT_DIR, "AC_Mean_7days_perday.png"),
             dpi=150, bbox_inches="tight")
plt.close(fig2)
print("  [Saved] AC_Mean_7days_perday.png")

# ==============================================================================
# PRINT SUMMARY
# ==============================================================================
daily_total = (df_7.groupby("DATE")["AC_POWER"].sum() * 0.25).reset_index()
daily_total.columns = ["DATE","kWh"]

print(f"\n  {'='*45}")
print(f"  {n_days}-Day AC Power Summary  (from {START_DATE})")
print(f"  {'='*45}")
for _, row in daily_total.iterrows():
    print(f"  {row['DATE']}  {row['kWh']:>12,.1f} kWh")
print(f"  {'─'*38}")
print(f"  Mean/day   {daily_total['kWh'].mean():>12,.1f} kWh")
print(f"  Total      {daily_total['kWh'].sum():>12,.1f} kWh")

print("\n  Done.")
"""Case D: Lunar Base Energy System — Step 1: Data Exploration.

Load the dataset, print basic stats, and draw a six-panel dashboard so we
can see what the data looks like before any modelling.

Outputs:
    figures/fig_exploration_dashboard.png  -- six-panel dashboard image
    Console output with stats and key sizing reference numbers.

Usage:
    py -3 database-analysis.py
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

# ---------------------------------------------------------------------------
# 0. Configuration
# ---------------------------------------------------------------------------

# Path to the raw dataset (relative to this script's location).
DATA_PATH = r"Individual CW datasets\caseD_moon_base_hourly.csv"

# Directory where all figures will be saved.
FIGURE_DIR = r"figures"
os.makedirs(FIGURE_DIR, exist_ok=True)

# Subsystem column names and their display labels / colours.
SUBSYSTEM_COLS = [
    "life_support_kw",
    "thermal_kw",
    "comms_kw",
    "lighting_kw",
    "science_kw",
    "galley_kw",
]
SUBSYSTEM_LABELS = ["Life support", "Thermal", "Comms", "Lighting", "Science", "Galley"]
SUBSYSTEM_COLORS = ["#1f77b4", "#d62728", "#ff7f0e", "#9467bd", "#2ca02c", "#8c564b"]

# ---------------------------------------------------------------------------
# 1. Load and validate data
# ---------------------------------------------------------------------------

df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
df = df.set_index("timestamp")

# Quick check -- the dataset is synthetic so there shouldn't be any gaps.
missing = df.isnull().sum().sum()
assert missing == 0, f"Unexpected missing values: {missing}"

# ---------------------------------------------------------------------------
# 2. Print summary statistics
# ---------------------------------------------------------------------------

demand_cols = SUBSYSTEM_COLS + ["total_demand_kw"]
env_cols = ["solar_irradiance_w_per_m2", "pv_profile_per_kwp", "surface_temp_C"]

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Total hours     : {len(df)}")
print(f"Time range      : {df.index[0]}  ->  {df.index[-1]}")
print(f"Daylight hours  : {(df['solar_irradiance_w_per_m2'] > 0).sum()}")
print(f"Dark hours      : {(df['solar_irradiance_w_per_m2'] == 0).sum()}")
print()
print("-- Demand statistics (kW) --")
print(df[demand_cols].describe().round(2).to_string())
print()
print("-- PV & environment statistics --")
print(df[env_cols].describe().round(3).to_string())

# ---------------------------------------------------------------------------
# 3. Identify lunar day/night cycle boundaries
# ---------------------------------------------------------------------------
# Daylight = solar_irradiance > 0.  We look for rising/falling edges to find
# where each lunar day starts and ends -- used later to shade the plots.

is_daylight = df["solar_irradiance_w_per_m2"] > 0
transitions = is_daylight.astype(int).diff().fillna(0)
day_starts = df.index[transitions == 1]
day_ends = df.index[transitions == -1]

print()
print("-- Lunar cycle boundaries --")
for i, (ds, de) in enumerate(zip(day_starts, day_ends)):
    duration_h = (de - ds).total_seconds() / 3600
    print(f"  Cycle {i + 1}: daylight {ds}  ->  {de}  ({duration_h:.0f} h)")


def shade_day_periods(ax, alpha=0.08):
    """Draw a light gold band over every daylight period on the given Axes.

    Args:
        ax:    The Matplotlib Axes to draw on.
        alpha: How transparent the band is (0 = invisible, 1 = solid).
    """
    for ds, de in zip(day_starts, day_ends):
        ax.axvspan(ds, de, color="gold", alpha=alpha, label="_nolegend_")


# ---------------------------------------------------------------------------
# 4. Build the six-panel exploration dashboard (single window)
# ---------------------------------------------------------------------------
# 3-row x 2-column grid so each panel gets a roughly square aspect ratio.
#
#   Row 0, Col 0: (A) Total demand        | Row 0, Col 1: (B) Stacked subsystems
#   Row 1, Col 0: (C) Solar irradiance    | Row 1, Col 1: (D) PV profile per kWp
#   Row 2, Col 0: (E) Surface temperature | Row 2, Col 1: (F) Subsystem box plot

fig, axes = plt.subplots(
    3, 2,
    figsize=(16, 15),   # wider and taller gives each panel a decent aspect ratio
)
fig.suptitle(
    "Case D: Lunar Base — Exploratory Data Dashboard",
    fontsize=14,
    fontweight="bold",
)
fig.subplots_adjust(hspace=0.45, wspace=0.30)

ax_total, ax_stack = axes[0]
ax_irr,   ax_pv    = axes[1]
ax_temp,  ax_box   = axes[2]

# ── Panel A: Total demand time series ────────────────────────────────────────
ax_total.plot(
    df.index, df["total_demand_kw"],
    color="navy", linewidth=0.8, label="Total demand",
)
shade_day_periods(ax_total)
ax_total.set_ylabel("Power (kW)")
ax_total.set_title("(A)  Total Electrical Demand — 1418 h")
ax_total.legend(loc="upper right", fontsize=8)
ax_total.set_ylim(0)
ax_total.grid(True, alpha=0.3)
plt.setp(ax_total.get_xticklabels(), rotation=20, ha="right", fontsize=7)

# ── Panel B: Stacked subsystem demand ────────────────────────────────────────
ax_stack.stackplot(
    df.index,
    [df[c] for c in SUBSYSTEM_COLS],
    labels=SUBSYSTEM_LABELS,
    colors=SUBSYSTEM_COLORS,
    alpha=0.85,
)
shade_day_periods(ax_stack)
ax_stack.set_ylabel("Power (kW)")
ax_stack.set_title("(B)  Subsystem Demand Breakdown (stacked area)")
ax_stack.legend(loc="upper right", ncol=2, fontsize=7)
ax_stack.set_ylim(0)
ax_stack.grid(True, alpha=0.3)
plt.setp(ax_stack.get_xticklabels(), rotation=20, ha="right", fontsize=7)

# ── Panel C: Solar irradiance ─────────────────────────────────────────────────
ax_irr.plot(
    df.index, df["solar_irradiance_w_per_m2"],
    color="darkorange", linewidth=0.8, label="Irradiance",
)
shade_day_periods(ax_irr)
ax_irr.set_ylabel("Irradiance (W/m²)")
ax_irr.set_title("(C)  Solar Irradiance")
ax_irr.legend(loc="upper right", fontsize=8)
ax_irr.set_ylim(0)
ax_irr.grid(True, alpha=0.3)
plt.setp(ax_irr.get_xticklabels(), rotation=20, ha="right", fontsize=7)

# ── Panel D: PV generation profile per kWp ───────────────────────────────────
ax_pv.fill_between(
    df.index, df["pv_profile_per_kwp"],
    color="gold", alpha=0.85, label="PV profile/kWp",
)
shade_day_periods(ax_pv)
ax_pv.set_ylabel("Generation (kWh/h per kWp)")
ax_pv.set_title("(D)  PV Generation Profile per kWp")
ax_pv.legend(loc="upper right", fontsize=8)
ax_pv.set_ylim(0)
ax_pv.grid(True, alpha=0.3)
plt.setp(ax_pv.get_xticklabels(), rotation=20, ha="right", fontsize=7)

# ── Panel E: Lunar surface temperature ───────────────────────────────────────
ax_temp.plot(df.index, df["surface_temp_C"], color="crimson", linewidth=0.8)
shade_day_periods(ax_temp)
# Reference line at 0 °C.
ax_temp.axhline(0, color="black", linewidth=0.5, linestyle="--", alpha=0.5)
ax_temp.set_ylabel("Temp (°C)")
ax_temp.set_title("(E)  Lunar Surface Temperature")
ax_temp.grid(True, alpha=0.3)

# Mark the hottest and coldest points so they're easy to spot.
t_max_idx = df["surface_temp_C"].idxmax()
t_min_idx = df["surface_temp_C"].idxmin()
ax_temp.annotate(
    f"Max: {df['surface_temp_C'].max():.0f} °C",
    xy=(t_max_idx, df["surface_temp_C"].max()),
    xytext=(15, -18), textcoords="offset points",
    arrowprops=dict(arrowstyle="->", color="red"),
    fontsize=7, color="red",
)
ax_temp.annotate(
    f"Min: {df['surface_temp_C'].min():.0f} °C",
    xy=(t_min_idx, df["surface_temp_C"].min()),
    xytext=(15, 15), textcoords="offset points",
    arrowprops=dict(arrowstyle="->", color="blue"),
    fontsize=7, color="blue",
)
plt.setp(ax_temp.get_xticklabels(), rotation=20, ha="right", fontsize=7)

# ── Panel F: Subsystem demand box plot ───────────────────────────────────────
plot_data = [df[c].values for c in SUBSYSTEM_COLS]
bp = ax_box.boxplot(plot_data, patch_artist=True, notch=False)

# Colour each box to match the stacked area chart above.
for patch, color in zip(bp["boxes"], SUBSYSTEM_COLORS):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

ax_box.set_xticklabels(SUBSYSTEM_LABELS, rotation=15, fontsize=9)
ax_box.set_ylabel("Power (kW)")
ax_box.set_title("(F)  Demand Distribution by Subsystem (box plot)")
ax_box.grid(True, axis="y", alpha=0.3)

# ---------------------------------------------------------------------------
# 5. Save the dashboard
# ---------------------------------------------------------------------------

out_path = os.path.join(FIGURE_DIR, "fig_exploration_dashboard.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved dashboard: {os.path.abspath(out_path)}")

# ---------------------------------------------------------------------------
# 6. Print key sizing reference numbers
# ---------------------------------------------------------------------------
# These are the numbers we'll use to estimate PV and battery size in
# system-simulate.py.

total_energy_kWh = df["total_demand_kw"].sum()
dark_energy_kWh = df.loc[~is_daylight, "total_demand_kw"].sum()
mean_pv_daylight = df.loc[is_daylight, "pv_profile_per_kwp"].mean()

print()
print("=" * 60)
print("KEY NUMBERS FOR SIZING (reference for system-simulate.py)")
print("=" * 60)
print(f"Peak demand            : {df['total_demand_kw'].max():.2f} kW")
print(f"Mean demand            : {df['total_demand_kw'].mean():.2f} kW")
print(f"Min demand             : {df['total_demand_kw'].min():.2f} kW")
print(f"Peak PV profile        : {df['pv_profile_per_kwp'].max():.4f} kWh/h per kWp")
print(f"Mean PV (daylight only): {mean_pv_daylight:.4f} kWh/h per kWp")
print(f"Total energy demand    : {total_energy_kWh:.0f} kWh  (1418 h)")
print(f"Dark-period demand     : {dark_energy_kWh:.0f} kWh  (lower bound on battery capacity)")
print()
print("Figures saved to:", os.path.abspath(FIGURE_DIR))

plt.show()

"""Case D: Lunar Base Energy System — Extension 2: Redundancy Analysis.

This script simulates a partial PV failure scenario where only 80% of the
installed PV capacity is available (e.g. dust coverage or panel damage).
We compare two questions:

  (a) If we keep the original optimal design but lose 20% PV -- does the
      system still survive? How much load is shed?
  (b) What is the minimum battery capacity needed to maintain zero load
      shedding when only 80% PV is available?

Both the heuristic and LP-optimal designs are tested.

Outputs:
    figures/fig_redundancy_analysis.png  -- three-panel comparison figure
    Console output with shedding statistics and required battery upsize.

Usage:
    py -3 redundancy-analysis.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import C_RATE, SOC_INIT_FRAC, run_simulation, verify

# ---------------------------------------------------------------------------
# 0. Paths and reference designs
# ---------------------------------------------------------------------------

DATA_PATH  = r"Individual CW datasets\caseD_moon_base_hourly.csv"
FIGURE_DIR = r"figures"
os.makedirs(FIGURE_DIR, exist_ok=True)

# Designs from previous scripts.
HEURISTIC_PV_KWP  = 374.9
HEURISTIC_BAT_KWH = 12345.0
OPTIMAL_PV_KWP    = 730.4
OPTIMAL_BAT_KWH   = 11600.0

PV_SURVIVAL_FACTOR = 0.80   # only 80% of PV available after failure/dust

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------

df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
df = df.set_index("timestamp")

pv_profile = df["pv_profile_per_kwp"].values
demand     = df["total_demand_kw"].values

# Daylight period markers for shading plots.
is_daylight = df["solar_irradiance_w_per_m2"].values > 0
trans       = pd.Series(is_daylight.astype(int)).diff().fillna(0)
d_starts    = df.index[trans[trans == 1].index]
d_ends      = df.index[trans[trans == -1].index]

def shade(ax, alpha=0.08):
    """Draw gold bands on every daylight period."""
    for ds, de in zip(d_starts, d_ends):
        ax.axvspan(ds, de, color="gold", alpha=alpha, label="_nolegend_")

# ---------------------------------------------------------------------------
# 2. Simulate both designs at 80% PV capacity
# ---------------------------------------------------------------------------

def run_degraded(pv_kwp, bat_kwh, label):
    """Run simulation with 80% of the given PV capacity and print a summary.

    Args:
        pv_kwp:  Full PV capacity (kWp) -- 80% will be applied internally.
        bat_kwh: Battery capacity (kWh).
        label:   Short name for console output.

    Returns:
        DataFrame of simulation results.
    """
    degraded_pv = pv_kwp * PV_SURVIVAL_FACTOR
    print(f"  {label}: PV {pv_kwp:.0f} kWp -> {degraded_pv:.0f} kWp  |  "
          f"Battery {bat_kwh:.0f} kWh")
    results = run_simulation(pv_profile, demand, bat_kwh, degraded_pv)
    total_shed = results["load_shed_kw"].sum()
    n_shed     = (results["load_shed_kw"] > 0).sum()
    min_soc    = results["soc_kwh"].min()
    print(f"    Load shed : {total_shed:.1f} kWh over {n_shed} hours")
    print(f"    Min SOC   : {min_soc:.0f} kWh  "
          f"({min_soc / bat_kwh * 100:.1f}% of capacity)")
    return results

print("=" * 55)
print("REDUNDANCY ANALYSIS  (80% PV survival)")
print("=" * 55)
print()
print("-- Degraded simulation (original battery unchanged) --")
res_heuristic_deg = run_degraded(HEURISTIC_PV_KWP, HEURISTIC_BAT_KWH, "Heuristic")
print()
res_optimal_deg   = run_degraded(OPTIMAL_PV_KWP,   OPTIMAL_BAT_KWH,   "Optimal  ")

# ---------------------------------------------------------------------------
# 3. Find the minimum battery needed for zero load shedding at 80% PV
# ---------------------------------------------------------------------------
# We keep the same (degraded) PV and scan battery sizes upward until
# load shedding disappears.  The search uses the OPTIMAL PV design since
# that's the one we'd deploy.

print()
print("-- Searching minimum battery for zero shedding at 80% PV --")

degraded_pv_kwp = OPTIMAL_PV_KWP * PV_SURVIVAL_FACTOR
bat_search      = np.arange(OPTIMAL_BAT_KWH, 35001, 500)
required_bat    = None

for bat in bat_search:
    res_test = run_simulation(pv_profile, demand, bat, degraded_pv_kwp)
    if res_test["load_shed_kw"].sum() == 0:
        required_bat = bat
        break

if required_bat is None:
    print("  No zero-shedding solution found in search range.")
else:
    # Refine with a finer step.
    fine_range = np.arange(max(OPTIMAL_BAT_KWH, required_bat - 500), required_bat + 1, 100)
    for bat in fine_range:
        res_test = run_simulation(pv_profile, demand, bat, degraded_pv_kwp)
        if res_test["load_shed_kw"].sum() == 0:
            required_bat = bat
            break

    res_redundant = run_simulation(pv_profile, demand, required_bat, degraded_pv_kwp)

    bat_upsize    = required_bat - OPTIMAL_BAT_KWH
    mass_normal   = 5 * OPTIMAL_PV_KWP    + 10 * OPTIMAL_BAT_KWH
    mass_redundant = 5 * degraded_pv_kwp + 10 * required_bat
    mass_penalty  = mass_redundant - mass_normal

    print(f"  Degraded PV capacity        : {degraded_pv_kwp:.0f} kWp")
    print(f"  Required battery (zero shed): {required_bat:.0f} kWh")
    print(f"  Battery upsize needed       : +{bat_upsize:.0f} kWh "
          f"(+{bat_upsize/OPTIMAL_BAT_KWH*100:.1f}%)")
    print(f"  Mass penalty of redundancy  : +{mass_penalty/1000:.2f} t "
          f"(from {mass_normal/1000:.2f} t to {mass_redundant/1000:.2f} t)")

    print()
    print("-- Verification of redundant design --")
    verify(res_redundant, required_bat)

    # -------------------------------------------------------------------------
    # 4. Plot -- three-panel figure
    # -------------------------------------------------------------------------
    # Panel A: SOC for heuristic design -- full vs 80% PV
    # Panel B: SOC for optimal design   -- full vs 80% PV vs redundant battery
    # Panel C: Load shedding profile when optimal design runs at 80% PV

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(
        "Extension 2: Redundancy Analysis — System Behaviour at 80% PV Capacity",
        fontsize=13, fontweight="bold",
    )
    fig.subplots_adjust(wspace=0.32)

    # -- full-PV baselines for comparison
    res_heuristic_full = run_simulation(pv_profile, demand,
                                        HEURISTIC_BAT_KWH, HEURISTIC_PV_KWP)
    res_optimal_full   = run_simulation(pv_profile, demand,
                                        OPTIMAL_BAT_KWH, OPTIMAL_PV_KWP)

    # ── Panel A: Heuristic design ─────────────────────────────────────────────
    ax = axes[0]
    ax.plot(df.index, res_heuristic_full["soc_kwh"],
            color="steelblue", linewidth=0.8, label="100% PV (normal)")
    ax.plot(df.index, res_heuristic_deg["soc_kwh"],
            color="tomato", linewidth=0.8, linestyle="--", label="80% PV (degraded)")
    ax.axhline(HEURISTIC_BAT_KWH, color="grey", linewidth=0.6, linestyle=":")
    ax.axhline(0, color="red", linewidth=0.6, linestyle="--", alpha=0.5)
    shade(ax)
    ax.set_ylabel("SOC (kWh)")
    ax.set_title(f"(A)  Heuristic Design\n"
                 f"PV {HEURISTIC_PV_KWP:.0f} kWp | Bat {HEURISTIC_BAT_KWH:.0f} kWh")
    ax.legend(fontsize=8)
    ax.set_ylim(-500, HEURISTIC_BAT_KWH * 1.15)
    ax.grid(True, alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=7)

    # ── Panel B: Optimal design + redundant battery ───────────────────────────
    ax = axes[1]
    ax.plot(df.index, res_optimal_full["soc_kwh"],
            color="green", linewidth=0.8, label="100% PV (normal)")
    ax.plot(df.index, res_optimal_deg["soc_kwh"],
            color="tomato", linewidth=0.8, linestyle="--", label="80% PV (degraded)")
    ax.plot(df.index, res_redundant["soc_kwh"],
            color="purple", linewidth=0.8, linestyle="-.",
            label=f"80% PV + {required_bat:.0f} kWh bat")
    ax.axhline(OPTIMAL_BAT_KWH, color="grey", linewidth=0.6, linestyle=":")
    ax.axhline(0, color="red", linewidth=0.6, linestyle="--", alpha=0.5)
    shade(ax)
    ax.set_ylabel("SOC (kWh)")
    ax.set_title(f"(B)  Optimal Design\n"
                 f"PV {OPTIMAL_PV_KWP:.0f} kWp | Bat {OPTIMAL_BAT_KWH:.0f} kWh")
    ax.legend(fontsize=7)
    ax.set_ylim(-500, required_bat * 1.15)
    ax.grid(True, alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=7)

    # ── Panel C: Load shedding profile (optimal design at 80% PV) ─────────────
    ax = axes[2]
    ax.fill_between(df.index, res_optimal_deg["load_shed_kw"],
                    color="crimson", alpha=0.7, label="Load shed (optimal @ 80% PV)")
    ax.fill_between(df.index, res_heuristic_deg["load_shed_kw"],
                    color="orange", alpha=0.5, label="Load shed (heuristic @ 80% PV)")
    shade(ax)
    ax.set_ylabel("Unmet demand (kW)")
    ax.set_title("(C)  Load Shedding Profile at 80% PV")
    ax.legend(fontsize=8)
    ax.set_ylim(0)
    ax.grid(True, alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=7)

    out_path = os.path.join(FIGURE_DIR, "fig_redundancy_analysis.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {os.path.abspath(out_path)}")

    # -------------------------------------------------------------------------
    # 5. Summary table
    # -------------------------------------------------------------------------
    print()
    print("=" * 55)
    print("REDUNDANCY SUMMARY")
    print("=" * 55)
    print(f"{'Design':<28} {'PV (kWp)':>9} {'Bat (kWh)':>10} "
          f"{'Mass (t)':>9} {'Shed (kWh)':>11}")
    print("-" * 55)

    designs = [
        ("Heuristic (100% PV)",   HEURISTIC_PV_KWP,   HEURISTIC_BAT_KWH, res_heuristic_full),
        ("Heuristic (80% PV)",    HEURISTIC_PV_KWP*0.8, HEURISTIC_BAT_KWH, res_heuristic_deg),
        ("Optimal   (100% PV)",   OPTIMAL_PV_KWP,   OPTIMAL_BAT_KWH,   res_optimal_full),
        ("Optimal   (80% PV)",    OPTIMAL_PV_KWP*0.8, OPTIMAL_BAT_KWH, res_optimal_deg),
        (f"Redundant  (80% PV)",  OPTIMAL_PV_KWP*0.8, required_bat,      res_redundant),
    ]
    for name, pv, bat, res in designs:
        mass = 5 * pv + 10 * bat
        shed = res["load_shed_kw"].sum()
        print(f"  {name:<26} {pv:>9.0f} {bat:>10.0f} "
              f"{mass/1000:>9.2f} {shed:>11.1f}")

    plt.show()

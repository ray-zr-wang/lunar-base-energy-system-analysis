"""Case D: Lunar Base Energy System — Step 2: Heuristic Sizing & Simulation.

This script sizes the PV array and battery using a heuristic (rule-based)
method, then runs a full hour-by-hour dispatch simulation and verifies the
result. The sized values are printed as reference for the LP optimiser in
mass-minimise.py.

Outputs:
    figures/fig_simulation_results.png  -- four-panel results dashboard
    Console output with sizing rationale and verification report.

Usage:
    py -3 system-simulate.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import (
    C_RATE, ETA_CH, ETA_DIS, SOC_INIT_FRAC,
    run_simulation, verify,
)

# ---------------------------------------------------------------------------
# 0. Paths and setup
# ---------------------------------------------------------------------------

DATA_PATH  = r"Individual CW datasets\caseD_moon_base_hourly.csv"
FIGURE_DIR = r"figures"
os.makedirs(FIGURE_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------

df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
df = df.set_index("timestamp")

pv_profile = df["pv_profile_per_kwp"].values   # kWh/h per kWp installed
demand     = df["total_demand_kw"].values        # kW (= kWh/h since dt = 1h)

# Identify dark hours (used for energy accounting below).
is_daylight = df["solar_irradiance_w_per_m2"].values > 0
is_dark     = ~is_daylight

# ---------------------------------------------------------------------------
# 2. Heuristic sizing
# ---------------------------------------------------------------------------
# The heuristic is based on a worst-case energy balance over one lunar cycle.
#
# Step A -- Battery sizing:
#   The battery must supply all dark-period demand plus overcome discharge
#   losses.  We use the WORST single dark period across the two cycles, then
#   add a 10% safety margin.
#
#       E_bat >= (max single dark-period demand) / ETA_DIS * safety_margin
#
# Step B -- PV sizing:
#   During a daylight period, PV must cover daylight demand AND fully recharge
#   the battery from 0% to 100%.  We use 0% (not 50%) because after a full dark
#   period the battery will be nearly empty -- using 50% underestimates how much
#   PV is needed and causes load shedding (confirmed by initial test run).
#
#       P_PV * sum(pv_profile over daylight) >= E_day_demand
#                                              + bat_capacity / ETA_CH
#
# A 10% safety margin is applied to BOTH to guard against model simplifications.

SAFETY_MARGIN = 1.10

# -- find the two lunar cycle boundaries (same logic as database-analysis.py)
transitions = pd.Series(is_daylight.astype(int)).diff().fillna(0)
day_start_idx = np.where(transitions.values == 1)[0]
day_end_idx   = np.where(transitions.values == -1)[0]

print("=" * 55)
print("HEURISTIC SIZING")
print("=" * 55)

# -- Step A: battery capacity
dark_energy_per_cycle = []
for ds, de in zip(day_end_idx, np.append(day_start_idx[1:], len(demand))):
    dark_energy_per_cycle.append(demand[ds:de].sum())

worst_dark_energy = max(dark_energy_per_cycle)
bat_capacity_kwh  = (worst_dark_energy / ETA_DIS) * SAFETY_MARGIN

print(f"Worst dark-period energy demand : {worst_dark_energy:.0f} kWh")
print(f"Battery capacity (with {int((SAFETY_MARGIN-1)*100)}% margin): "
      f"{bat_capacity_kwh:.0f} kWh")

# -- Step B: PV capacity
# For each daylight period, calculate how much PV energy (per kWp) is available.
day_pv_yield = []    # total kWh/kWp available in each daylight window
day_demand   = []    # total kWh of demand during each daylight window

for ds, de in zip(day_start_idx, day_end_idx):
    day_pv_yield.append(pv_profile[ds:de].sum())
    day_demand.append(demand[ds:de].sum())

# Worst case = the daylight window with lowest PV yield per kWp.
worst_idx        = int(np.argmin(day_pv_yield))
worst_pv_yield   = day_pv_yield[worst_idx]
worst_day_demand = day_demand[worst_idx]

# PV must cover daylight demand AND charge the battery from 50% to 100%.
# Recharge from 0% to 100% -- conservative assumption since after a full dark
# period the battery will be close to empty, not at the initial 50%.
recharge_needed_kwh = bat_capacity_kwh / ETA_CH
total_pv_energy_needed = worst_day_demand + recharge_needed_kwh

pv_capacity_kwp = (total_pv_energy_needed / worst_pv_yield) * SAFETY_MARGIN

print(f"Worst daylight PV yield         : {worst_pv_yield:.1f} kWh/kWp")
print(f"Worst daylight demand           : {worst_day_demand:.0f} kWh")
print(f"Battery recharge energy needed  : {recharge_needed_kwh:.0f} kWh")
print(f"PV capacity (with {int((SAFETY_MARGIN-1)*100)}% margin)  : "
      f"{pv_capacity_kwp:.1f} kWp")

# Derived quantities for reference.
max_power_kw     = C_RATE * bat_capacity_kwh
launch_mass_kg   = 5 * pv_capacity_kwp + 10 * bat_capacity_kwh

print()
print(f"Max charge/discharge power      : {max_power_kw:.0f} kW  (0.5C)")
print(f"Estimated launch mass           : {launch_mass_kg/1000:.1f} t  "
      f"({5*pv_capacity_kwp/1000:.1f} t PV + {10*bat_capacity_kwh/1000:.1f} t battery)")

# ---------------------------------------------------------------------------
# 3. Run simulation
# ---------------------------------------------------------------------------

print()
print("Running simulation...")
results = run_simulation(pv_profile, demand, bat_capacity_kwh, pv_capacity_kwp)

# ---------------------------------------------------------------------------
# 4. Verify results
# ---------------------------------------------------------------------------

print()
verify(results, bat_capacity_kwh)

# ---------------------------------------------------------------------------
# 5. Compute summary statistics
# ---------------------------------------------------------------------------

total_pv_gen     = results["pv_gen_kw"].sum()
total_demand     = results["demand_kw"].sum()
total_charged    = results["charge_kw"].sum()
total_discharged = results["discharge_kw"].sum()
total_shed       = results["load_shed_kw"].sum()
total_curtail    = results["curtail_kw"].sum()

print()
print("=" * 55)
print("SIMULATION SUMMARY")
print("=" * 55)
print(f"Total PV generation   : {total_pv_gen:.0f} kWh")
print(f"Total demand          : {total_demand:.0f} kWh")
print(f"Total battery charged : {total_charged:.0f} kWh")
print(f"Total discharged      : {total_discharged:.0f} kWh")
print(f"Total load shed       : {total_shed:.1f} kWh")
print(f"Total PV curtailed    : {total_curtail:.0f} kWh  "
      f"({total_curtail/total_pv_gen*100:.1f}% of PV wasted)")
print(f"Min SOC               : {results['soc_kwh'].min():.0f} kWh  "
      f"({results['soc_kwh'].min()/bat_capacity_kwh*100:.1f}% of capacity)")
print(f"Max SOC               : {results['soc_kwh'].max():.0f} kWh  "
      f"({results['soc_kwh'].max()/bat_capacity_kwh*100:.1f}% of capacity)")

# ---------------------------------------------------------------------------
# 6. Plot results -- four-panel dashboard
# ---------------------------------------------------------------------------
# Panel A: SOC over full 1418 h
# Panel B: PV generation vs demand (full timeline)
# Panel C: Zoom into one lunar cycle (cycle 1) to show detail
# Panel D: Charge / discharge power over full timeline

# Shade daylight periods in every panel.
transitions_series = pd.Series(is_daylight.astype(int))
edges = transitions_series.diff().fillna(0)
d_starts = df.index[edges[edges == 1].index]
d_ends   = df.index[edges[edges == -1].index]

def shade(ax, alpha=0.08):
    """Draw gold bands on daylight periods."""
    for ds, de in zip(d_starts, d_ends):
        ax.axvspan(ds, de, color="gold", alpha=alpha, label="_nolegend_")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle(
    f"Case D: Heuristic Sizing — PV {pv_capacity_kwp:.0f} kWp, "
    f"Battery {bat_capacity_kwh:.0f} kWh",
    fontsize=13, fontweight="bold",
)
fig.subplots_adjust(hspace=0.4, wspace=0.3)

ax_soc, ax_pv = axes[0]
ax_zoom, ax_power = axes[1]

# ── Panel A: SOC time series ──────────────────────────────────────────────────
ax_soc.plot(df.index, results["soc_kwh"], color="steelblue", linewidth=0.9, label="SOC")
ax_soc.axhline(bat_capacity_kwh, color="green", linewidth=0.8,
               linestyle="--", label="100% capacity")
ax_soc.axhline(0, color="red", linewidth=0.8,
               linestyle="--", label="0% (empty)")
shade(ax_soc)
ax_soc.set_ylabel("SOC (kWh)")
ax_soc.set_title("(A)  Battery State of Charge")
ax_soc.legend(loc="upper right", fontsize=8)
ax_soc.set_ylim(-500, bat_capacity_kwh * 1.1)
ax_soc.grid(True, alpha=0.3)
plt.setp(ax_soc.get_xticklabels(), rotation=20, ha="right", fontsize=7)

# ── Panel B: PV generation vs demand ─────────────────────────────────────────
ax_pv.fill_between(df.index, results["pv_gen_kw"],
                   alpha=0.5, color="gold", label="PV generation")
ax_pv.plot(df.index, results["demand_kw"],
           color="navy", linewidth=0.8, label="Demand")
shade(ax_pv)
ax_pv.set_ylabel("Power (kW)")
ax_pv.set_title("(B)  PV Generation vs Demand")
ax_pv.legend(loc="upper right", fontsize=8)
ax_pv.set_ylim(0)
ax_pv.grid(True, alpha=0.3)
plt.setp(ax_pv.get_xticklabels(), rotation=20, ha="right", fontsize=7)

# ── Panel C: Zoom into cycle 1 (first day + first night) ─────────────────────
# Cycle 1 runs from the start to the end of the first dark period.
cycle1_end = d_starts[1] if len(d_starts) > 1 else df.index[-1]
mask = df.index <= cycle1_end
ax_zoom.plot(df.index[mask], results["soc_kwh"][mask],
             color="steelblue", linewidth=1.0, label="SOC")
ax_zoom.axhline(bat_capacity_kwh, color="green", linewidth=0.8, linestyle="--")
ax_zoom.axhline(0, color="red", linewidth=0.8, linestyle="--")
for ds, de in zip(d_starts, d_ends):
    if ds <= cycle1_end:
        ax_zoom.axvspan(ds, min(de, cycle1_end), color="gold", alpha=0.12)
ax_zoom.set_ylabel("SOC (kWh)")
ax_zoom.set_title("(C)  SOC Detail — Lunar Cycle 1 (day + night)")
ax_zoom.legend(loc="upper right", fontsize=8)
ax_zoom.set_ylim(-500, bat_capacity_kwh * 1.1)
ax_zoom.grid(True, alpha=0.3)
plt.setp(ax_zoom.get_xticklabels(), rotation=20, ha="right", fontsize=7)

# ── Panel D: Battery charge / discharge power ─────────────────────────────────
ax_power.fill_between(df.index,  results["charge_kw"],
                      alpha=0.6, color="green", label="Charging")
ax_power.fill_between(df.index, -results["discharge_kw"],
                      alpha=0.6, color="tomato", label="Discharging")
ax_power.axhline(0, color="black", linewidth=0.5)
shade(ax_power)
ax_power.set_ylabel("Power (kW)")
ax_power.set_title("(D)  Battery Charge / Discharge Power")
ax_power.legend(loc="upper right", fontsize=8)
ax_power.grid(True, alpha=0.3)
plt.setp(ax_power.get_xticklabels(), rotation=20, ha="right", fontsize=7)

out_path = os.path.join(FIGURE_DIR, "fig_simulation_results.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {os.path.abspath(out_path)}")
plt.show()

# Lunar Base Energy System — PV + Battery Off-Grid Sizing

**EGS Individual Coursework · Case D · King's College London · April 2026**

A Python simulation and optimisation pipeline for sizing a completely off-grid energy system for a crewed lunar base, covering heuristic design, LP mass minimisation, and redundancy analysis under partial PV failure.

---

## Background

A crewed lunar base faces one of the most extreme energy system design challenges in engineering. With no grid connection and a synodic rotation that imposes **~355 hours of continuous sunlight followed by ~355 hours of complete darkness**, the system must store enough energy to sustain life-critical loads through a dark period roughly 35× longer than a typical night on Earth.

This project models a PV + battery off-grid system using 1,418 hours of real lunar cycle data (two full synodic cycles), sizing both the PV array (kWp) and battery (kWh) to guarantee **zero load shedding** while minimising total launched mass — a critical constraint for any space mission.

---

## Engineering Approach

### Data Exploration
The dataset (`caseD_moon_base_hourly.csv`) captures six subsystem loads — life support, thermal control, communications, lighting, science equipment, and galley — alongside solar irradiance and a normalised PV generation profile per kWp.

Key findings from exploration:
- Daylight period: ~355 hours, dark period: ~355 hours per cycle
- Peak total demand: ~32 kW; dark-period cumulative demand: ~21,315 kWh
- Required battery storage is on the order of 10,000–15,000 kWh

### System Model
The energy system is governed by four equations at every timestep:

| Equation | Description |
|----------|-------------|
| Energy balance | PV + discharge = load + charge + curtailment + shedding |
| SOC dynamics | SOC tracks charge/discharge with η_ch = η_dis = 0.95 |
| SOC bounds | 0 ≤ SOC_t ≤ x_BAT |
| C-rate limit | Max charge/discharge power = 0.5 × capacity |

### Heuristic Sizing (Base Case)
A rule-based approach sizes battery and PV using worst-case energy accounting:
- **Battery**: covers worst dark-period demand ÷ η_dis × 1.10 safety margin
- **PV**: covers daylight demand + full battery recharge from 0%

Result: **374.9 kWp PV + 12,345 kWh battery = 125.3 t launched mass**

![Heuristic SOC and power flows](figures/report/sec4_fig1.png)
*Battery SOC (top) and charge/discharge power (bottom) for the heuristic design. Gold bands = daylight periods.*

![PV generation vs demand](figures/report/sec5_fig2.png)
*PV generation (gold) vs total base demand (navy). 26.4% of generation is curtailed — indicating room for optimisation.*

### LP Mass Minimisation (Extension 1)
The sizing problem is recast as a linear programme minimising `5·x_PV + 10·x_BAT` (kg) subject to zero load shedding. Since battery capacity multiplies decision variables (bilinear), the problem is solved via a **parametric sweep** over fixed battery values — solving a pure LP at each step using `scipy.optimize.linprog` with the HiGHS backend.

Result: **730.4 kWp PV + 11,600 kWh battery = 119.6 t** — saving **5.67 t (4.5%)** by exploiting the lower specific mass of PV (5 kg/kWp) over battery (10 kg/kWh).

![LP mass trade-off curve](figures/report/sec5_fig3.png)
*Total launched mass vs battery capacity from the parametric sweep. Green dot = LP optimum; orange triangle = heuristic. Left of the dashed line, zero load shedding is infeasible for any PV size.*

### Redundancy Analysis (Extension 2)
Simulates 20% PV loss (dust coverage or panel failure) by scaling output to 80%:
- Heuristic design sheds **598 kWh** under 80% PV
- LP-optimal design sheds only **83 kWh** — inherently more fault-tolerant due to its larger array
- Full fault tolerance restored by adding just **+100 kWh battery (+0.27 t)**

![Redundancy SOC comparison](figures/report/sec5_fig4.png)
*Battery SOC under three scenarios: normal (100% PV), degraded (80% PV, original battery), and redundant (80% PV, +100 kWh). Red dashed line drops to near-zero at end of second dark period — resolved by the redundant design.*

---

## Results Summary

| Design | PV (kWp) | Battery (kWh) | Mass (t) | Load Shed |
|--------|----------|---------------|----------|-----------|
| Heuristic | 374.9 | 12,345 | 125.3 | 0 kWh |
| LP Optimal | 730.4 | 11,600 | 119.6 | 0 kWh |
| Redundant (80% PV) | 730.4 | 11,700 | 119.9 | 0 kWh |

**Mass saving: 5.67 t (4.5%) from heuristic to LP optimal**
**Redundancy cost: only +0.27 t for full fault tolerance**

---

## Code Structure

```
moon-base-analysis-code/
├── utils.py                  # Shared simulation and verification functions
├── database-analysis.py      # Data exploration and dashboard visualisation
├── system-simulate.py        # Heuristic sizing + dispatch simulation
├── mass-minimise.py          # LP parametric sweep for mass optimisation
├── redundancy-analysis.py    # 80% PV failure scenario analysis
├── export_report_figures.py  # Export individual figures for report
├── Individual CW datasets/   # Input data (CSV)
└── figures/                  # All output figures
```

### Verification
Three explicit checks are run after every simulation:
1. **Energy balance**: hourly imbalance < 10⁻³ kWh (achieved: 1.42 × 10⁻¹⁴ kWh)
2. **SOC bounds**: 0 ≤ SOC_t ≤ x_BAT at every timestep
3. **Load shedding**: total shed confirmed zero for all final designs

---

## Setup & Usage

**Requirements**: Python 3.x, `pandas`, `numpy`, `matplotlib`, `scipy`

```bash
pip install pandas numpy matplotlib scipy

# Run in order:
py -3 database-analysis.py      # Explore data
py -3 system-simulate.py        # Heuristic design
py -3 mass-minimise.py          # LP optimisation (~2 min)
py -3 redundancy-analysis.py    # Redundancy analysis
```

All figures are saved to `figures/`.

---

## Key Insight

> Battery storage dominates launched mass at **98.5%** of the heuristic total — the fundamental challenge of lunar energy systems. LP optimisation shifts the balance toward more PV, exploiting its 2× better specific mass, and reduces total mass by 4.5%. The optimal design is also inherently more resilient to panel failure, requiring only a negligible battery upsize to achieve full fault tolerance.

---

*EGS Individual Coursework — King's College London, 2026*

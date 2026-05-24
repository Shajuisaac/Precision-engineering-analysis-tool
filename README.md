# Precision Engineering Analysis Tool Suite

Hey there!
This is a Python tool I built for **Tolerance Stack-Up Analysis** — inspired by real engineering problems at companies like Tesla and Apple.

If you're a mechanical engineering student or working in automotive/semiconductor industries, this tool helps you validate assembly designs before manufacturing.

---

## What It Does

You define:
- A set of **dimensions and tolerances** forming an assembly loop
- A **gap requirement** (min and max acceptable gap)

Then it runs **4 analysis methods** and gives you:
- Gap range (min/max) for each method
- **Cpk / Process Capability** index
- **Yield %** and **Sigma Level**
- **Sensitivity analysis** — which dimension causes the most variation
- **8-panel dashboard** with charts

---

## Analysis Methods

| Method | Description | Yield |
|---|---|---|
| Worst-Case | Arithmetic sum — most conservative | 100% guaranteed |
| RSS | Root-Sum-Square — statistical | ~99.73% (±3σ) |
| Modified RSS | Bender method (k=1.5) | Engineering compromise |
| Monte Carlo | 100,000 simulations — empirical | Realistic yield & Cpk |

---

## Industry Presets Included

- 🚗 **Automotive** — Tesla Battery Pack · Cell-to-Cell Gap (ISO 2768 / IATF 16949)
- 🔬 **Semiconductor** — Apple Silicon · Flip-Chip Bond Line (SEMI M1 / IPC-7095D)
- ✈️ **Aerospace** — Turbine Blade Tip Clearance (AS9100D)

---

## Tech Behind It

- **Python 3**
- **NumPy / SciPy** for calculations
- **Matplotlib** for 8-panel engineering dashboard
- **Pandas** for sensitivity tables
- **Google Colab** compatible (.ipynb notebook included)

---

## How to Use

**Option 1 — Google Colab (recommended):**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Shajuisaac/precision-engineering-analysis-tool/blob/main/Precision_Engineering_Analysis_Tool_Suite.ipynb)

**Option 2 — Run locally:**

1. Clone the repo:
```bash
git clone https://github.com/Shajuisaac/precision-engineering-analysis-tool.git
cd precision-engineering-analysis-tool
```

2. Install dependencies:
```bash
pip install numpy pandas matplotlib scipy
```

3. Run:
```bash
python tolerance_stackup_colab.py
```

---

## Skills Demonstrated

- Manufacturing Engineering (GD&T, ISO 2768, IATF 16949, SEMI M1)
- Statistics (Normal distribution, Cpk/Cp, Six Sigma, Monte Carlo)
- Python OOP (clean class design, separation of concerns)
- Data Visualisation (matplotlib 8-panel dark dashboard)
- Design Validation (Pass/Fail logic, sensitivity analysis)

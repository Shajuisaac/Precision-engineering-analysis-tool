# ╔══════════════════════════════════════════════════════════════════════════╗
# ║   TOLERANCE STACK-UP ANALYSIS TOOL  ·  Tesla / Apple Portfolio Level   ║
# ║   Automotive · Semiconductor · Aerospace · Medical                      ║
# ║   Methods: Worst-Case · RSS · Modified RSS · Monte Carlo                ║
# ║   Metrics: Cpk · Yield% · Sigma Level · Sensitivity                    ║
# ╚══════════════════════════════════════════════════════════════════════════╝
#
# ── GOOGLE COLAB SETUP ──────────────────────────────────────────────────────
# Run this cell first in Colab:
#
#   !pip install numpy pandas matplotlib scipy -q
#
# Then run this file:
#   %run tolerance_stackup_colab.py
#
# OR paste the entire file into a Colab cell and run.
# ────────────────────────────────────────────────────────────────────────────

import math
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.ticker import AutoMinorLocator
from scipy import stats
from scipy.stats import norm
import warnings
warnings.filterwarnings("ignore")

# ════════════════════════════════════════════════════════════════════════════
#  DESIGN TOKENS  —  Tesla-inspired dark engineering aesthetic
# ════════════════════════════════════════════════════════════════════════════
C = {
    "bg"       : "#0A0A0F",
    "surface"  : "#12131A",
    "card"     : "#1A1B26",
    "border"   : "#2A2D3E",
    "blue"     : "#4FC3F7",
    "teal"     : "#26C6DA",
    "green"    : "#66BB6A",
    "red"      : "#EF5350",
    "orange"   : "#FFA726",
    "purple"   : "#AB47BC",
    "yellow"   : "#FFEE58",
    "text"     : "#E8EAF6",
    "muted"    : "#7986CB",
    "grid"     : "#1E2030",
    "wc"       : "#EF5350",
    "rss"      : "#4FC3F7",
    "mrss"     : "#AB47BC",
    "mc"       : "#66BB6A",
    "req"      : "#FFEE58",
}

def _theme():
    plt.rcParams.update({
        "figure.facecolor"     : C["bg"],
        "axes.facecolor"       : C["card"],
        "axes.edgecolor"       : C["border"],
        "axes.labelcolor"      : C["text"],
        "axes.titlecolor"      : C["text"],
        "axes.titleweight"     : "bold",
        "axes.titlesize"       : 11,
        "axes.labelsize"       : 9,
        "xtick.color"          : C["muted"],
        "ytick.color"          : C["muted"],
        "xtick.labelsize"      : 8,
        "ytick.labelsize"      : 8,
        "text.color"           : C["text"],
        "grid.color"           : C["grid"],
        "grid.linestyle"       : "--",
        "grid.alpha"           : 0.6,
        "legend.facecolor"     : C["surface"],
        "legend.edgecolor"     : C["border"],
        "legend.fontsize"      : 8,
        "font.family"          : "monospace",
        "lines.linewidth"      : 1.8,
    })


# ════════════════════════════════════════════════════════════════════════════
#  DATA MODEL
# ════════════════════════════════════════════════════════════════════════════

class Dimension:
    """
    A single dimension in the tolerance loop.

    Parameters
    ----------
    name       : label for charts/reports
    nominal    : nominal (mean) value
    plus_tol   : upper tolerance (positive number)
    minus_tol  : lower tolerance (positive number); defaults to plus_tol
    direction  : +1 (adds to gap) or -1 (subtracts from gap)
    unit       : "mm" or "µm" — display only
    distribution: "normal" | "uniform" | "triangular"
                  used in Monte Carlo sampling
    """
    def __init__(self, name: str, nominal: float,
                 plus_tol: float, minus_tol: float = None,
                 direction: int = 1, unit: str = "mm",
                 distribution: str = "normal"):
        self.name         = name
        self.nominal      = float(nominal)
        self.plus_tol     = abs(float(plus_tol))
        self.minus_tol    = abs(float(minus_tol)) if minus_tol is not None \
                            else abs(float(plus_tol))
        self.direction    = int(direction)
        self.unit         = unit
        self.distribution = distribution

    # Derived helpers
    @property
    def half_band(self):   return (self.plus_tol + self.minus_tol) / 2.0
    @property
    def mid_shift(self):   return (self.plus_tol - self.minus_tol) / 2.0
    @property
    def total_band(self):  return self.plus_tol + self.minus_tol
    @property
    def sigma(self):
        """3-sigma assumption → σ = half_band / 3"""
        return self.half_band / 3.0

    def sample(self, n: int) -> np.ndarray:
        """Draw n random samples for Monte Carlo simulation."""
        c  = self.nominal + self.mid_shift          # mean of distribution
        hb = self.half_band
        if self.distribution == "normal":
            return np.random.normal(c, self.sigma, n)
        elif self.distribution == "uniform":
            return np.random.uniform(c - hb, c + hb, n)
        elif self.distribution == "triangular":
            return np.random.triangular(c - hb, c, c + hb, n)
        return np.random.normal(c, self.sigma, n)

    def __repr__(self):
        return (f"Dimension('{self.name}', {self.nominal} "
                f"+{self.plus_tol}/-{self.minus_tol} {self.unit})")


# ════════════════════════════════════════════════════════════════════════════
#  ANALYSIS ENGINE
# ════════════════════════════════════════════════════════════════════════════

class StackUpAnalysis:
    """
    Full tolerance stack-up analysis engine.

    Analyses
    --------
    1. Worst-Case (WC)          — 100% yield, arithmetic
    2. RSS                      — ±3σ, ~99.73% yield
    3. Modified RSS (k=1.5)     — Bender method
    4. Monte Carlo              — N=100,000 simulations
    5. Process Capability       — Cp, Cpk, yield %, sigma level
    6. Sensitivity              — per-dimension contribution %
    """

    def __init__(self, name: str, industry: str = "Automotive",
                 gap_min: float = None, gap_max: float = None,
                 mc_samples: int = 100_000):
        self.name        = name
        self.industry    = industry
        self.gap_min     = gap_min
        self.gap_max     = gap_max
        self.mc_samples  = mc_samples
        self.dims        : list[Dimension] = []

    def add(self, *dims) -> "StackUpAnalysis":
        for d in dims:
            self.dims.append(d)
        return self

    # ── 1. Nominal gap ───────────────────────────────────────────────────
    @property
    def nominal_gap(self) -> float:
        return sum(d.direction * d.nominal for d in self.dims)

    @property
    def mean_shift(self) -> float:
        return sum(d.direction * d.mid_shift for d in self.dims)

    # ── 2. Worst-Case ────────────────────────────────────────────────────
    def worst_case(self) -> dict:
        var  = sum(d.half_band for d in self.dims)
        nom  = self.nominal_gap + self.mean_shift
        return self._pack("Worst-Case", nom, var)

    # ── 3. RSS ───────────────────────────────────────────────────────────
    def rss(self) -> dict:
        var  = math.sqrt(sum(d.half_band ** 2 for d in self.dims))
        nom  = self.nominal_gap + self.mean_shift
        return self._pack("RSS (±3σ)", nom, var)

    # ── 4. Modified RSS ──────────────────────────────────────────────────
    def modified_rss(self, k: float = 1.5) -> dict:
        wc_var  = sum(d.half_band for d in self.dims)
        rss_var = math.sqrt(sum(d.half_band ** 2 for d in self.dims))
        n       = len(self.dims)
        corr    = (wc_var - rss_var) * (k / max(n, 2))
        var     = rss_var + corr
        nom     = self.nominal_gap + self.mean_shift
        return self._pack(f"Mod. RSS (k={k})", nom, var)

    # ── 5. Monte Carlo ───────────────────────────────────────────────────
    def monte_carlo(self) -> dict:
        np.random.seed(42)
        gaps = sum(d.direction * d.sample(self.mc_samples) for d in self.dims)
        mean = float(np.mean(gaps))
        std  = float(np.std(gaps))
        lo   = float(np.percentile(gaps, 0.135))   # -3σ equivalent
        hi   = float(np.percentile(gaps, 99.865))  # +3σ equivalent

        result = {
            "method"     : f"Monte Carlo (N={self.mc_samples:,})",
            "nominal_gap": mean,
            "mean_shift" : mean - self.nominal_gap,
            "variation"  : 3 * std,
            "std"        : std,
            "gap_min"    : lo,
            "gap_max"    : hi,
            "total_band" : hi - lo,
            "samples"    : gaps,
        }
        result["cpk"]       = self._cpk(mean, std)
        result["cp"]        = self._cp(std)
        result["yield_pct"] = self._yield(gaps)
        result["sigma_lvl"] = self._sigma_level(result["yield_pct"])
        result["pass_fail"] = self._pf(lo, hi)
        return result

    # ── 6. Sensitivity ───────────────────────────────────────────────────
    def sensitivity(self) -> pd.DataFrame:
        wc_total  = sum(d.half_band for d in self.dims) or 1e-12
        rss_total = sum(d.half_band ** 2 for d in self.dims) or 1e-12
        rows = []
        for d in self.dims:
            rows.append({
                "Dimension"         : d.name,
                "Nominal"           : d.nominal,
                "+Tol"              : d.plus_tol,
                "-Tol"              : d.minus_tol,
                "Half-Band ±"       : round(d.half_band, 6),
                "WC Contribution %" : round(100 * d.half_band / wc_total, 2),
                "RSS Contribution %": round(100 * d.half_band**2 / rss_total, 2),
                "Sigma (σ)"         : round(d.sigma, 6),
                "Distribution"      : d.distribution,
            })
        return pd.DataFrame(rows)

    # ── Process Capability ───────────────────────────────────────────────
    def _cp(self, std: float) -> float:
        if self.gap_min is None or self.gap_max is None or std == 0:
            return float("nan")
        return (self.gap_max - self.gap_min) / (6 * std)

    def _cpk(self, mean: float, std: float) -> float:
        if self.gap_min is None or self.gap_max is None or std == 0:
            return float("nan")
        cpu = (self.gap_max - mean) / (3 * std)
        cpl = (mean - self.gap_min) / (3 * std)
        return min(cpu, cpl)

    def _yield(self, samples: np.ndarray) -> float:
        if self.gap_min is None or self.gap_max is None:
            return float("nan")
        inside = np.sum((samples >= self.gap_min) & (samples <= self.gap_max))
        return 100.0 * inside / len(samples)

    def _sigma_level(self, yield_pct: float) -> float:
        if math.isnan(yield_pct):
            return float("nan")
        p = yield_pct / 100.0
        p = min(max(p, 1e-10), 1 - 1e-10)
        return round(norm.ppf((1 + p) / 2), 2)

    # ── Helpers ──────────────────────────────────────────────────────────
    def _pack(self, method: str, nom: float, var: float) -> dict:
        result = {
            "method"     : method,
            "nominal_gap": nom,
            "variation"  : var,
            "gap_min"    : nom - var,
            "gap_max"    : nom + var,
            "total_band" : 2 * var,
        }
        result["pass_fail"] = self._pf(result["gap_min"], result["gap_max"])
        # Approx Cpk for analytical methods (assume normal, σ = var/3)
        std_approx = var / 3.0 if var > 0 else 1e-12
        result["cpk"]      = self._cpk(nom, std_approx)
        result["cp"]       = self._cp(std_approx)
        result["yield_pct"]= self._yield_analytical(nom, std_approx)
        result["sigma_lvl"]= self._sigma_level(result["yield_pct"])
        return result

    def _yield_analytical(self, mean: float, std: float) -> float:
        if self.gap_min is None or self.gap_max is None or std == 0:
            return float("nan")
        p = norm.cdf(self.gap_max, mean, std) - norm.cdf(self.gap_min, mean, std)
        return round(100 * p, 4)

    def _pf(self, gap_min: float, gap_max: float) -> dict:
        if self.gap_min is None or self.gap_max is None:
            return {"status": "N/A", "passed": None,
                    "margin_lo": None, "margin_hi": None}
        m_lo = gap_min - self.gap_min
        m_hi = self.gap_max - gap_max
        ok   = m_lo >= 0 and m_hi >= 0
        return {
            "status"   : "✅ PASS" if ok else "❌ FAIL",
            "passed"   : ok,
            "margin_lo": round(m_lo, 7),
            "margin_hi": round(m_hi, 7),
        }

    # ── Full Report ──────────────────────────────────────────────────────
    def run(self) -> dict:
        return {
            "name"        : self.name,
            "industry"    : self.industry,
            "n_dims"      : len(self.dims),
            "nominal_gap" : self.nominal_gap,
            "gap_req"     : (self.gap_min, self.gap_max),
            "worst_case"  : self.worst_case(),
            "rss"         : self.rss(),
            "modified_rss": self.modified_rss(),
            "monte_carlo" : self.monte_carlo(),
            "sensitivity" : self.sensitivity(),
        }


# ════════════════════════════════════════════════════════════════════════════
#  INDUSTRY PRESETS
# ════════════════════════════════════════════════════════════════════════════

def preset_automotive() -> StackUpAnalysis:
    """
    Tesla Model 3 — Battery Module Cell-to-Cell Gap
    Cells must maintain 0.30–0.80 mm gap for thermal pad compression.
    Inspired by real EV pack engineering constraints.
    """
    sa = StackUpAnalysis(
        "Tesla Battery Pack · Cell-to-Cell Gap",
        industry="Automotive (EV)",
        gap_min=0.30, gap_max=0.80
    )
    sa.add(
        Dimension("Cell OD (18650)",        18.650, 0.025, 0.025,  direction=+1, distribution="normal"),
        Dimension("Module Housing ID",       19.400, 0.040, 0.000,  direction=-1, distribution="normal"),
        Dimension("Cell Holder Thickness",    0.300, 0.015, 0.015,  direction=+1, distribution="normal"),
        Dimension("Thermal Pad Compression",  0.200, 0.050, 0.050,  direction=-1, distribution="triangular"),
        Dimension("Weld Nugget Protrusion",   0.050, 0.020, 0.020,  direction=+1, distribution="uniform"),
    )
    return sa


def preset_semiconductor() -> StackUpAnalysis:
    """
    Apple Silicon — Die-to-Substrate Bond Line Thickness
    Controls electrical parasitics & thermal resistance in flip-chip BGA.
    Critical for iPhone / M-series chip packaging.
    """
    sa = StackUpAnalysis(
        "Apple Silicon · Flip-Chip Bond Line Thickness",
        industry="Semiconductor",
        gap_min=0.018, gap_max=0.035
    )
    sa.add(
        Dimension("Die Thickness Variation",    0.000, 0.003, 0.003, unit="mm", distribution="normal"),
        Dimension("Substrate Flatness",          0.000, 0.004, 0.004, unit="mm", distribution="normal"),
        Dimension("Solder Bump Height",          0.025, 0.004, 0.002, unit="mm", distribution="normal"),
        Dimension("Underfill Fillet Height",     0.000, 0.002, 0.002, unit="mm", distribution="triangular"),
        Dimension("CTE Mismatch Bow",            0.000, 0.003, 0.003, unit="mm", distribution="normal"),
        Dimension("Reflow Warpage",              0.000, 0.005, 0.005, unit="mm", distribution="normal"),
    )
    return sa


def preset_aerospace() -> StackUpAnalysis:
    """
    Turbine Blade Tip Clearance
    Must maintain 0.40–0.90 mm clearance at operating temperature.
    """
    sa = StackUpAnalysis(
        "Turbine Blade Tip Clearance",
        industry="Aerospace",
        gap_min=0.40, gap_max=0.90
    )
    sa.add(
        Dimension("Casing Inner Radius",     300.000, 0.060, 0.000,  direction=+1, distribution="normal"),
        Dimension("Blade Tip Radius",        299.500, 0.000, 0.050,  direction=-1, distribution="normal"),
        Dimension("Thermal Growth (blade)",    0.080, 0.020, 0.020,  direction=-1, distribution="normal"),
        Dimension("Thermal Growth (casing)",   0.060, 0.015, 0.015,  direction=+1, distribution="normal"),
        Dimension("Rotor Eccentricity",        0.000, 0.030, 0.030,  direction=-1, distribution="uniform"),
    )
    return sa


# ════════════════════════════════════════════════════════════════════════════
#  MASTER DASHBOARD  (8-panel)
# ════════════════════════════════════════════════════════════════════════════

def plot_dashboard(report: dict, save: str = None):
    """
    8-panel engineering dashboard:
      [0,0:2] Gap Range Waterfall
      [0,2]   Cpk Gauge
      [1,0]   Monte Carlo Histogram
      [1,1]   WC Contribution Pie
      [1,2]   RSS Variance Pie
      [2,0]   Sensitivity Bar
      [2,1]   Sigma Level Comparison
      [2,2]   Summary Scorecard
    """
    _theme()
    mc   = report["monte_carlo"]
    wc   = report["worst_case"]
    rss  = report["rss"]
    mrss = report["modified_rss"]
    sens = report["sensitivity"]
    req  = report["gap_req"]

    fig  = plt.figure(figsize=(22, 15), facecolor=C["bg"])
    gs   = gridspec.GridSpec(3, 3, figure=fig,
                             hspace=0.52, wspace=0.38,
                             left=0.05, right=0.97,
                             top=0.92,  bottom=0.05)

    # ── Title bar ────────────────────────────────────────────────────────
    fig.text(0.05, 0.96,
             f"  ◈  TOLERANCE STACK-UP  ·  {report['name']}",
             fontsize=15, fontweight="bold", color=C["blue"],
             fontfamily="monospace")
    fig.text(0.05, 0.935,
             f"  Industry: {report['industry']}   |   "
             f"Dimensions: {report['n_dims']}   |   "
             f"Nominal Gap: {report['nominal_gap']:.5f} mm   |   "
             f"Requirement: [{req[0]}, {req[1]}] mm   |   "
             f"Monte Carlo N = {mc['samples'].shape[0]:,}",
             fontsize=9, color=C["muted"], fontfamily="monospace")

    cmap6 = [C["blue"], C["teal"], C["green"],
             C["orange"], C["purple"], C["yellow"]]

    # ════════════════════════════════════════════════════════════════════
    #  Panel 0,0:2  —  Gap Range Waterfall
    # ════════════════════════════════════════════════════════════════════
    ax0 = fig.add_subplot(gs[0, :2])
    ax0.set_title("GAP RANGE COMPARISON  ·  All Methods vs Requirement",
                  loc="left", pad=8)
    ax0.set_facecolor(C["card"])
    ax0.grid(axis="x", zorder=0)

    methods = [
        (mc,   C["mc"],   f"Monte Carlo (±3σ)"),
        (mrss, C["mrss"], "Mod. RSS (k=1.5)"),
        (rss,  C["rss"],  "RSS (±3σ)"),
        (wc,   C["wc"],   "Worst-Case"),
    ]
    for i, (res, col, lbl) in enumerate(methods):
        g0, g1 = res["gap_min"], res["gap_max"]
        ax0.barh(i, g1 - g0, left=g0, height=0.42,
                 color=col, alpha=0.78, zorder=3, label=lbl)
        ax0.plot([g0]*2, [i-.21, i+.21], color=col, lw=2, zorder=4)
        ax0.plot([g1]*2, [i-.21, i+.21], color=col, lw=2, zorder=4)
        ax0.text(g0, i + 0.25, f"{g0:.5f}", ha="center",
                 fontsize=7.5, color=col)
        ax0.text(g1, i + 0.25, f"{g1:.5f}", ha="center",
                 fontsize=7.5, color=col)
        # Cpk badge
        cpk_val = res.get("cpk", float("nan"))
        ax0.text(g1 + (ax0.get_xlim()[1] - ax0.get_xlim()[0]) * 0.001 if ax0.get_xlim()[1] != 0 else g1 + 0.001,
                 i,
                 f"  Cpk={cpk_val:.2f}" if not math.isnan(cpk_val) else "",
                 va="center", fontsize=7.5, color=col)

    if req[0] is not None:
        ax0.axvspan(req[0], req[1], color=C["req"], alpha=0.10,
                    label="Requirement Window", zorder=1)
        ax0.axvline(req[0], color=C["req"], lw=1.5, ls="--", zorder=5)
        ax0.axvline(req[1], color=C["req"], lw=1.5, ls="--", zorder=5)
        ax0.text(req[0], 3.6, f"Req Min\n{req[0]}", ha="center",
                 fontsize=7, color=C["req"])
        ax0.text(req[1], 3.6, f"Req Max\n{req[1]}", ha="center",
                 fontsize=7, color=C["req"])

    ax0.set_yticks([0, 1, 2, 3])
    ax0.set_yticklabels(["Monte Carlo", "Mod. RSS", "RSS", "Worst-Case"],
                        color=C["text"], fontsize=9)
    ax0.set_xlabel("Gap Value (mm)", fontsize=9)
    ax0.legend(loc="lower right", fontsize=8)

    # ════════════════════════════════════════════════════════════════════
    #  Panel 0,2  —  Cpk Gauge
    # ════════════════════════════════════════════════════════════════════
    ax1 = fig.add_subplot(gs[0, 2])
    ax1.set_title("PROCESS CAPABILITY  ·  Cpk Gauge", loc="left", pad=8)
    ax1.set_facecolor(C["card"])

    cpk_mc = mc.get("cpk", float("nan"))
    # Draw semicircle gauge
    theta  = np.linspace(np.pi, 0, 300)
    zones  = [(0.0, 1.0, C["red"], "< 1.0  Poor"),
              (1.0, 1.33, C["orange"], "1.0–1.33  OK"),
              (1.33, 1.67, C["yellow"], "1.33–1.67  Good"),
              (1.67, 2.0, C["green"], "> 1.67  Excellent")]
    for z_lo, z_hi, zcol, _ in zones:
        t0 = np.pi - (z_lo / 2.0) * np.pi
        t1 = np.pi - (z_hi / 2.0) * np.pi
        t  = np.linspace(t0, t1, 60)
        for r_in, r_out in [(0.55, 0.95)]:
            ax1.fill_between(np.cos(t) * r_out, np.sin(t) * r_out,
                             np.cos(t) * r_in,  np.sin(t) * r_in,  # type: ignore
                             color=zcol, alpha=0.7)

    # Needle
    if not math.isnan(cpk_mc):
        cpk_clamped = min(max(cpk_mc, 0), 2.0)
        angle       = np.pi - (cpk_clamped / 2.0) * np.pi
        ax1.annotate("", xy=(0.75 * np.cos(angle), 0.75 * np.sin(angle)),
                     xytext=(0, 0),
                     arrowprops=dict(arrowstyle="-|>", color=C["text"],
                                     lw=2.5, mutation_scale=15))
        ax1.text(0, -0.15, f"Cpk = {cpk_mc:.3f}", ha="center",
                 fontsize=14, fontweight="bold", color=C["text"])
        ax1.text(0, -0.32, f"Yield = {mc['yield_pct']:.3f}%", ha="center",
                 fontsize=10, color=C["muted"])
        ax1.text(0, -0.48, f"Sigma = {mc['sigma_lvl']:.2f}σ", ha="center",
                 fontsize=10, color=C["muted"])

    # Zone labels
    for angle_deg, lbl in [(165,"Poor"), (140,"OK"), (115,"Good"), (90,"Excel.")]:
        a = np.radians(angle_deg)
        ax1.text(1.05*np.cos(a), 1.05*np.sin(a), lbl,
                 ha="center", va="center", fontsize=6.5, color=C["muted"])

    ax1.set_xlim(-1.2, 1.2)
    ax1.set_ylim(-0.6, 1.2)
    ax1.set_aspect("equal")
    ax1.axis("off")

    # ════════════════════════════════════════════════════════════════════
    #  Panel 1,0  —  Monte Carlo Histogram
    # ════════════════════════════════════════════════════════════════════
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_title("MONTE CARLO DISTRIBUTION  ·  N=100k", loc="left", pad=8)
    ax2.set_facecolor(C["card"])
    ax2.grid(True, zorder=0)

    samples = mc["samples"]
    n_bins  = 120
    counts, bin_edges, patches = ax2.hist(
        samples, bins=n_bins, density=True,
        color=C["mc"], alpha=0.6, edgecolor=C["bg"], linewidth=0.3, zorder=3)

    # Fit normal overlay
    mu, sigma = np.mean(samples), np.std(samples)
    x_fit     = np.linspace(mu - 5*sigma, mu + 5*sigma, 500)
    y_fit     = norm.pdf(x_fit, mu, sigma)
    ax2.plot(x_fit, y_fit, color=C["text"], lw=1.5, ls="-", zorder=5,
             label="Normal fit")

    # Requirement shading
    if req[0] is not None:
        ax2.axvline(req[0], color=C["req"], lw=1.5, ls="--", label="Req. Limits")
        ax2.axvline(req[1], color=C["req"], lw=1.5, ls="--")
        # Red out-of-spec tails
        x_lo = x_fit[x_fit < req[0]]
        x_hi = x_fit[x_fit > req[1]]
        ax2.fill_between(x_lo, norm.pdf(x_lo, mu, sigma),
                         alpha=0.55, color=C["red"], label="Out-of-Spec")
        ax2.fill_between(x_hi, norm.pdf(x_hi, mu, sigma),
                         alpha=0.55, color=C["red"])

    ax2.axvline(mu, color=C["yellow"], lw=1.2, ls="-.", label=f"Mean={mu:.4f}")
    ax2.set_xlabel("Gap Value (mm)", fontsize=9)
    ax2.set_ylabel("Probability Density", fontsize=9)
    ax2.legend(fontsize=7)

    # ════════════════════════════════════════════════════════════════════
    #  Panel 1,1  —  WC Contribution Pie
    # ════════════════════════════════════════════════════════════════════
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_title("WC TOLERANCE CONTRIBUTION  ·  %", loc="left", pad=8)
    ax3.set_facecolor(C["bg"])

    wedges, texts, autotexts = ax3.pie(
        sens["WC Contribution %"],
        labels=sens["Dimension"],
        autopct="%1.1f%%",
        colors=cmap6[:len(sens)],
        startangle=110,
        wedgeprops=dict(edgecolor=C["bg"], linewidth=1.8),
        textprops=dict(color=C["text"], fontsize=7),
        pctdistance=0.78,
    )
    for at in autotexts:
        at.set_fontsize(7)
        at.set_color(C["bg"])
        at.set_fontweight("bold")
    ax3.set_aspect("equal")

    # ════════════════════════════════════════════════════════════════════
    #  Panel 1,2  —  RSS Variance Pie
    # ════════════════════════════════════════════════════════════════════
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.set_title("RSS VARIANCE CONTRIBUTION  ·  %", loc="left", pad=8)
    ax4.set_facecolor(C["bg"])

    wedges2, texts2, autotexts2 = ax4.pie(
        sens["RSS Contribution %"],
        labels=sens["Dimension"],
        autopct="%1.1f%%",
        colors=cmap6[:len(sens)],
        startangle=110,
        wedgeprops=dict(edgecolor=C["bg"], linewidth=1.8),
        textprops=dict(color=C["text"], fontsize=7),
        pctdistance=0.78,
    )
    for at in autotexts2:
        at.set_fontsize(7)
        at.set_color(C["bg"])
        at.set_fontweight("bold")
    ax4.set_aspect("equal")

    # ════════════════════════════════════════════════════════════════════
    #  Panel 2,0  —  Sensitivity Bar
    # ════════════════════════════════════════════════════════════════════
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.set_title("SENSITIVITY  ·  ±Half-Band per Dimension", loc="left", pad=8)
    ax5.set_facecolor(C["card"])
    ax5.grid(axis="x", zorder=0)

    bars = ax5.barh(sens["Dimension"], sens["Half-Band ±"],
                    color=cmap6[:len(sens)],
                    edgecolor=C["bg"], height=0.52, zorder=3)
    rng = sens["Half-Band ±"].max() or 1
    for bar, val in zip(bars, sens["Half-Band ±"]):
        ax5.text(val + rng * 0.015, bar.get_y() + bar.get_height()/2,
                 f"±{val:.5f}", va="center", fontsize=7.5, color=C["text"])
    ax5.set_xlabel("±Half-Band (mm)", fontsize=9)

    # ════════════════════════════════════════════════════════════════════
    #  Panel 2,1  —  Sigma Level Bar
    # ════════════════════════════════════════════════════════════════════
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.set_title("SIGMA LEVEL & YIELD  ·  Method Comparison", loc="left", pad=8)
    ax6.set_facecolor(C["card"])
    ax6.grid(axis="y", zorder=0)

    method_labels = ["Worst-Case", "RSS", "Mod. RSS", "Monte Carlo"]
    sigma_vals    = [wc["sigma_lvl"], rss["sigma_lvl"],
                     mrss["sigma_lvl"], mc["sigma_lvl"]]
    yield_vals    = [wc["yield_pct"], rss["yield_pct"],
                     mrss["yield_pct"], mc["yield_pct"]]
    bar_cols      = [C["wc"], C["rss"], C["mrss"], C["mc"]]

    valid_sigma = [s if not math.isnan(s) else 0 for s in sigma_vals]
    bars2 = ax6.bar(method_labels, valid_sigma,
                    color=bar_cols, edgecolor=C["bg"],
                    width=0.55, zorder=3)
    for bar, sv, yv in zip(bars2, sigma_vals, yield_vals):
        if not math.isnan(sv):
            ax6.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.05,
                     f"{sv:.2f}σ\n{yv:.2f}%",
                     ha="center", fontsize=7.5, color=C["text"])

    # Reference lines
    for ref, lbl, col in [(3, "3σ (99.73%)", C["orange"]),
                           (6, "6σ (99.9997%)", C["green"])]:
        ax6.axhline(ref, color=col, lw=1.2, ls="--", alpha=0.7)
        ax6.text(3.6, ref + 0.05, lbl, fontsize=7, color=col)

    ax6.set_ylabel("Sigma Level", fontsize=9)
    ax6.set_ylim(0, max(7, max(valid_sigma) + 1.5))
    ax6.tick_params(axis="x", labelsize=8)

    # ════════════════════════════════════════════════════════════════════
    #  Panel 2,2  —  Summary Scorecard Table
    # ════════════════════════════════════════════════════════════════════
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.set_facecolor(C["surface"])
    ax7.axis("off")
    ax7.set_title("SUMMARY SCORECARD", loc="left", pad=8)

    cols = ["Method", "Gap Min", "Gap Max", "Cpk", "Yield %", "Status"]
    rows_data = []
    for res, lbl in [(wc, "Worst-Case"), (rss, "RSS"),
                     (mrss, "Mod. RSS"),
                     ({**mc, "gap_min": mc["gap_min"],
                       "gap_max": mc["gap_max"]}, "Monte Carlo")]:
        pf  = res["pass_fail"]
        cpk = res.get("cpk", float("nan"))
        yld = res.get("yield_pct", float("nan"))
        rows_data.append([
            lbl,
            f"{res['gap_min']:.5f}",
            f"{res['gap_max']:.5f}",
            f"{cpk:.3f}" if not math.isnan(cpk) else "N/A",
            f"{yld:.3f}%" if not math.isnan(yld) else "N/A",
            pf["status"],
        ])

    tbl = ax7.table(cellText=rows_data, colLabels=cols,
                    cellLoc="center", loc="center",
                    bbox=[0, 0.05, 1, 0.95])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)

    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor(C["border"])
        if row == 0:
            cell.set_facecolor(C["card"])
            cell.set_text_props(color=C["blue"], fontweight="bold")
        else:
            cell.set_facecolor(C["surface"] if row % 2 == 0 else C["card"])
            cell.set_text_props(color=C["text"])
            if col == 5:
                status = rows_data[row-1][5]
                cell.set_text_props(
                    color=C["green"] if "PASS" in status else C["red"],
                    fontweight="bold"
                )
            if col == 3:
                try:
                    cpk_v = float(rows_data[row-1][3])
                    color = C["green"] if cpk_v >= 1.33 else (
                            C["orange"] if cpk_v >= 1.0 else C["red"])
                    cell.set_text_props(color=color, fontweight="bold")
                except Exception:
                    pass

    plt.figtext(0.05, 0.012,
                "▸ Worst-Case: 100% yield, conservative   "
                "▸ RSS: ±3σ normal, ~99.73%   "
                "▸ Modified RSS: Bender k=1.5   "
                "▸ Monte Carlo: 100k simulations, empirical yield   "
                "▸ Cpk ≥ 1.33 = capable process",
                fontsize=7.5, color=C["muted"])

    plt.tight_layout(rect=[0, 0.02, 1, 0.93])

    if save:
        plt.savefig(save, dpi=180, bbox_inches="tight", facecolor=C["bg"])
        print(f"  ✔ Dashboard saved → {save}")
    plt.show()
    return fig


# ════════════════════════════════════════════════════════════════════════════
#  TEXT REPORT  (console / Colab cell output)
# ════════════════════════════════════════════════════════════════════════════

def print_report(report: dict):
    mc   = report["monte_carlo"]
    wc   = report["worst_case"]
    rss  = report["rss"]
    mrss = report["modified_rss"]
    sens = report["sensitivity"]
    req  = report["gap_req"]

    W = 70
    DIV  = "═" * W
    SDIV = "─" * W

    def row(label, val, color=""):
        print(f"  {label:<28} {val}")

    print(f"\n{DIV}")
    print(f"  TOLERANCE STACK-UP ANALYSIS REPORT")
    print(f"  {report['name']}")
    print(f"  Industry : {report['industry']}")
    print(f"{SDIV}")
    print(f"  Nominal Gap          : {report['nominal_gap']:.6f} mm")
    print(f"  Requirement          : [{req[0]}, {req[1]}] mm")
    print(f"  Dimensions in loop   : {report['n_dims']}")
    print(f"{DIV}")

    fmt = "{:<22} {:>10} {:>10} {:>10} {:>8} {:>8}"
    print(fmt.format("Method", "Gap Min", "Gap Max", "±Var", "Cpk", "Yield%"))
    print(SDIV)
    for res, lbl in [(wc,"Worst-Case"), (rss,"RSS"), (mrss,"Mod. RSS"),
                     ({**mc,"gap_min":mc["gap_min"],"gap_max":mc["gap_max"],
                       "variation":mc["variation"],"cpk":mc["cpk"],
                       "yield_pct":mc["yield_pct"]}, "Monte Carlo")]:
        cpk = res.get("cpk", float("nan"))
        yld = res.get("yield_pct", float("nan"))
        pf  = res["pass_fail"]["status"]
        print(fmt.format(
            lbl,
            f"{res['gap_min']:.5f}",
            f"{res['gap_max']:.5f}",
            f"±{res['variation']:.5f}",
            f"{cpk:.3f}" if not math.isnan(cpk) else "N/A",
            f"{yld:.3f}%" if not math.isnan(yld) else "N/A",
        ) + f"  {pf}")

    print(f"{DIV}")
    print(f"  MONTE CARLO DETAILS  (N = {mc['samples'].shape[0]:,})")
    print(SDIV)
    print(f"  Mean Gap       : {np.mean(mc['samples']):.6f} mm")
    print(f"  Std Dev (σ)    : {mc['std']:.6f} mm")
    print(f"  Cp             : {mc['cp']:.4f}")
    print(f"  Cpk            : {mc['cpk']:.4f}")
    print(f"  Yield          : {mc['yield_pct']:.4f} %")
    print(f"  Sigma Level    : {mc['sigma_lvl']:.2f} σ")

    print(f"{DIV}")
    print(f"  SENSITIVITY ANALYSIS")
    print(SDIV)
    print(sens[["Dimension","Half-Band ±",
                "WC Contribution %","RSS Contribution %",
                "Sigma (σ)","Distribution"]].to_string(index=False))
    print(f"{DIV}\n")


# ════════════════════════════════════════════════════════════════════════════
#  MAIN  —  Run all three industry presets
# ════════════════════════════════════════════════════════════════════════════

def main():
    presets = [
        (preset_automotive,    "stackup_tesla_ev.png"),
        (preset_semiconductor, "stackup_apple_silicon.png"),
        (preset_aerospace,     "stackup_aerospace.png"),
    ]

    for preset_fn, fname in presets:
        sa     = preset_fn()
        report = sa.run()

        print_report(report)
        plot_dashboard(report, save=fname)

        print(f"  ✔  Analysis complete: {sa.name}")
        print(f"  ✔  Chart saved       : {fname}")
        print()


if __name__ == "__main__":
    main()

# ════════════════════════════════════════════════════════════════════════════
#  HOW TO USE IN GOOGLE COLAB
# ════════════════════════════════════════════════════════════════════════════
#
#  Cell 1 — Install dependencies:
#    !pip install numpy pandas matplotlib scipy -q
#
#  Cell 2 — Upload and run:
#    %run tolerance_stackup_colab.py
#
#  OR paste entire file and call:
#    main()
#
#  Custom assembly:
#    sa = StackUpAnalysis("My Assembly", gap_min=0.05, gap_max=0.20)
#    sa.add(
#        Dimension("Part A", 50.00, 0.05, 0.00,  direction=+1),
#        Dimension("Part B", 49.90, 0.00, 0.04,  direction=-1),
#    )
#    report = sa.run()
#    print_report(report)
#    plot_dashboard(report)
#
# ════════════════════════════════════════════════════════════════════════════

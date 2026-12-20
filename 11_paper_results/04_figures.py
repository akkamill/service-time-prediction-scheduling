"""Figures for the revised manuscript. Each is saved as PNG (600 dpi) and PDF (vector) in figures/.

R1  Balanced cost against Model A, 2019, four scenarios: the paper's design and the same total booked time (240 min).
R2  Waiting, idle time and overtime of every strategy, both designs (absolute values).
R3  The 103 calibration settings: how often each strategy is clearly better, not clearly different or clearly worse than Model A.
R4  Validation on 2019 by session size: observed against simulated idle time and span of consultation starts.
Colours follow the manuscript: orange = plain slots, blue = tuned slot profile, grey = references.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rev_common import *  # noqa: E402,F403

INK, MUTED, GRID = "#191919", "#666666", "#e4e3de"
ORANGE, BLUE, GREY = "#f47230", "#257de0", "#8c8c8c"
BETTER, NEUTRAL, WORSE = "#257de0", "#d9d9d6", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "pdf.fonttype": 42})

ORDER = ["First visit", "First visit × cancer", "Model B (K=3)", "Model B (K=4)", "Model C (absolute-error)", "Model C (squared-error)",
         "Model A, tuned shape", "First visit × cancer, tuned shape", "Model C, tuned shape", "Perfect information"]
LABEL = {"Model C (absolute-error)": "Model C, absolute-error loss", "Model C (squared-error)": "Model C, squared-error loss",
         "First visit × cancer": "First visit × cancer", "Model B (K=3)": "Model B, 3 clusters", "Model B (K=4)": "Model B, 4 clusters",
         "First visit × cancer, tuned shape": "First visit × cancer, tuned profile", "Model A, tuned shape": "Model A, tuned profile",
         "Model C, tuned shape": "Model C (squared-error), tuned profile", "Perfect information": "Perfect information (reference)", "Model A": "Model A (baseline)",
         "First visit": "First visit"}
DESIGN_LABEL = {"paper": "Strategy-specific booked time (scales tuned on 2018)", "equal240": "Same booked time for all strategies (240 min per session)",
                "equalA": "Same booked time for all strategies (Model A's total)"}


def colour(name):
    return GREY if name.startswith("Perfect") or name == "Model A" else (BLUE if "shape" in name else ORANGE)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=600, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


diffs = pd.read_csv(OUT / "main_differences.csv")
summary = pd.read_csv(OUT / "main_summary.csv")


def figure_r1(designs, name, include_perfect=False):
    order = [o for o in ORDER if include_perfect or not o.startswith("Perfect")]
    d = diffs[(diffs.against == REFERENCE) & (diffs.metric == "cost_Balanced")]
    fig, axes = plt.subplots(len(designs), 4, figsize=(7.2, 1.0 + 2.15 * len(designs)), sharey=True, squeeze=False)
    allp = d[d.design.isin(designs) & d.policy.isin(order)]
    lim = max(allp.ci_high.abs().max(), allp.ci_low.abs().max()) * 1.08
    for i, design in enumerate(designs):
        part_d = d[d.design == design]
        for j, sc in enumerate(SCEN_ORDER):
            ax = axes[i, j]
            part = part_d[part_d.scenario == sc].set_index("policy").reindex(order)
            y = np.arange(len(order))[::-1]
            cols = [colour(o) for o in order]
            ax.axvline(0, color=MUTED, lw=0.8)
            ax.hlines(y, part.ci_low, part.ci_high, color=cols, lw=1.6)
            ax.scatter(part.difference, y, color=cols, s=22, zorder=3, edgecolor="white", linewidth=0.8)
            ax.set_xlim(-lim, lim)
            ax.grid(axis="x", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(f"{SHORT[sc]} arrivals")
        axes[i, 0].set_yticks(np.arange(len(order))[::-1])
        axes[i, 0].set_yticklabels([LABEL[o] for o in order], fontsize=7)
        axes[i, 0].annotate(DESIGN_LABEL[design], xy=(0, 1), xycoords="axes fraction", xytext=(-150, 16 if i == 0 else 8), textcoords="offset points",
                            fontsize=8, color=INK, style="italic", ha="left")
    handles = [plt.Line2D([], [], color=c, marker="o", lw=1.6, markersize=4.5, label=l) for c, l in [(ORANGE, "Plain slots"), (BLUE, "Tuned slot profile")]]
    if include_perfect:
        handles.append(plt.Line2D([], [], color=GREY, marker="o", lw=1.6, markersize=4.5, label="Reference"))
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.02 - 0.03 * (2 - len(designs))))
    fig.supxlabel("Difference in balanced cost against Model A in the same design (minutes per session)", x=0.6, y=0.065, fontsize=8)
    fig.text(0.99, 0.0, "Points: mean over 194 sessions × 40 runs; lines: 95% session-bootstrap intervals. Below zero = lower cost than Model A.",
             ha="right", va="top", fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    save(fig, name)


figure_r1(["paper", "equal240"], "figR1_cost_vs_model_a_two_designs")
figure_r1(["paper"], "figR1a_cost_vs_model_a_paper_design")
figure_r1(["equal240"], "figR1b_cost_vs_model_a_equal240", include_perfect=True)


# ------------------------------------------------------------------ R2: individual measures, absolute values
def figure_r2(design, name):
    order = ["Model A", *[o for o in ORDER if not o.startswith("Perfect")]]
    s = summary[summary.design == design]
    measures = [("mean_wait", "Waiting time\n(min per patient)"), ("idle_min", "Physician idle time\n(min per session)"), ("overtime_min", "Overtime\n(min per session)")]
    fig, axes = plt.subplots(len(measures), 4, figsize=(7.2, 6.4), sharey=True)
    for i, (m, lab) in enumerate(measures):
        hi = s[m].max() * 1.12
        for j, sc in enumerate(SCEN_ORDER):
            ax = axes[i, j]
            part = s[s.scenario == sc].set_index("policy").reindex(order)
            y = np.arange(len(order))[::-1]
            ax.hlines(y, 0, part[m], color=GRID, lw=1.2)
            ax.scatter(part[m], y, color=[colour(o) for o in order], s=18, zorder=3, edgecolor="white", linewidth=0.6)
            ax.axvline(part.loc["Model A", m], color=GREY, lw=0.7, ls=(0, (3, 2)))
            ax.set_xlim(0, hi)
            ax.grid(axis="x", color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(f"{SHORT[sc]} arrivals")
            if j == 0:
                ax.set_ylabel(lab, fontsize=7.5)
        axes[i, 0].set_yticks(np.arange(len(order))[::-1])
        axes[i, 0].set_yticklabels([LABEL[o] for o in order], fontsize=6.5)
    handles = [plt.Line2D([], [], color=c, marker="o", lw=0, markersize=4.5, label=l) for c, l in [(GREY, "Model A (baseline)"), (ORANGE, "Plain slots"), (BLUE, "Tuned slot profile")]]
    handles.append(plt.Line2D([], [], color=GREY, lw=0.7, ls=(0, (3, 2)), label="Model A level"))
    fig.legend(handles=handles, loc="lower center", ncol=4)
    fig.suptitle(DESIGN_LABEL[design], x=0.01, ha="left", fontsize=8.5, style="italic")
    fig.tight_layout(rect=(0, 0.035, 1, 0.98))
    save(fig, name)


figure_r2("paper", "figR2a_measures_paper_design")
figure_r2("equal240", "figR2b_measures_equal240")


# ------------------------------------------------------------------ R3: 103 settings
counts = pd.read_csv(OUT / "settings103_counts.csv")


def figure_r3(name, designs=("paper", "equal240")):
    order = [o for o in ORDER if not o.startswith("Perfect")]
    c = counts[counts.metric == "cost_Balanced"]
    fig, axes = plt.subplots(1, len(designs), figsize=(7.2, 2.9), sharey=True)
    for ax, design in zip(np.atleast_1d(axes), designs):
        part = c[c.design == design].set_index("policy").reindex(order)
        y = np.arange(len(order))[::-1]
        left = np.zeros(len(order))
        for col, fill, lab in [("clearly_better", BETTER, "Clearly lower cost"), ("no_clear_difference", NEUTRAL, "No clear difference"), ("clearly_worse", WORSE, "Clearly higher cost")]:
            v = part[col].to_numpy(float)
            ax.barh(y, v, left=left, color=fill, height=0.7, edgecolor="white", linewidth=1, label=lab)
            for yy, l, vv in zip(y, left, v):
                if vv >= 8:
                    ax.text(l + vv / 2, yy, f"{int(vv)}", ha="center", va="center", fontsize=6.5, color="white" if fill != NEUTRAL else INK)
            left += v
        ax.set_xlim(0, 103)
        ax.set_xticks([0, 25, 50, 75, 103])
        ax.set_title(DESIGN_LABEL[design].replace(" (scales tuned on 2018)", "\n(scales tuned on 2018)").replace(" for all strategies", "\nfor all strategies"), fontweight="normal", style="italic")
        ax.set_xlabel("Calibration settings (of 103)")
    np.atleast_1d(axes)[0].set_yticks(np.arange(len(order))[::-1])
    np.atleast_1d(axes)[0].set_yticklabels([LABEL[o] for o in order], fontsize=6.8)
    fig.legend(*np.atleast_1d(axes)[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.6, 0.0))
    fig.text(0.99, -0.04, "Balanced cost vs Model A; 'clearly' = 95% session-bootstrap interval excludes zero (10 runs per session and setting).", ha="right", fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.subplots_adjust(wspace=0.08)
    save(fig, name)


figure_r3("figR3_settings103")


# ------------------------------------------------------------------ R4: validation by session size
val = pd.read_csv(ROOT / "07_final_test/results/simulation_check.csv")
groups = ["up to 12", "13-15", "16-18", "19-21", "22+"]
sim_col = [c for c in val.columns if c.startswith("Calibrated")][0]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
for ax, (kind, lab) in zip(axes, [("idle", "Visible idle time, as the clinic records it (min per session)"), ("span", "Span of consultation starts (min)")]):
    rows = val.set_index("target").loc[[f"{kind}, {g}" for g in groups]]
    x = np.arange(len(groups))
    ax.errorbar(x - 0.09, rows.observed, yerr=1.96 * rows.standard_error, fmt="o", color=INK, ms=4.5, lw=1.2, capsize=0, label="Observed 2019 (95% interval)")
    ax.scatter(x + 0.09, rows[sim_col], marker="D", s=22, color=BLUE, zorder=3, label="Simulated (calibrated on 2018, not refitted)")
    ax.set_xticks(x)
    ax.set_xticklabels([g.replace("-", "–") for g in groups])
    ax.set_xlabel("Patients per session")
    ax.set_title(lab, fontweight="normal")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)
axes[0].legend(loc="upper right", fontsize=6.8)
fig.tight_layout()
save(fig, "figR4_validation_by_session_size")
print("figures written:", sorted(p.name for p in FIG.glob("*.png")))


# ------------------------------------------------------------------ R5: cost against total booked time
curves = pd.read_csv(OUT / "sweep_curves.csv")
STYLE = {"Model A": (ORANGE, (0, (4, 2)), "o", "Model A, plain slots"), "Model C (squared-error)": (ORANGE, "-", "o", "Model C, plain slots"),
         "Model A, tuned shape": (BLUE, (0, (4, 2)), "s", "Model A, tuned profile"), "Model C, tuned shape": (BLUE, "-", "s", "Model C, tuned profile"),
         "Perfect information": (GREY, (0, (1, 1.5)), None, "Perfect information (reference)")}
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.7), sharex=True)
for ax, sc in zip(axes, SCEN_ORDER):
    part = curves[curves.scenario == sc]
    for name, (c, ls, mk, lab) in STYLE.items():
        p = part[part.policy == name].sort_values("k")
        ax.plot(p.booked_min, p.cost_Balanced, color=c, ls=ls, lw=1.5, marker=mk, ms=3, label=lab)
    ax.axvline(240, color=MUTED, lw=0.6, ls=(0, (1, 2)))
    ax.set_title(f"{SHORT[sc]} arrivals")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xticks([190, 210, 230, 250])
axes[0].set_ylabel("Balanced cost (min per session)")
fig.supxlabel("Total booked time (mean minutes per session; every strategy rescaled to the same total)", fontsize=8, y=0.2)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7)
fig.tight_layout(rect=(0, 0.22, 1, 1))
save(fig, "figR5_cost_vs_booked_time")
print("R5 written")

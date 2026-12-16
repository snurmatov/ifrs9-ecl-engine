"""Charts for the README and memo. Legends sit above the plot, outside the data."""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "output"
NAVY, TEAL, GREY, RED, SAND = "#1f3a5f", "#2a9d8f", "#9aa5b1", "#c8553d", "#e9c46a"
SCN = {"Upside": TEAL, "Baseline": GREY, "Adverse": SAND, "Severely adverse": RED}


def finish(fig, ax, title, name, ncol=2, legend=True):
    fig.suptitle(title, x=0.01, ha="left", weight="bold", fontsize=11.5)
    if legend:
        ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=ncol, borderaxespad=0.2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / name, dpi=170)
    plt.close(fig)


def charts(stage_tab, trig_tab, scn_tab, paths, weights, bt_bands, bt, hz, benchmarks):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e9ed", "axes.axisbelow": True})
    pct = lambda v, _: f"{v:.0%}"

    s = stage_tab.drop(index="Total")
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    x = np.arange(3)
    ax.bar(x - 0.2, s.exposure / s.exposure.sum(), 0.38, color=GREY, label="Share of exposure")
    ax.bar(x + 0.2, s.ecl / s.ecl.sum(), 0.38, color=NAVY, label="Share of expected loss")
    for i in range(3):
        ax.text(i - 0.2, s.exposure.iloc[i] / s.exposure.sum() + 0.015, f"{s.exposure.iloc[i]/s.exposure.sum():.1%}", ha="center")
        ax.text(i + 0.2, s.ecl.iloc[i] / s.ecl.sum() + 0.015, f"{s.ecl.iloc[i]/s.ecl.sum():.1%}", ha="center", weight="bold")
    ax.set_xticks(x, [f"{l}\ncoverage {c:.1%}" for l, c in zip(["Stage 1: performing", "Stage 2: risk has risen", "Stage 3: in default"], s.coverage)])
    ax.yaxis.set_major_formatter(pct); ax.set_ylim(0, 1.08)
    finish(fig, ax, "Where the exposure sits and where the expected loss comes from", "chart_ecl_by_stage.png")

    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    q = np.arange(len(paths))
    for n in paths:
        ax.plot(q, paths[n], color=SCN[n], lw=2, label=f"{n} ({weights[n]:.0%})")
    ax.axvline(12, color=GREY, ls=":", lw=1)
    ax.text(12.2, paths.to_numpy().max() * 0.98, "after 2022 Q1:\nreturn to baseline", fontsize=8.5, color="#555", va="top")
    ax.set_xticks(q[::4], [str(i)[:4] for i in paths.index[::4]])
    ax.set_ylabel("Unemployment rate, %"); ax.set_ylim(2.5, paths.to_numpy().max() + 0.6)
    finish(fig, ax, "Unemployment in each scenario, with the weight measured from history", "chart_scenarios.png", ncol=4)

    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    sc = scn_tab
    cols = [SCN[n] for n in sc.index[:-1]] + [NAVY]
    ax.bar(range(len(sc)), sc.ecl_if_100pct_weight / 1e6, 0.6, color=cols)
    top = sc.ecl_if_100pct_weight.max() / 1e6
    for i, (n, r) in enumerate(sc.iterrows()):
        ax.text(i, r.ecl_if_100pct_weight / 1e6 + top * 0.015, f"${r.ecl_if_100pct_weight/1e6:,.0f}m\n{r.coverage:.2%}",
                ha="center", weight="bold" if n == "Probability-weighted" else None)
    ax.set_xticks(range(len(sc)), [f"{n}\n({r.weight:.0%})" if n != "Probability-weighted" else "Probability-\nweighted" for n, r in sc.iterrows()])
    ax.set_ylabel("Expected credit loss, $m"); ax.set_ylim(0, top * 1.18)
    finish(fig, ax, "Expected credit loss if each scenario had a 100% weight", "chart_ecl_by_scenario.png", legend=False)

    fig, axes = plt.subplots(1, len(bt_bands), figsize=(7.6, 3.9), sharey=True)
    for ax, (k, b) in zip(np.atleast_1d(axes), bt_bands.items()):
        ax.bar(b.index - 0.2, b.predicted_loss / 1e6, 0.38, color=GREY, label="Predicted 12-month loss")
        ax.bar(b.index + 0.2, b.realised_loss / 1e6, 0.38, color=NAVY, label="Loss that followed")
        ratio = bt.loc[k, "loss_ratio_predicted_to_realised"]
        ax.set_title(f"As at {k}: predicted / realised = {ratio:.0%}", fontsize=9.5, loc="left")
        ax.set_xticks(b.index); ax.set_xlabel("PD band (10 = riskiest)")
    np.atleast_1d(axes)[0].set_ylabel("$m")
    fig.suptitle("Back-test: the model run on past dates against what happened next", x=0.01, ha="left", weight="bold", fontsize=11.5)
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper left", bbox_to_anchor=(0.06, 0.93), ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.88)); fig.savefig(OUT / "chart_backtest.png", dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    a, b = hz[36].iloc[:34], hz[60].iloc[:58]          # the last two months are maturity, not early repayment
    ax.plot(a.index, a.default, color=NAVY, lw=2, label="Default, 36-month loan")
    ax.plot(b.index, b.default, color=NAVY, lw=2, ls="--", label="Default, 60-month loan")
    ax.plot(a.index, a.prepay, color=TEAL, lw=2, label="Early repayment, 36-month")
    ax.plot(b.index, b.prepay, color=TEAL, lw=2, ls="--", label="Early repayment, 60-month")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1%}"); ax.set_xlabel("Months since the loan was issued"); ax.set_ylabel("Chance per month")
    finish(fig, ax, "Monthly chance of default and of early repayment, median borrower", "chart_hazards.png", ncol=2)

    t = trig_tab.drop(index="Stage 1")
    small = t.ecl < 1e6
    if small.any():
        t = t[~small].copy()
    t = t.rename(index={"Stage 3": "Stage 3: in default (90+ days)"}).sort_values("ecl")
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    ax.barh(range(len(t)), t.ecl / 1e6, 0.6, color=[RED if i.startswith("Stage 3") else NAVY for i in t.index])
    for i, (n, r) in enumerate(t.iterrows()):
        ax.text(r.ecl / 1e6 + t.ecl.max() / 1e6 * 0.01, i, f"\\${r.ecl/1e6:,.0f}m on \\${r.exposure/1e6:,.0f}m of loans", va="center")
    ax.set_yticks(range(len(t)), t.index); ax.set_xlim(0, t.ecl.max() / 1e6 * 1.45); ax.set_xlabel("Expected credit loss, $m")
    ax.grid(axis="y", visible=False)
    finish(fig, ax, "Stage 2 and Stage 3 by the reason a loan is there", "chart_stage_triggers.png", legend=False)

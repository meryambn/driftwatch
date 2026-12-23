"""Figures, tables and summary statistics for the driftwatch paper."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, TAB = ROOT / "results", ROOT / "paper" / "figures", ROOT / "paper" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
EST = {"est_ac": "Avg. confidence", "est_doc": "DoC", "est_atc": "ATC", "est_iw": "Importance weighting"}
HARM = 0.05  # an accuracy drop of at least 5 points is "harmful"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def prf(alarm: np.ndarray, event: np.ndarray) -> dict:
    tp, fp, fn = int((alarm & event).sum()), int((alarm & ~event).sum()), int((~alarm & event).sum())
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if p == p and r == r and p + r > 0 else float("nan")
    return {"precision": p, "recall": r, "f1": f, "alarm_rate": float(alarm.mean())}


def main() -> None:
    df = pd.read_csv(RES / "main.csv.gz")
    df["drop"] = df.source_acc - df.true_acc
    df["harmful"] = df["drop"] >= HARM
    summary: dict = {"n_windows": int(len(df)), "harmful_fraction": float(df.harmful.mean())}

    # ------------------------------------------ estimation error by shift family
    fam = df[df.severity > 0]
    mae = {}
    for e in EST:
        mae[e] = (fam[e] - fam.true_acc).abs().groupby(fam["shift"]).mean()
    mae_df = pd.DataFrame(mae)
    summary["mae_by_shift"] = mae_df.round(4).to_dict()
    summary["mae_overall_excl_concept"] = {e: float((fam[fam["shift"] != "concept"][e] - fam[fam["shift"] != "concept"].true_acc)
                                                    .abs().mean()) for e in EST}
    lines = [f"{s} & " + " & ".join(f"{100*mae_df.loc[s, e]:.1f}" for e in EST) + r" \\" for s in mae_df.index]
    (TAB / "mae.tex").write_text("\\begin{tabular}{l" + "r" * len(EST) + "}\n\\toprule\nShift & "
                                 + " & ".join(EST.values()) + " \\\\\n\\midrule\n" + "\n".join(lines)
                                 + "\n\\bottomrule\n\\end{tabular}\n")

    # -------------------------------------- alarms: drift tests vs estimators
    rules = {
        "KS test (Bonferroni)": df.ks_alarm.astype(bool),
        "PSI > 0.1": df.psi > 0.1,
        "Domain classifier AUC > 0.6": df.c2st_auc > 0.6,
        "ATC drop >= 5 pts": (df.source_acc - df.est_atc) >= HARM,
        "DoC drop >= 5 pts": (df.source_acc - df.est_doc) >= HARM,
        "IW drop >= 5 pts": (df.source_acc - df.est_iw) >= HARM,
    }
    ev = df.harmful.to_numpy()
    no_concept = (df["shift"] != "concept").to_numpy()
    harmless = (df["shift"] == "harmless").to_numpy() & ~ev
    rows = []
    for name, alarm in rules.items():
        a = alarm.to_numpy()
        m_all, m_nc = prf(a, ev), prf(a[no_concept], ev[no_concept])
        fa_harmless = float(a[harmless].mean())
        summary.setdefault("alarms", {})[name] = {"all": m_all, "excl_concept": m_nc, "false_alarm_harmless": fa_harmless}
        rows.append(f"{name} & {100*m_nc['precision']:.1f} & {100*m_nc['recall']:.1f} & {100*m_nc['f1']:.1f} & "
                    f"{100*m_all['recall']:.1f} & {100*fa_harmless:.1f}" + r" \\")
    (TAB / "alarms.tex").write_text(
        "\\begin{tabular}{lrrrrr}\n\\toprule\n & \\multicolumn{3}{c}{excl.\\ concept drift} & all shifts & harmless shift \\\\\n"
        "Alarm rule & Precision & Recall & F1 & Recall & False-alarm rate \\\\\n\\midrule\n" + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n")

    # ---------------------------------------- figure: estimate vs truth scatter
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharex=True, sharey=True)
    colors = {"noise": "#1f77b4", "blur": "#17becf", "translate": "#9467bd", "occlude": "#8c564b",
              "scale-informative": "#e377c2", "harmless": "#2ca02c", "label": "#ff7f0e", "concept": "#d62728"}
    for ax, e in zip(axes, ["est_atc", "est_doc", "est_iw"]):
        for s, g in df.groupby("shift"):
            ax.scatter(g.true_acc, g[e], s=3, alpha=0.35, color=colors.get(s, "0.5"), label=s)
        ax.plot([0, 1], [0, 1], ":", color="0.4", lw=1)
        ax.set_title(EST[e], fontsize=8)
        ax.set_xlabel("true accuracy")
    axes[0].set_ylabel("estimated accuracy (no labels)")
    axes[-1].legend(fontsize=5.5, frameon=False, markerscale=3, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "estimates.pdf")
    fig.savefig(FIG / "estimates.png", dpi=200)
    plt.close(fig)

    # --------------------------------------------- figure: severity curves (digits, logreg)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for ax, (dset, model) in zip(axes, [("digits", "logreg"), ("digits", "mlp")]):
        g = df[(df.dataset == dset) & (df.model == model)]
        for s in ["noise", "harmless", "label", "concept"]:
            gg = g[g["shift"] == s].groupby("severity")
            ax.plot(gg.true_acc.mean().index, gg.true_acc.mean().values, "-", color=colors[s], label=f"{s}: true")
            ax.plot(gg.est_atc.mean().index, gg.est_atc.mean().values, "--", color=colors[s], label=f"{s}: ATC")
            ax.plot(gg.ks_alarm.mean().index, gg.ks_alarm.mean().values, ":", color=colors[s], lw=0.8)
        ax.set_title(f"{dset} / {model}  (dotted = KS alarm rate)", fontsize=7.5)
        ax.set_xlabel("shift severity")
    axes[0].set_ylabel("accuracy / alarm rate")
    axes[1].legend(fontsize=5.2, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "severity.pdf")
    fig.savefig(FIG / "severity.png", dpi=200)
    plt.close(fig)

    # -------------------------------------------- window-size study
    ws_path = RES / "window_size.csv.gz"
    if ws_path.exists():
        ws = pd.read_csv(ws_path)
        ws["drop"] = ws.source_acc - ws.true_acc
        fig, ax = plt.subplots(figsize=(3.8, 2.6))
        for s, col in [("none", "0.5"), ("harmless", "#2ca02c"), ("noise", "#1f77b4")]:
            g = ws[ws["shift"] == s].groupby("window_size")
            ax.plot(g.ks_alarm.mean().index, g.ks_alarm.mean().values, "-o", ms=3, color=col, label=f"KS alarm: {s} (sev. 1)")
            summary.setdefault("window_size", {})[s] = {"ks_alarm": g.ks_alarm.mean().round(3).to_dict(),
                                                        "mean_true_drop": g["drop"].mean().round(4).to_dict()}
        ax.set_xscale("log")
        ax.set_xlabel("monitoring window size")
        ax.set_ylabel("drift alarm rate")
        ax.legend(fontsize=6.5, frameon=False)
        fig.tight_layout()
        fig.savefig(FIG / "window_size.pdf")
        fig.savefig(FIG / "window_size.png", dpi=200)
        plt.close(fig)

    # per-model summary of harmless shift effect
    h = df[(df["shift"] == "harmless") & (df.severity == 5)]
    summary["harmless_sev5_drop_by_model"] = h.groupby(["dataset", "model"])["drop"].mean().round(4).to_dict()
    summary["harmless_sev5_drop_by_model"] = {f"{k[0]}/{k[1]}": v for k, v in summary["harmless_sev5_drop_by_model"].items()}
    (RES / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in ["mae_overall_excl_concept", "harmless_sev5_drop_by_model"]}, indent=1))
    for n, v in summary["alarms"].items():
        print(f"{n:30s} P={v['excl_concept']['precision']:.2f} R={v['excl_concept']['recall']:.2f} "
              f"F1={v['excl_concept']['f1']:.2f} FA_harmless={v['false_alarm_harmless']:.2f}")


if __name__ == "__main__":
    main()

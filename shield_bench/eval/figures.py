"""Generate result figures for the empirical study (Figures 4-7)."""
import argparse, os, json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 14
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 13
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['figure.titlesize'] = 15
plt.rcParams['savefig.dpi'] = 200


CONFIG_ORDER = ["NoHealer", "OpenLoop_NoVerify", "ClosedLoop_NoShadow",
                "ClosedLoop_NoMemory", "ClosedLoop_Full"]
CONFIG_LABELS = {
    "NoHealer": "No Healer\n(observe only)",
    "OpenLoop_NoVerify": "Open-Loop\n(no verifier)",
    "ClosedLoop_NoShadow": "Closed-Loop\n(no shadow)",
    "ClosedLoop_NoMemory": "Closed-Loop\n(no memory)",
    "ClosedLoop_Full": "Closed-Loop\n(full)",
}
CONFIG_COLORS = {
    "NoHealer":            "#9e9e9e",
    "OpenLoop_NoVerify":   "#ef5350",
    "ClosedLoop_NoShadow": "#ffa726",
    "ClosedLoop_NoMemory": "#42a5f5",
    "ClosedLoop_Full":     "#66bb6a",
}


def fig4_auto_resolution_per_config(df: pd.DataFrame, out_path: str):
    """Bar chart: auto-resolution rate per configuration."""
    rates = df.groupby("config")["final_success"].mean().reindex(CONFIG_ORDER)
    n_per = df.groupby("config").size().reindex(CONFIG_ORDER)
    # 95% CI via Wilson approximation
    se = np.sqrt(rates * (1 - rates) / n_per)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
    xs = np.arange(len(rates))
    bars = ax.bar(xs, rates, yerr=1.96 * se, capsize=5,
                  color=[CONFIG_COLORS[c] for c in CONFIG_ORDER],
                  edgecolor='black', linewidth=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([CONFIG_LABELS[c] for c in CONFIG_ORDER], fontsize=13)
    ax.set_ylabel("Auto-resolution rate", fontsize=14)
    ax.set_title("Fig. 4. Auto-resolution rate by configuration\n"
                 "(60 incidents per config; 95% CI; lower bound 0)", fontsize=15)
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', alpha=0.3)
    for x, r in zip(xs, rates):
        ax.text(x, r + 0.04, f"{r:.1%}", ha='center', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, facecolor='white')
    plt.close()
    print(f"  -> {out_path}")


def fig5_heatmap_per_class(df: pd.DataFrame, out_path: str):
    """Heatmap: auto-resolution rate per (config × fault_class)."""
    pivot = df.groupby(["config", "fault_class"])["final_success"].mean().unstack(fill_value=np.nan)
    pivot = pivot.reindex(CONFIG_ORDER)

    fig, ax = plt.subplots(figsize=(12, 6), dpi=200)
    im = ax.imshow(pivot.values, cmap="RdYlGn", vmin=0, vmax=1, aspect='auto')

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha='right', fontsize=13)
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels([CONFIG_LABELS[c].replace("\n", " ") for c in pivot.index], fontsize=13)

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            ax.text(j, i, f"{v:.2f}" if not np.isnan(v) else "—",
                    ha='center', va='center',
                    color="black" if 0.3 < v < 0.7 else "white" if v > 0.7 else "white",
                    fontsize=13, fontweight='bold')

    ax.set_title("Fig. 5. Auto-resolution rate by (configuration × fault class)\n"
                 "n=5 seeds per cell; green = resolved, red = unresolved/escalated", fontsize=15)
    cbar = plt.colorbar(im, ax=ax, label="Auto-resolution rate")
    cbar.ax.tick_params(labelsize=12)
    cbar.set_label("Auto-resolution rate", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, facecolor='white')
    plt.close()
    print(f"  -> {out_path}")


def fig6_verifier_decisions(df: pd.DataFrame, adv: pd.DataFrame, out_path: str):
    """Verifier ground-truth confusion matrix + adversarial highlight."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=200,
                                    gridspec_kw={'width_ratios': [1.1, 1]})

    # LEFT: Confusion matrix on the main study
    cl = df[df["config"] == "ClosedLoop_Full"]
    ol = df[df["config"] == "OpenLoop_NoVerify"]
    cl_idx = cl.set_index(["fault_id", "seed"])
    ol_idx = ol.set_index(["fault_id", "seed"])
    common = cl_idx.index.intersection(ol_idx.index)

    tp = fp = fn = tn = 0
    for key in common:
        cl_row = cl_idx.loc[key]
        ol_row = ol_idx.loc[key]
        rej = bool(cl_row["remediation_attempted"]) and not bool(cl_row["certificate_granted"])
        unsafe_truth = (not bool(ol_row["final_success"])) or bool(ol_row["introduced_regression"])
        if not cl_row["remediation_attempted"] and not ol_row["remediation_attempted"]:
            continue
        if rej and unsafe_truth: tp += 1
        elif rej and not unsafe_truth: fp += 1
        elif not rej and unsafe_truth: fn += 1
        else: tn += 1

    cm = np.array([[tp, fp], [fn, tn]])
    labels = [["TP\nreject + unsafe", "FP\nreject + safe"],
              ["FN\ndeploy + unsafe", "TN\ndeploy + safe"]]
    colors_cm = [["#4caf50", "#ffb74d"], ["#e57373", "#90caf9"]]

    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(["actually unsafe", "actually safe"], fontsize=13)
    ax1.set_yticklabels(["verifier\nrejected", "verifier\naccepted"], fontsize=13)
    ax1.set_xlabel("Ground truth (open-loop outcome)", fontsize=14)
    ax1.set_ylabel("Verifier decision", fontsize=14)
    for i in range(2):
        for j in range(2):
            ax1.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, facecolor=colors_cm[i][j], alpha=0.5, edgecolor='black'))
            ax1.text(j, i-0.15, str(cm[i, j]), ha='center', va='center', fontsize=30, fontweight='bold')
            ax1.text(j, i+0.28, labels[i][j], ha='center', va='center', fontsize=12, color='#333')
    ax1.set_xlim(-0.5, 1.5)
    ax1.set_ylim(1.5, -0.5)
    ax1.set_aspect('equal')

    prec = tp/(tp+fp) if (tp+fp) else 0
    rec  = tp/(tp+fn) if (tp+fn) else 0
    ax1.set_title(f"Verifier confusion matrix (main study)\n"
                  f"precision={prec:.2f}  recall={rec:.2f}", fontsize=14)

    # RIGHT: Adversarial study
    adv_summary = adv.groupby("config").agg(
        regression=("introduced_regression", "mean"),
        escalated=("escalated_to_human", "mean"),
    ).reindex(["OpenLoop_NoVerify", "ClosedLoop_Full"])

    xs = np.arange(len(adv_summary))
    width = 0.35
    ax2.bar(xs - width/2, adv_summary["regression"], width,
            label="Regression deployed",
            color="#c62828", edgecolor='black')
    ax2.bar(xs + width/2, adv_summary["escalated"], width,
            label="Escalated to human",
            color="#388e3c", edgecolor='black')
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["Open-Loop\n(no verifier)", "Closed-Loop\n(full)"], fontsize=13)
    ax2.set_ylim(0, 1.1)
    ax2.set_ylabel("Fraction of adversarial incidents", fontsize=14)
    ax2.set_title("Adversarial study\n(diagnoser proposes a bad remediation)", fontsize=14)
    ax2.grid(axis='y', alpha=0.3)
    ax2.legend(loc="upper center", fontsize=12)
    for x, v in zip(xs - width/2, adv_summary["regression"]):
        ax2.text(x, v + 0.04, f"{v:.0%}", ha='center', fontsize=14, fontweight='bold')
    for x, v in zip(xs + width/2, adv_summary["escalated"]):
        ax2.text(x, v + 0.04, f"{v:.0%}", ha='center', fontsize=14, fontweight='bold')

    plt.suptitle("Fig. 6. Verification layer's safety value", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, facecolor='white', bbox_inches='tight')
    plt.close()
    print(f"  -> {out_path}")


def fig7_memory_study(df_mem: pd.DataFrame, out_path: str):
    """Memory hit rate and MTTR over rounds."""
    rounds = df_mem.groupby("round").agg(
        hit_rate=("memory_hit", "mean"),
        success_rate=("final_success", "mean"),
        mean_mttr_ms=("mttr_ms", "mean"),
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=200)

    ax1.plot(rounds.index, rounds["hit_rate"], marker='o', linewidth=2.5,
             markersize=8, label="Memory hit rate", color="#1565c0")
    ax1.plot(rounds.index, rounds["success_rate"], marker='s', linewidth=2.5,
             markersize=8, label="Final-success rate", color="#2e7d32")
    ax1.set_xlabel("Round (replays of same fault type)", fontsize=14)
    ax1.set_ylabel("Rate", fontsize=14)
    ax1.set_ylim(-0.05, 1.1)
    ax1.set_title("(a) Memory hit rate and success rate over rounds", fontsize=14)
    ax1.legend(fontsize=12)
    ax1.grid(alpha=0.3)

    ax2.plot(rounds.index, rounds["mean_mttr_ms"], marker='D', linewidth=2.5,
             markersize=8, color="#7b1fa2")
    ax2.set_xlabel("Round", fontsize=14)
    ax2.set_ylabel("Mean MTTR (ms)", fontsize=14)
    ax2.set_title("(b) MTTR over rounds (rule-based synthesis)", fontsize=14)
    ax2.grid(alpha=0.3)
    ax2.set_ylim(0, max(rounds["mean_mttr_ms"]) * 1.3)

    plt.suptitle("Fig. 7. Continual learning study: behavior of the Incident Memory layer\n"
                 "(rule-based synthesis is cheap, so memory does not reduce MTTR; "
                 "with LLM-based synthesis, memory hits would avoid LLM-call cost)",
                 fontsize=14, y=1.05)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, facecolor='white', bbox_inches='tight')
    plt.close()
    print(f"  -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="results")
    ap.add_argument("--out_dir", default="figures")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(os.path.join(args.in_dir, "incidents.csv"))
    df_mem = pd.read_csv(os.path.join(args.in_dir, "memory_study.csv"))
    df_adv = pd.read_csv(os.path.join(args.in_dir, "adversarial.csv"))

    print("[figures] generating Fig 4-7 from results CSVs...")
    fig4_auto_resolution_per_config(df, os.path.join(args.out_dir, "fig4_auto_resolution.png"))
    fig5_heatmap_per_class(df, os.path.join(args.out_dir, "fig5_heatmap_class.png"))
    fig6_verifier_decisions(df, df_adv, os.path.join(args.out_dir, "fig6_verifier.png"))
    fig7_memory_study(df_mem, os.path.join(args.out_dir, "fig7_memory.png"))


if __name__ == "__main__":
    main()

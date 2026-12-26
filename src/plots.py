import matplotlib.pyplot as plt


def plot_time_steps(steps_agg, signal, shutdown_step=43, out_path=None):
    steps = steps_agg.index.to_numpy()

    def values(column, statistic):
        if column not in steps_agg.columns.get_level_values(0):
            return None
        return steps_agg[(column, statistic)].to_numpy()

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    axes[0].plot(steps, values("recall_no_gate", "mean"), label="Model recall")
    defer = values(f"deferral_{signal}", "mean")
    miss = values(f"silent_miss_{signal}", "mean")
    if defer is not None:
        axes[0].plot(steps, defer, label="Deferral rate")
    if miss is not None:
        axes[0].plot(steps, miss, label="Silent miss rate")
    axes[0].axvline(shutdown_step, color="black", linestyle="--", label="Shutdown")
    axes[0].set_ylabel("Rate")
    axes[0].legend()

    illicit = values("n_illicit", "mean")
    axes[1].bar(steps, illicit, color="gray")
    axes[1].set_ylabel("Illicit transactions")
    axes[1].set_xlabel("Time step")
    axes[1].axvline(shutdown_step, color="black", linestyle="--")
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig


def plot_risk_coverage(sweep, out_path=None):
    fig, ax = plt.subplots(figsize=(8, 5))
    for (window, signal), group in sweep.groupby(["window", "signal"]):
        ax.plot(group["deferral_rate"], group["silent_miss_rate"], marker="o",
                label=f"{window}: {signal}")
    ax.set_xlabel("Deferral rate")
    ax.set_ylabel("Silent miss rate")
    ax.legend()
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig

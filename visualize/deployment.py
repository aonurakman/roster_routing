import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter


def add_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--labels', nargs='+', default=None)
    return parser


def load_deployment(run_dir):
    run_dir = Path(run_dir)
    with (run_dir / "exp_config.json").open() as file:
        config = json.load(file)
    warmup = config["human_learning_episodes"]
    episodes = sorted((run_dir / "episodes").glob("ep*.csv"), key=lambda file: int(file.stem[2:]))
    warmup_files = [file for file in episodes if int(file.stem[2:]) <= warmup]
    baseline = pd.concat([
        pd.read_csv(file, usecols=["id", "travel_time"])
        for file in warmup_files[-5:]
    ]).groupby("id")["travel_time"].mean()

    rows = list()
    for file in episodes:
        episode = int(file.stem[2:])
        if episode <= warmup:
            continue
        data = pd.read_csv(file, usecols=["id", "kind", "travel_time", "action"])
        data["relative_change"] = data["travel_time"] / data["id"].map(baseline) - 1
        av = data[data["kind"] == "AV"]
        human = data[data["kind"] == "Human"]
        row = {
            "episode": episode, "day": episode - warmup,
            "n_agents": len(data), "n_av": len(av), "n_human": len(human),
            "av_share": len(av) / len(data),
        }
        for name, group in [("system", data), ("av", av), ("human", human)]:
            row[f"{name}_tt"] = group["travel_time"].mean()
            row[f"{name}_relative_change"] = group["relative_change"].mean()
        for action in range(config["number_of_paths"]):
            row[f"action_{action}"] = (av["action"] == action).mean()
        rows.append(row)

    opinions = list()
    initial = pd.read_csv(run_dir / "mode_choice" / "mode_initial.csv", nrows=0)
    if "experience" in initial.columns:
        for file in (run_dir / "mode_choice").glob("mode_*.csv"):
            if file.name == "mode_initial.csv":
                continue
            data = pd.read_csv(file)
            number = int(file.stem[5:])
            # Older snapshots use zero-based deployment days and a list-valued cost.
            episode = number if "cost_h" in data.columns else warmup + number + 1
            opinions.append({
                "episode": episode, "day": episode - warmup,
                "experience": data["experience"].mean(),
                "wom_signal": data["wom_signal"].mean(),
                # Include the rounding interval of the three-decimal snapshots.
                "experience_upper": data["experience"].ge(0.9895).mean(),
                "experience_lower": data["experience"].le(0.0105).mean(),
            })

    summary = pd.DataFrame(rows).sort_values("day")
    beliefs = pd.DataFrame(opinions)
    if not beliefs.empty:
        beliefs = beliefs.sort_values("day")
    return summary, beliefs


def plot_series(tables, columns, labels, output_file, title, ylabel,
                percent=False, limits=None, note=""):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    styles = ["-", "--", ":", "-."]
    for run_idx, table in enumerate(tables):
        for column_idx, (column, name) in enumerate(columns):
            if column not in table.columns:
                continue
            label = name if len(tables) == 1 else f"{labels[run_idx]}: {name}"
            ax.plot(table["day"], table[column], label=label,
                    color=colors[run_idx % len(colors)], linestyle=styles[column_idx % len(styles)], linewidth=1.6)
    ax.set(title=title, xlabel="Deployment day", ylabel=ylabel)
    ax.set_xlim(0, max(table["day"].max() for table in tables))
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    if limits is not None:
        ax.set_ylim(*limits)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=9, frameon=False)
    fig.suptitle(" | ".join(labels), fontsize=9)
    fig.text(0.08, 0.02, "Saved observations; no smoothing or confidence intervals. " + note, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(output_file, dpi=170)
    plt.close(fig)


def plot_deployment(run_dirs, output_folder=None, labels=None):
    run_dirs = [Path(run_dir).resolve() for run_dir in run_dirs]
    if output_folder is None:
        output_folder = run_dirs[0] / "plots"
        if len(run_dirs) > 1:
            output_folder = output_folder / "comparison"
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    if labels is None:
        labels = [run_dir.name for run_dir in run_dirs]

    summaries, beliefs = zip(*(load_deployment(run_dir) for run_dir in run_dirs))
    pd.concat([
        table.assign(run=run_dir.name) for run_dir, table in zip(run_dirs, summaries)
    ], ignore_index=True).to_csv(output_folder / "deployment_summary.csv", index=False)

    plot_series(summaries, [("av_share", "AV share")], labels, output_folder / "av_penetration.png",
                "AV penetration", "Travelers using AV routing", percent=True, limits=(0, 1))
    plot_series(summaries, [("system_tt", "System"), ("av_tt", "AV"), ("human_tt", "Human")],
                labels, output_folder / "travel_times.png", "Mean travel times", "Travel time (minutes)")
    plot_series(summaries, [("system_relative_change", "System"), ("av_relative_change", "AV"),
                            ("human_relative_change", "Human")], labels, output_folder / "relative_travel_times.png",
                "Mean change from each traveler's human warmup", "Travel-time change", percent=True,
                note="Negative values mean shorter trips; this is not a causal adoption effect.")
    actions = sorted({column for table in summaries for column in table.columns if column.startswith("action_")},
                     key=lambda column: int(column[7:]))
    plot_series(summaries, [(column, f"Slot {column[7:]}") for column in actions], labels,
                output_folder / "av_action_shares.png", "AV action shares", "Share of AV decisions",
                percent=True, limits=(0, 1),
                note="Slots identify alternatives within each OD, not shared physical routes.")

    momas = [idx for idx, table in enumerate(beliefs) if not table.empty]
    if momas:
        tables = [beliefs[idx] for idx in momas]
        names = [labels[idx] for idx in momas]
        pd.concat([
            beliefs[idx].assign(run=run_dirs[idx].name) for idx in momas
        ], ignore_index=True).to_csv(output_folder / "mode_choice_summary.csv", index=False)
        plot_series(tables, [("experience", "Experience"), ("wom_signal", "WOM")], names,
                    output_folder / "opinions.png", "Mean MoMaS opinions", "Opinion", limits=(0, 1))
        plot_series(tables, [("experience_upper", "Near upper bound"), ("experience_lower", "Near lower bound")],
                    names, output_folder / "experience_saturation.png", "Experience opinions near their bounds",
                    "Share of travelers", percent=True, limits=(0, 1),
                    note="Upper: >=0.9895; lower: <=0.0105, allowing for CSV rounding.")
    print(f"Deployment plots saved to {output_folder}")


if __name__ == "__main__":
    args = add_arguments().parse_args()
    plot_deployment(args.runs, args.output, args.labels)

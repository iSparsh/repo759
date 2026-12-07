"""Plot the two HW06 scaling sweeps from their Euler CSV files."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_task(task, csv_path, output_dir, run_label=None):
    first_exp, last_exp = (5, 14) if task == 1 else (10, 29)
    sizes = [2**e for e in range(first_exp, last_exp + 1)]
    measurements = {}
    with csv_path.open(newline="") as source:
        for row in csv.DictReader(source):
            threads = int(row["threads_per_block"])
            n = int(row["n"])
            time_ms = float(row["time_ms"])
            if not math.isfinite(time_ms) or time_ms <= 0:
                raise ValueError(f"Invalid time for n={n}, threads={threads}: {time_ms}")
            if task == 2 and int(row["radius"]) != 128:
                raise ValueError("Task 2 measurements must use R=128")
            key = (threads, n)
            if key in measurements:
                raise ValueError(f"Duplicate measurement for n={n}, threads={threads}")
            measurements[key] = time_ms

    expected = {(threads, n) for threads in (1024, 512) for n in sizes}
    missing = expected - measurements.keys()
    if missing:
        raise ValueError(f"Incomplete Task {task} data; missing {sorted(missing)}")

    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    for threads, color, marker in ((1024, "#2563a6", "o"), (512, "#d97706", "s")):
        times = [measurements[(threads, n)] for n in sizes]
        ax.plot(sizes, times, label=f"{threads} threads per block", color=color,
                marker=marker, markersize=4, linewidth=1.8)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sizes, labels=[rf"$2^{{{e}}}$" for e in range(first_exp, last_exp + 1)])
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel("Matrix width, n" if task == 1 else "Image length, n")
    ax.set_ylabel("Kernel execution time (ms)")
    title = "Task 1: Matrix multiplication" if task == 1 else "Task 2: 1D stencil (R = 128)"
    if run_label:
        title += f" — {run_label}"
    ax.set_title(title)
    ax.grid(True, which="major", color="#d7dde5", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    output = output_dir / f"task{task}.pdf"
    fig.savefig(output)
    plt.close(fig)
    print(f"Wrote {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task1_csv", type=Path)
    parser.add_argument("task2_csv", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("Artifacts/hw06"))
    parser.add_argument("--run-label", help="Optional label to add to plot titles")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_task(1, args.task1_csv, args.output_dir, args.run_label)
    plot_task(2, args.task2_csv, args.output_dir, args.run_label)


if __name__ == "__main__":
    main()

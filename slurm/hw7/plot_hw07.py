"""Plot the HW07 Task 1 sweeps from their Euler CSV files."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (data type in the CSV, function name used in the legend, color)
TYPES = (
    ("int", "matmul_1", "#2563a6"),
    ("float", "matmul_2", "#d97706"),
    ("double", "matmul_3", "#15803d"),
)


def read_times(csv_path):
    times = {}
    with csv_path.open(newline="") as source:
        for row in csv.DictReader(source):
            key = (int(row["block_dim"]), int(row["n"]), row["type"])
            time_ms = float(row["time_ms"])
            if not math.isfinite(time_ms) or time_ms <= 0:
                raise ValueError(f"Invalid time for {key}: {time_ms}")
            if key in times:
                raise ValueError(f"Duplicate measurement for {key}")
            times[key] = time_ms
    return times


def plot_n_sweep(csv_path, output_dir):
    times = read_times(csv_path)
    exponents = range(5, 15)
    sizes = [2**e for e in exponents]
    block_dims = sorted({key[0] for key in times}, reverse=True)

    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    for block_dim, style in zip(block_dims, ("-", "--", ":")):
        for dtype, name, color in TYPES:
            missing = [n for n in sizes if (block_dim, n, dtype) not in times]
            if missing:
                raise ValueError(f"Missing {dtype}, block_dim={block_dim}: n={missing}")
            ax.plot(sizes, [times[(block_dim, n, dtype)] for n in sizes],
                    label=f"{name}, block_dim = {block_dim}", color=color,
                    linestyle=style, marker="o", markersize=4, linewidth=1.8)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sizes, labels=[rf"$2^{{{e}}}$" for e in exponents])
    ax.set_xlabel("Matrix width, n")
    ax.set_ylabel("Kernel execution time (ms)")
    ax.set_title("Task 1: Tiled matrix multiplication")
    ax.grid(True, which="major", color="#d7dde5", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    output = output_dir / "task1.pdf"
    fig.savefig(output)
    plt.close(fig)
    print(f"Wrote {output}")


def plot_block_dim_sweep(csv_path, output_dir):
    times = read_times(csv_path)
    block_dims = sorted({key[0] for key in times})
    n = 2**14

    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    for dtype, name, color in TYPES:
        ax.plot(block_dims, [times[(b, n, dtype)] for b in block_dims],
                label=name, color=color, marker="o", markersize=4, linewidth=1.8)
        best = min(block_dims, key=lambda b: times[(b, n, dtype)])
        print(f"{name}: best block_dim = {best} ({times[(best, n, dtype)]:.1f} ms)")

    ax.set_yscale("log")
    ax.set_xticks(block_dims)
    ax.set_xlabel("block_dim")
    ax.set_ylabel("Kernel execution time (ms)")
    ax.set_title(r"Task 1: block_dim sweep at $n = 2^{14}$")
    ax.grid(True, which="major", color="#d7dde5", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    output = output_dir / "task1_blockdim.pdf"
    fig.savefig(output)
    plt.close(fig)
    print(f"Wrote {output}")


def plot_task2(csv_paths, output_dir):
    exponents = range(10, 31)
    sizes = [2**e for e in exponents]
    # each CSV is one run of hw07_task2.sh; the plot shows the mean of the runs
    runs = defaultdict(list)
    for csv_path in csv_paths:
        seen = set()
        with csv_path.open(newline="") as source:
            for row in csv.DictReader(source):
                key = (int(row["threads_per_block"]), int(row["N"]))
                time_ms = float(row["time_ms"])
                if not math.isfinite(time_ms) or time_ms <= 0:
                    raise ValueError(f"Invalid time for {key}: {time_ms}")
                if key in seen:
                    raise ValueError(f"Duplicate measurement for {key} in {csv_path}")
                seen.add(key)
                runs[key].append(time_ms)
    times = {key: sum(values) / len(values) for key, values in runs.items()}
    thread_counts = sorted({key[0] for key in times}, reverse=True)

    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    for threads, color, marker in zip(thread_counts, ("#2563a6", "#d97706"), ("o", "s")):
        missing = [n for n in sizes if (threads, n) not in times]
        if missing:
            raise ValueError(f"Missing threads={threads}: N={missing}")
        ax.plot(sizes, [times[(threads, n)] for n in sizes],
                label=f"{threads} threads per block", color=color,
                marker=marker, markersize=4, linewidth=1.8)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sizes, labels=[rf"$2^{{{e}}}$" for e in exponents])
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel("Array length, N")
    ax.set_ylabel(f"Reduction time (ms), mean of {len(csv_paths)} runs"
                  if len(csv_paths) > 1 else "Reduction time (ms)")
    ax.set_title("Task 2: Parallel reduction (first add during load)")
    ax.grid(True, which="major", color="#d7dde5", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    output = output_dir / "task2.pdf"
    fig.savefig(output)
    plt.close(fig)
    print(f"Wrote {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task1", type=Path, help="CSV from hw07_task1.sh")
    parser.add_argument("--blockdim", type=Path, help="CSV from hw07_task1_blockdim.sh")
    parser.add_argument("--task2", type=Path, nargs="+",
                        help="CSV(s) from hw07_task2.sh; several runs are averaged")
    parser.add_argument("--output-dir", type=Path, default=Path("Artifacts/hw07"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.task1:
        plot_n_sweep(args.task1, args.output_dir)
    if args.blockdim:
        plot_block_dim_sweep(args.blockdim, args.output_dir)
    if args.task2:
        plot_task2(args.task2, args.output_dir)


if __name__ == "__main__":
    main()

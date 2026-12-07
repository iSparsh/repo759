"""Plot the HW07 Task 1 sweeps from their Euler CSV files."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TYPES = (("int", "#2563a6"), ("float", "#d97706"), ("double", "#15803d"))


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
        for dtype, color in TYPES:
            missing = [n for n in sizes if (block_dim, n, dtype) not in times]
            if missing:
                raise ValueError(f"Missing {dtype}, block_dim={block_dim}: n={missing}")
            ax.plot(sizes, [times[(block_dim, n, dtype)] for n in sizes],
                    label=f"{dtype}, block_dim = {block_dim}", color=color,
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
    for dtype, color in TYPES:
        ax.plot(block_dims, [times[(b, n, dtype)] for b in block_dims],
                label=dtype, color=color, marker="o", markersize=4, linewidth=1.8)
        best = min(block_dims, key=lambda b: times[(b, n, dtype)])
        print(f"{dtype}: best block_dim = {best} ({times[(best, n, dtype)]:.1f} ms)")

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task1_csv", type=Path)
    parser.add_argument("blockdim_csv", type=Path, nargs="?")
    parser.add_argument("--output-dir", type=Path, default=Path("Artifacts/hw07"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_n_sweep(args.task1_csv, args.output_dir)
    if args.blockdim_csv:
        plot_block_dim_sweep(args.blockdim_csv, args.output_dir)


if __name__ == "__main__":
    main()

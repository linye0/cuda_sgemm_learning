#!/usr/bin/env python3
"""Plot GFLOP/s from matmul_bench CSV output."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def parse_args():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", default="result/benchmark_data.csv")
    parser.add_argument("output", nargs="?", default="result/performance_comparison.png")
    parser.add_argument(
        "--kernel",
        action="append",
        default=[],
        help="case-insensitive kernel-name substring; repeat to select several",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    frame = pd.read_csv(args.input, skipinitialspace=True)
    frame.columns = frame.columns.str.strip()
    frame["KernelName"] = frame["KernelName"].str.strip()

    if args.kernel:
        pattern = "|".join(args.kernel)
        frame = frame[frame["KernelName"].str.contains(pattern, case=False, na=False)]
    if frame.empty:
        raise SystemExit("No benchmark rows matched the requested kernels")

    x_column = "MatrixSize" if "MatrixSize" in frame.columns else "M"
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")
    figure, axis = plt.subplots(figsize=(12, 7))
    sns.lineplot(
        data=frame,
        x=x_column,
        y="GFLOPS",
        hue="KernelName",
        style="KernelName",
        markers=True,
        dashes=False,
        linewidth=2.2,
        ax=axis,
    )
    axis.set_title("CUDA SGEMM Performance")
    axis.set_xlabel("M dimension")
    axis.set_ylabel("Performance (GFLOP/s)")
    axis.legend(title="Implementation", bbox_to_anchor=(1.02, 1), loc="upper left")
    figure.tight_layout()
    figure.savefig(output, dpi=200)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()

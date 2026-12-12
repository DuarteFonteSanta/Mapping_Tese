import sys
from pathlib import Path
import numpy as np
import pandas as pd

from mapping_tese.modules import constants as C
from mapping_tese.modules.visualization import (
    plot_dual_confusion_matrix,
    plot_fold_performance,
    plot_group_balanced_accuracy,
)


def plot_subject_results(subject, results_dir, method):
    subject_results_dir = Path(results_dir) / method / subject
    figures_dir = subject_results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    fold_df = pd.read_csv(subject_results_dir / "fold_balanced_accuracy.csv")
    cm = np.load(subject_results_dir / "confusion_matrix.npy")
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, np.where(row_sum == 0, 1, row_sum))
    class_labels = [C.LABEL_TO_REGION[i] for i in range(cm.shape[0])]

    plot_fold_performance(
        fold_df["accuracy"].to_numpy(), fold_df["balanced_accuracy"].to_numpy(),
        1.0 / len(class_labels), float(fold_df["balanced_accuracy"].mean()),
        f"4-Way Region Classification ANN ({subject}, {method})",
        figures_dir / "4way_performance.png",
    )
    plot_dual_confusion_matrix(cm, cm_norm, class_labels, figures_dir / "4way_confusion_matrix.png")


def plot_group_summary(results_dir, method):
    results_dir = Path(results_dir)
    summary_csv = results_dir / "ann_multi_subject_summary.csv"
    if not summary_csv.exists():
        print(f"No summary CSV found at {summary_csv}")
        return
    summary_df = pd.read_csv(summary_csv)
    summary_df = summary_df[summary_df["feature_method"] == method]
    if summary_df.empty:
        print(f"No summary rows for feature_method={method}")
        return
    out_dir = results_dir / method
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_group_balanced_accuracy(
        summary_df, f"Per-Subject ANN Performance (LORO, {method})",
        out_dir / "multi_subject_balanced_accuracy.png",
        chance_level=float(summary_df["chance_level"].iloc[0]) * 100,
    )


if __name__ == "__main__":
    results_dir = Path(__file__).parent.parent / "notebooks" / "ANN" / "results"
    subject_arg, method_arg = sys.argv[1], sys.argv[2]
    plot_subject_results(subject_arg, results_dir, method_arg)
    plot_group_summary(results_dir, method_arg)
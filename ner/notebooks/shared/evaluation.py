import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter, defaultdict
from typing import List, Dict
from sklearn.metrics import classification_report


def analyze_entity_distribution_per_fold(
    examples: List[Dict], fold_name: str = "Fold"
) -> Dict[str, int]:
    entity_counts = Counter()

    for example in examples:
        labels = example.get("labels", [])
        for label in labels:
            if label != "O":
                if "-" in label:
                    entity_type = label.split("-", 1)[1]
                    entity_counts[entity_type] += 1

    print(f"\n📊 Entity Distribution - {fold_name}")
    print("=" * 60)
    print(f"{'Entity Type':<30} {'Count':>10} {'Percentage':>15}")
    print("-" * 60)

    total = sum(entity_counts.values())
    for entity, count in sorted(
        entity_counts.items(), key=lambda x: x[1], reverse=True
    ):
        percentage = (count / total * 100) if total > 0 else 0
        print(f"{entity:<30} {count:>10} {percentage:>14.2f}%")

    print("-" * 60)
    print(f"{'TOTAL':<30} {total:>10} {100.0:>14.2f}%")

    return dict(entity_counts)


def generate_detailed_classification_report(
    true_labels: List[List[str]],
    predictions: List[List[str]],
    output_dir: str,
    fold_num: int = None,
    dataset_name: str = "Validation",
):
    # Flatten labels
    flat_true = [label for seq in true_labels for label in seq]
    flat_pred = [label for seq in predictions for label in seq]

    # Generate classification report
    report_text = classification_report(flat_true, flat_pred, digits=4, zero_division=0)

    # Print report
    fold_suffix = f" - Fold {fold_num}" if fold_num is not None else ""
    print(f"\n{'='*80}")
    print(f"{dataset_name}{fold_suffix} Set - Detailed Classification Report:")
    print(f"{'='*80}")
    print(report_text)

    # Save to file
    fold_suffix_file = f"_fold{fold_num}" if fold_num is not None else ""
    filename = f"{output_dir}/classification_report{fold_suffix_file}.txt"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"{dataset_name}{fold_suffix} Set - Detailed Classification Report:\n")
        f.write("=" * 80 + "\n")
        f.write(report_text)

    print(f"✅ Classification report saved to: {filename}")

    # Parse report into dictionary
    from sklearn.metrics import precision_recall_fscore_support

    precision, recall, f1, support = precision_recall_fscore_support(
        flat_true,
        flat_pred,
        average=None,
        zero_division=0,
        labels=sorted(list(set(flat_true))),
    )

    labels = sorted(list(set(flat_true)))
    per_class_metrics = {}
    for i, label in enumerate(labels):
        per_class_metrics[label] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

    return per_class_metrics


def aggregate_training_metrics_across_folds(
    fold_results: List[Dict], model_name: str = "Model", display: bool = True
):
    print(f"\n{'='*80}")
    print(f"AGGREGATING TRAINING METRICS ACROSS {len(fold_results)} FOLDS")
    print(f"{'='*80}")

    # Collect all training histories
    all_histories = [
        fold["training_history"]
        for fold in fold_results
        if "training_history" in fold and fold["training_history"] is not None
    ]

    if not all_histories:
        print("⚠️  No training histories found in fold results")
        return

    # Extract evaluation metrics from each fold (align by evaluation index, not step number)
    eval_metrics_per_fold = []
    for history in all_histories:
        eval_entries = [entry for entry in history if "eval_loss" in entry]
        if eval_entries:
            eval_metrics_per_fold.append(eval_entries)

    if not eval_metrics_per_fold:
        print("⚠️  No evaluation metrics found in training histories")
        return

    # Find the minimum number of evaluations across all folds
    min_evals = min(len(evals) for evals in eval_metrics_per_fold)

    if min_evals == 0:
        print("⚠️  No evaluation steps found")
        return

    print(
        f"📊 Aligning {min_evals} evaluation points across {len(eval_metrics_per_fold)} folds"
    )

    # Aggregate metrics by evaluation index (not by step number)
    metrics_by_eval_idx = defaultdict(lambda: defaultdict(list))

    for fold_evals in eval_metrics_per_fold:
        for eval_idx in range(min_evals):
            entry = fold_evals[eval_idx]
            metrics_by_eval_idx[eval_idx]["step"].append(entry.get("step", 0))
            metrics_by_eval_idx[eval_idx]["loss"].append(entry.get("eval_loss", 0))
            metrics_by_eval_idx[eval_idx]["accuracy"].append(
                entry.get("eval_accuracy", 0)
            )
            metrics_by_eval_idx[eval_idx]["precision"].append(
                entry.get("eval_precision", 0)
            )
            metrics_by_eval_idx[eval_idx]["recall"].append(entry.get("eval_recall", 0))
            metrics_by_eval_idx[eval_idx]["f1"].append(entry.get("eval_f1", 0))

    # Calculate mean step numbers and metrics
    eval_indices = sorted(metrics_by_eval_idx.keys())
    steps = [np.mean(metrics_by_eval_idx[idx]["step"]) for idx in eval_indices]

    loss_mean = [np.mean(metrics_by_eval_idx[idx]["loss"]) for idx in eval_indices]
    loss_std = [np.std(metrics_by_eval_idx[idx]["loss"]) for idx in eval_indices]

    acc_mean = [np.mean(metrics_by_eval_idx[idx]["accuracy"]) for idx in eval_indices]
    acc_std = [np.std(metrics_by_eval_idx[idx]["accuracy"]) for idx in eval_indices]

    prec_mean = [np.mean(metrics_by_eval_idx[idx]["precision"]) for idx in eval_indices]
    prec_std = [np.std(metrics_by_eval_idx[idx]["precision"]) for idx in eval_indices]

    rec_mean = [np.mean(metrics_by_eval_idx[idx]["recall"]) for idx in eval_indices]
    rec_std = [np.std(metrics_by_eval_idx[idx]["recall"]) for idx in eval_indices]

    f1_mean = [np.mean(metrics_by_eval_idx[idx]["f1"]) for idx in eval_indices]
    f1_std = [np.std(metrics_by_eval_idx[idx]["f1"]) for idx in eval_indices]

    # Create comprehensive plot
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        f"{model_name} - Training Metrics Across {len(fold_results)} Folds (Mean ± Std)",
        fontsize=16,
        fontweight="bold",
    )

    # Plot 1: Validation Loss
    ax1.plot(steps, loss_mean, "r-", linewidth=2, label="Mean Loss")
    ax1.fill_between(
        steps,
        np.array(loss_mean) - np.array(loss_std),
        np.array(loss_mean) + np.array(loss_std),
        alpha=0.3,
        color="red",
    )
    ax1.set_xlabel("Training Steps", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Loss", fontsize=12, fontweight="bold")
    ax1.set_title("Model Optimization Loss", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Mean Accuracy
    ax2.plot(
        steps,
        acc_mean,
        "g-",
        linewidth=2,
        marker="o",
        markersize=4,
        label="Mean Accuracy",
    )
    ax2.fill_between(
        steps,
        np.array(acc_mean) - np.array(acc_std),
        np.array(acc_mean) + np.array(acc_std),
        alpha=0.3,
        color="green",
    )
    ax2.set_xlabel("Training Steps", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Accuracy", fontsize=12, fontweight="bold")
    ax2.set_title(
        "Mean Accuracy Over Training Iterations", fontsize=14, fontweight="bold"
    )
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1.05])

    # Plot 3: Precision and Recall
    ax3.plot(
        steps, prec_mean, "b-", linewidth=2, marker="s", markersize=4, label="Precision"
    )
    ax3.fill_between(
        steps,
        np.array(prec_mean) - np.array(prec_std),
        np.array(prec_mean) + np.array(prec_std),
        alpha=0.3,
        color="blue",
    )
    ax3.plot(
        steps, rec_mean, "r-", linewidth=2, marker="^", markersize=4, label="Recall"
    )
    ax3.fill_between(
        steps,
        np.array(rec_mean) - np.array(rec_std),
        np.array(rec_mean) + np.array(rec_std),
        alpha=0.3,
        color="red",
    )
    ax3.set_xlabel("Training Steps", fontsize=12, fontweight="bold")
    ax3.set_ylabel("Score", fontsize=12, fontweight="bold")
    ax3.set_title("Precision and Recall Curves", fontsize=14, fontweight="bold")
    ax3.legend(fontsize=11)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim([0, 1.05])

    # Plot 4: F1 Score
    ax4.plot(
        steps,
        f1_mean,
        "purple",
        linewidth=2,
        marker="D",
        markersize=4,
        label="F1-Score",
    )
    ax4.fill_between(
        steps,
        np.array(f1_mean) - np.array(f1_std),
        np.array(f1_mean) + np.array(f1_std),
        alpha=0.3,
        color="purple",
    )
    ax4.set_xlabel("Training Steps", fontsize=12, fontweight="bold")
    ax4.set_ylabel("F1-Score", fontsize=12, fontweight="bold")
    ax4.set_title("F1-Score Over Training Iterations", fontsize=14, fontweight="bold")
    ax4.legend(fontsize=11)
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim([0, 1.05])

    plt.tight_layout()

    if display:
        plt.show()
    else:
        plt.close()

    print(f"✅ Aggregate training metrics visualization displayed")

    return {
        "steps": steps,
        "loss": {"mean": loss_mean, "std": loss_std},
        "accuracy": {"mean": acc_mean, "std": acc_std},
        "precision": {"mean": prec_mean, "std": prec_std},
        "recall": {"mean": rec_mean, "std": rec_std},
        "f1": {"mean": f1_mean, "std": f1_std},
        "figure": fig if not display else None,
    }


def aggregate_per_class_metrics_across_folds(
    fold_results: List[Dict], model_name: str = "Model", display: bool = True
):
    print(f"\n{'='*80}")
    print(f"AGGREGATING PER-CLASS METRICS ACROSS {len(fold_results)} FOLDS")
    print(f"{'='*80}")

    # Collect per-class metrics from all folds
    all_per_class = [
        fold["per_class_metrics"]
        for fold in fold_results
        if "per_class_metrics" in fold and fold["per_class_metrics"] is not None
    ]

    if not all_per_class:
        print("⚠️  No per-class metrics found in fold results")
        return

    # Get all unique labels
    all_labels = set()
    for metrics in all_per_class:
        all_labels.update(metrics.keys())
    all_labels = sorted(list(all_labels))

    # Aggregate metrics for each label
    aggregated_metrics = {}
    for label in all_labels:
        precisions = []
        recalls = []
        f1s = []
        supports = []

        for metrics in all_per_class:
            if label in metrics:
                precisions.append(metrics[label]["precision"])
                recalls.append(metrics[label]["recall"])
                f1s.append(metrics[label]["f1"])
                supports.append(metrics[label]["support"])

        aggregated_metrics[label] = {
            "precision_mean": np.mean(precisions),
            "precision_std": np.std(precisions),
            "recall_mean": np.mean(recalls),
            "recall_std": np.std(recalls),
            "f1_mean": np.mean(f1s),
            "f1_std": np.std(f1s),
            "support_mean": np.mean(supports),
            "support_std": np.std(supports),
        }

    # Generate detailed classification report
    print(f"\n{'='*80}")
    print(f"{model_name} - Aggregated Classification Report (Mean ± Std)")
    print(f"{'='*80}")
    print(
        f"\n{'Label':<25} {'Precision':>15} {'Recall':>15} {'F1-Score':>15} {'Support':>12}"
    )
    print("-" * 85)

    # Sort labels: B- tags first, then I- tags, then O
    b_labels = [l for l in all_labels if l.startswith("B-")]
    i_labels = [l for l in all_labels if l.startswith("I-")]
    o_labels = [l for l in all_labels if l == "O"]
    sorted_labels = sorted(b_labels) + sorted(i_labels) + o_labels

    total_support = 0
    weighted_precision = 0
    weighted_recall = 0
    weighted_f1 = 0

    for label in sorted_labels:
        metrics = aggregated_metrics[label]
        prec_str = f"{metrics['precision_mean']:.4f}±{metrics['precision_std']:.4f}"
        rec_str = f"{metrics['recall_mean']:.4f}±{metrics['recall_std']:.4f}"
        f1_str = f"{metrics['f1_mean']:.4f}±{metrics['f1_std']:.4f}"
        supp_str = f"{metrics['support_mean']:.0f}±{metrics['support_std']:.0f}"

        print(f"{label:<25} {prec_str:>15} {rec_str:>15} {f1_str:>15} {supp_str:>12}")

        # Calculate weighted averages
        total_support += metrics["support_mean"]
        weighted_precision += metrics["precision_mean"] * metrics["support_mean"]
        weighted_recall += metrics["recall_mean"] * metrics["support_mean"]
        weighted_f1 += metrics["f1_mean"] * metrics["support_mean"]

    # Print averages
    print("-" * 85)

    # Macro average
    macro_prec = np.mean([m["precision_mean"] for m in aggregated_metrics.values()])
    macro_rec = np.mean([m["recall_mean"] for m in aggregated_metrics.values()])
    macro_f1 = np.mean([m["f1_mean"] for m in aggregated_metrics.values()])

    print(
        f"{'macro avg':<25} {macro_prec:>15.4f} {macro_rec:>15.4f} {macro_f1:>15.4f} {total_support:>12.0f}"
    )

    # Weighted average
    if total_support > 0:
        weighted_precision /= total_support
        weighted_recall /= total_support
        weighted_f1 /= total_support

    print(
        f"{'weighted avg':<25} {weighted_precision:>15.4f} {weighted_recall:>15.4f} {weighted_f1:>15.4f} {total_support:>12.0f}"
    )

    print(f"\n✅ Aggregate classification report displayed")

    return aggregated_metrics


def aggregate_confusion_matrix_across_folds(
    fold_results: List[Dict], model_name: str = "Model", display: bool = True
):
    print(f"\n{'='*80}")
    print(f"AGGREGATING CONFUSION MATRICES ACROSS {len(fold_results)} FOLDS")
    print(f"{'='*80}")

    # Collect all confusion matrices and labels from each fold
    fold_cms = []
    fold_labels = []

    for fold in fold_results:
        if "confusion_matrix" in fold and "labels" in fold:
            fold_cms.append(fold["confusion_matrix"])
            fold_labels.append(fold["labels"])

    if not fold_cms:
        print("⚠️  No confusion matrices found in fold results")
        return

    # Get all unique labels across all folds
    all_labels_set = set()
    for labels in fold_labels:
        all_labels_set.update(labels)
    all_labels = sorted(list(all_labels_set))

    # Create a unified confusion matrix with all labels
    n_labels = len(all_labels)
    aggregate_cm = np.zeros((n_labels, n_labels), dtype=int)

    # Map each fold's confusion matrix to the unified label space
    for cm, labels in zip(fold_cms, fold_labels):
        # Create mapping from fold labels to unified labels
        label_to_idx = {label: idx for idx, label in enumerate(all_labels)}
        fold_label_to_idx = {label: idx for idx, label in enumerate(labels)}

        # Add this fold's confusion matrix to the aggregate
        for i, true_label in enumerate(labels):
            for j, pred_label in enumerate(labels):
                unified_i = label_to_idx[true_label]
                unified_j = label_to_idx[pred_label]
                aggregate_cm[unified_i, unified_j] += cm[i, j]

    # Create visualization
    fig, ax = plt.subplots(figsize=(16, 14))

    sns.heatmap(
        aggregate_cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=all_labels,
        yticklabels=all_labels,
        cbar_kws={"label": "Count"},
        ax=ax,
    )

    ax.set_title(
        f"Aggregate Confusion Matrix - {model_name} ({len(fold_results)} Folds)",
        fontsize=16,
        fontweight="bold",
        pad=20,
    )
    ax.set_xlabel("Predicted Label", fontsize=13, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=13, fontweight="bold")

    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()

    if display:
        plt.show()
    else:
        plt.close()

    print(f"✅ Aggregate confusion matrix visualization displayed")

    return aggregate_cm, all_labels, fig if not display else None


def aggregate_f1_per_class_over_iterations(
    fold_results: List[Dict], model_name: str = "Model", display: bool = True
):
    print(f"\n{'='*80}")
    print(f"AGGREGATING F1 PER CLASS OVER ITERATIONS")
    print(f"{'='*80}")

    # Collect all training histories
    all_histories = [
        fold["training_history"]
        for fold in fold_results
        if "training_history" in fold and fold["training_history"] is not None
    ]

    if not all_histories:
        print("⚠️  No training histories found")
        print("ℹ️  Skipping F1 per class over iterations plot")
        return

    # Extract per-class metrics from each fold (align by evaluation index)
    per_class_metrics_per_fold = []
    for history in all_histories:
        eval_entries = [
            entry
            for entry in history
            if "per_class_metrics" in entry and entry["per_class_metrics"]
        ]
        if eval_entries:
            per_class_metrics_per_fold.append(eval_entries)

    if not per_class_metrics_per_fold:
        print("⚠️  No per-class metrics found in training histories")
        print(
            "ℹ️  This is normal if PerClassMetricsCallback didn't have access to model/eval_dataset during training"
        )
        print(
            "ℹ️  Per-class metrics are still available in the final classification report"
        )
        print("ℹ️  Skipping F1 per class over iterations plot")
        return

    # Find minimum number of evaluations
    min_evals = min(len(evals) for evals in per_class_metrics_per_fold)

    if min_evals == 0:
        print("⚠️  No evaluation steps found")
        print("ℹ️  Skipping F1 per class over iterations plot")
        return

    print(
        f"📊 Aligning {min_evals} evaluation points across {len(per_class_metrics_per_fold)} folds"
    )

    # Collect F1 scores per class at each evaluation index
    f1_by_class_and_eval = defaultdict(lambda: defaultdict(list))
    steps_by_eval = defaultdict(list)

    for fold_evals in per_class_metrics_per_fold:
        for eval_idx in range(min_evals):
            entry = fold_evals[eval_idx]
            steps_by_eval[eval_idx].append(entry.get("step", 0))

            for label, metrics in entry.get("per_class_metrics", {}).items():
                if label != "O":  # Exclude 'O' label
                    f1_by_class_and_eval[label][eval_idx].append(metrics.get("f1", 0))

    # Get all entity labels
    entity_labels = sorted([l for l in f1_by_class_and_eval.keys() if l != "O"])

    if not entity_labels:
        print("⚠️  No entity labels found")
        return

    # Calculate mean steps for x-axis
    eval_indices = sorted(steps_by_eval.keys())
    mean_steps = [np.mean(steps_by_eval[idx]) for idx in eval_indices]

    # Create plot
    fig, ax = plt.subplots(figsize=(14, 8))

    colors = plt.cm.tab20(np.linspace(0, 1, len(entity_labels)))

    for idx, label in enumerate(entity_labels):
        f1_means = [
            np.mean(f1_by_class_and_eval[label][eval_idx]) for eval_idx in eval_indices
        ]
        f1_stds = [
            np.std(f1_by_class_and_eval[label][eval_idx]) for eval_idx in eval_indices
        ]

        ax.plot(
            mean_steps,
            f1_means,
            label=label,
            linewidth=2,
            marker="o",
            markersize=3,
            color=colors[idx],
        )
        ax.fill_between(
            mean_steps,
            np.array(f1_means) - np.array(f1_stds),
            np.array(f1_means) + np.array(f1_stds),
            alpha=0.2,
            color=colors[idx],
        )

    ax.set_xlabel("Training Steps", fontsize=12, fontweight="bold")
    ax.set_ylabel("F1-Score", fontsize=12, fontweight="bold")
    ax.set_title(
        f"F1 Measure per Output Class vs Training Iterations - {model_name}",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])

    plt.tight_layout()

    if display:
        plt.show()
    else:
        plt.close()

    print(f"✅ Aggregate F1 per class visualization displayed")


def plot_entity_distribution_across_folds(
    fold_results: List[Dict], model_name: str = "Model", display: bool = True
):
    print(f"\n{'='*80}")
    print(f"PLOTTING ENTITY DISTRIBUTION ACROSS {len(fold_results)} FOLDS")
    print(f"{'='*80}")

    # Extract entity distributions from each fold
    fold_distributions = []
    for fold in fold_results:
        if "distributions" in fold and "val" in fold["distributions"]:
            fold_distributions.append(fold["distributions"]["val"])

    if not fold_distributions:
        print("⚠️  No entity distributions found in fold results")
        return

    # Get all unique entity types
    all_entities = set()
    for dist in fold_distributions:
        all_entities.update(dist.keys())
    all_entities = sorted(list(all_entities))

    # Prepare data for grouped bar chart
    n_folds = len(fold_distributions)
    n_entities = len(all_entities)

    # Create matrix: rows = entities, columns = folds
    data_matrix = np.zeros((n_entities, n_folds))
    for fold_idx, dist in enumerate(fold_distributions):
        for entity_idx, entity in enumerate(all_entities):
            data_matrix[entity_idx, fold_idx] = dist.get(entity, 0)

    # Create grouped bar chart
    fig, ax = plt.subplots(figsize=(16, 8))

    x = np.arange(n_entities)
    width = 0.15  # Width of each bar

    colors = plt.cm.Set3(np.linspace(0, 1, n_folds))

    for fold_idx in range(n_folds):
        offset = (fold_idx - n_folds / 2) * width + width / 2
        bars = ax.bar(
            x + offset,
            data_matrix[:, fold_idx],
            width,
            label=f"Fold {fold_idx + 1}",
            color=colors[fold_idx],
            edgecolor="black",
            linewidth=0.5,
        )

    ax.set_xlabel("Entity Types", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Appearances", fontsize=13, fontweight="bold")
    ax.set_title(
        f"Entity Type Distribution Across {n_folds} Cross-Validation Folds - {model_name}",
        fontsize=15,
        fontweight="bold",
        pad=20,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(all_entities, rotation=45, ha="right", fontsize=10)
    ax.legend(loc="upper right", fontsize=11)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout()

    if display:
        plt.show()
    else:
        plt.close()

    print(f"✅ Entity distribution across folds visualization displayed")

    return fig if not display else None


def plot_training_validation_loss_across_folds(
    fold_results: List[Dict], model_name: str = "Model", display: bool = True
):
    print(f"\n{'='*80}")
    print(f"PLOTTING TRAINING AND VALIDATION LOSS ACROSS {len(fold_results)} FOLDS")
    print(f"{'='*80}")

    # Collect all training histories
    all_histories = [
        fold["training_history"]
        for fold in fold_results
        if "training_history" in fold and fold["training_history"] is not None
    ]

    if not all_histories:
        print("⚠️  No training histories found in fold results")
        return

    # Extract training and validation loss from each fold
    train_losses_per_fold = []
    val_losses_per_fold = []
    train_steps_per_fold = []
    val_steps_per_fold = []

    for history in all_histories:
        # Training loss - entries with 'loss' but NOT 'eval_loss'
        train_entries = [
            (entry["step"], entry["loss"])
            for entry in history
            if "loss" in entry and "eval_loss" not in entry
        ]
        if train_entries:
            steps, losses = zip(*train_entries)
            train_steps_per_fold.append(list(steps))
            train_losses_per_fold.append(list(losses))

        # Validation loss - entries with 'eval_loss'
        val_entries = [
            (entry["step"], entry["eval_loss"])
            for entry in history
            if "eval_loss" in entry
        ]
        if val_entries:
            steps, losses = zip(*val_entries)
            val_steps_per_fold.append(list(steps))
            val_losses_per_fold.append(list(losses))

    if not train_losses_per_fold and not val_losses_per_fold:
        print("⚠️  No loss data found in training histories")
        return

    # Create plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))
    fig.suptitle(
        f"Training and Validation Loss Across Folds - {model_name}",
        fontsize=16,
        fontweight="bold",
    )

    colors = plt.cm.tab10(np.linspace(0, 1, len(fold_results)))

    # Plot 1: Training Loss
    if train_losses_per_fold:
        for fold_idx, (steps, losses) in enumerate(
            zip(train_steps_per_fold, train_losses_per_fold)
        ):
            ax1.plot(
                steps,
                losses,
                label=f"Fold {fold_idx + 1}",
                color=colors[fold_idx],
                linewidth=2,
                alpha=0.7,
            )
        ax1.set_xlabel("Training Steps", fontsize=12, fontweight="bold")
        ax1.set_ylabel("Training Loss", fontsize=12, fontweight="bold")
        ax1.set_title("Training Loss Over Iterations", fontsize=13, fontweight="bold")
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
    else:
        ax1.text(
            0.5,
            0.5,
            "No training loss data available",
            ha="center",
            va="center",
            fontsize=12,
        )
        ax1.set_title("Training Loss Over Iterations", fontsize=13, fontweight="bold")

    # Plot 2: Validation Loss
    if val_losses_per_fold:
        for fold_idx, (steps, losses) in enumerate(
            zip(val_steps_per_fold, val_losses_per_fold)
        ):
            ax2.plot(
                steps,
                losses,
                label=f"Fold {fold_idx + 1}",
                color=colors[fold_idx],
                linewidth=2,
                alpha=0.7,
                marker="o",
                markersize=4,
            )
        ax2.set_xlabel("Training Steps", fontsize=12, fontweight="bold")
        ax2.set_ylabel("Validation Loss", fontsize=12, fontweight="bold")
        ax2.set_title("Validation Loss Over Iterations", fontsize=13, fontweight="bold")
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
    else:
        ax2.text(
            0.5,
            0.5,
            "No validation loss data available",
            ha="center",
            va="center",
            fontsize=12,
        )
        ax2.set_title("Validation Loss Over Iterations", fontsize=13, fontweight="bold")

    plt.tight_layout()

    if display:
        plt.show()
    else:
        plt.close()

    print(f"✅ Training and validation loss visualization displayed")

    return fig if not display else None


def plot_macro_micro_metrics_over_iterations(
    fold_results: List[Dict], model_name: str = "Model", display: bool = True
):
    print(f"\n{'='*80}")
    print(f"PLOTTING MACRO/MICRO-AVERAGED METRICS OVER ITERATIONS")
    print(f"{'='*80}")

    # Collect all training histories
    all_histories = [
        fold["training_history"]
        for fold in fold_results
        if "training_history" in fold and fold["training_history"] is not None
    ]

    if not all_histories:
        print("⚠️  No training histories found in fold results")
        return

    # Extract evaluation metrics from each fold
    eval_metrics_per_fold = []
    for history in all_histories:
        # Filter for entries that have evaluation metrics
        eval_entries = [
            entry
            for entry in history
            if "eval_loss" in entry and "eval_precision" in entry
        ]
        if eval_entries:
            eval_metrics_per_fold.append(eval_entries)

    if not eval_metrics_per_fold:
        print("⚠️  No evaluation metrics found in training histories")
        print(
            "    Make sure your TrainingArguments has eval_steps set and evaluation is running"
        )
        print("    ")
        print("    Debug info:")
        if all_histories:
            sample_history = all_histories[0]
            if sample_history:
                print(f"      - Training history has {len(sample_history)} entries")
                print(
                    f"      - Sample entry keys: {list(sample_history[0].keys()) if sample_history else 'N/A'}"
                )
                eval_entries_count = sum(1 for e in sample_history if "eval_loss" in e)
                print(f"      - Entries with 'eval_loss': {eval_entries_count}")
                eval_prec_count = sum(
                    1 for e in sample_history if "eval_precision" in e
                )
                print(f"      - Entries with 'eval_precision': {eval_prec_count}")
        return

    # Find minimum number of evaluations
    min_evals = min(len(evals) for evals in eval_metrics_per_fold)

    if min_evals == 0:
        print("⚠️  No evaluation steps found")
        return

    print(
        f"📊 Aligning {min_evals} evaluation points across {len(eval_metrics_per_fold)} folds"
    )

    # Aggregate metrics by evaluation index
    metrics_by_eval_idx = defaultdict(lambda: defaultdict(list))

    for fold_evals in eval_metrics_per_fold:
        for eval_idx in range(min_evals):
            entry = fold_evals[eval_idx]
            metrics_by_eval_idx[eval_idx]["step"].append(entry.get("step", 0))
            metrics_by_eval_idx[eval_idx]["precision"].append(
                entry.get("eval_precision", 0)
            )
            metrics_by_eval_idx[eval_idx]["recall"].append(entry.get("eval_recall", 0))
            metrics_by_eval_idx[eval_idx]["f1"].append(entry.get("eval_f1", 0))
            metrics_by_eval_idx[eval_idx]["accuracy"].append(
                entry.get("eval_accuracy", 0)
            )

    # Calculate mean and std
    eval_indices = sorted(metrics_by_eval_idx.keys())
    steps = [np.mean(metrics_by_eval_idx[idx]["step"]) for idx in eval_indices]

    prec_mean = [np.mean(metrics_by_eval_idx[idx]["precision"]) for idx in eval_indices]
    prec_std = [np.std(metrics_by_eval_idx[idx]["precision"]) for idx in eval_indices]

    rec_mean = [np.mean(metrics_by_eval_idx[idx]["recall"]) for idx in eval_indices]
    rec_std = [np.std(metrics_by_eval_idx[idx]["recall"]) for idx in eval_indices]

    f1_mean = [np.mean(metrics_by_eval_idx[idx]["f1"]) for idx in eval_indices]
    f1_std = [np.std(metrics_by_eval_idx[idx]["f1"]) for idx in eval_indices]

    # Create comprehensive plot
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle(
        f"Macro-Averaged Performance Metrics Over Iterations - {model_name}\n(Mean ± Std across {len(fold_results)} folds)",
        fontsize=16,
        fontweight="bold",
    )

    # Plot 1: Precision
    ax1.plot(
        steps,
        prec_mean,
        "b-",
        linewidth=2.5,
        marker="o",
        markersize=5,
        label="Precision",
    )
    ax1.fill_between(
        steps,
        np.array(prec_mean) - np.array(prec_std),
        np.array(prec_mean) + np.array(prec_std),
        alpha=0.3,
        color="blue",
    )
    ax1.set_xlabel("Training Steps", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Precision", fontsize=12, fontweight="bold")
    ax1.set_title("Macro-Averaged Precision", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1.05])

    # Plot 2: Recall
    ax2.plot(
        steps, rec_mean, "r-", linewidth=2.5, marker="s", markersize=5, label="Recall"
    )
    ax2.fill_between(
        steps,
        np.array(rec_mean) - np.array(rec_std),
        np.array(rec_mean) + np.array(rec_std),
        alpha=0.3,
        color="red",
    )
    ax2.set_xlabel("Training Steps", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Recall", fontsize=12, fontweight="bold")
    ax2.set_title("Macro-Averaged Recall", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1.05])

    # Plot 3: F1-Score
    ax3.plot(
        steps, f1_mean, "g-", linewidth=2.5, marker="^", markersize=5, label="F1-Score"
    )
    ax3.fill_between(
        steps,
        np.array(f1_mean) - np.array(f1_std),
        np.array(f1_mean) + np.array(f1_std),
        alpha=0.3,
        color="green",
    )
    ax3.set_xlabel("Training Steps", fontsize=12, fontweight="bold")
    ax3.set_ylabel("F1-Score", fontsize=12, fontweight="bold")
    ax3.set_title("Macro-Averaged F1-Score", fontsize=13, fontweight="bold")
    ax3.legend(fontsize=11)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim([0, 1.05])

    # Plot 4: All metrics together
    ax4.plot(
        steps, prec_mean, "b-", linewidth=2, marker="o", markersize=4, label="Precision"
    )
    ax4.plot(
        steps, rec_mean, "r-", linewidth=2, marker="s", markersize=4, label="Recall"
    )
    ax4.plot(
        steps, f1_mean, "g-", linewidth=2, marker="^", markersize=4, label="F1-Score"
    )
    ax4.set_xlabel("Training Steps", fontsize=12, fontweight="bold")
    ax4.set_ylabel("Score", fontsize=12, fontweight="bold")
    ax4.set_title("All Metrics Combined", fontsize=13, fontweight="bold")
    ax4.legend(fontsize=11)
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim([0, 1.05])

    plt.tight_layout()

    if display:
        plt.show()
    else:
        plt.close()

    print(f"✅ Macro/micro-averaged metrics visualization displayed")

    return fig if not display else None


def compute_overall_statistics(fold_results: List[Dict]) -> Dict[str, Dict[str, float]]:
    # Extract metrics from all folds
    all_metrics = []
    for fold in fold_results:
        if "metrics" in fold and fold["metrics"] is not None:
            metrics = fold["metrics"]
            if "f1" in metrics:
                all_metrics.append(metrics)

    if not all_metrics:
        print("⚠️  No valid metrics found in fold results")
        return {
            "precision_mean": 0.0,
            "precision_std": 0.0,
            "recall_mean": 0.0,
            "recall_std": 0.0,
            "f1_mean": 0.0,
            "f1_std": 0.0,
            "accuracy_mean": 0.0,
            "accuracy_std": 0.0,
        }

    # Extract values for each metric
    precisions = [m.get("precision", 0.0) for m in all_metrics]
    recalls = [m.get("recall", 0.0) for m in all_metrics]
    f1s = [m.get("f1", 0.0) for m in all_metrics]
    accuracies = [m.get("accuracy", 0.0) for m in all_metrics]

    # Compute mean and standard deviation
    overall_stats = {
        "precision_mean": np.mean(precisions),
        "precision_std": np.std(precisions),
        "recall_mean": np.mean(recalls),
        "recall_std": np.std(recalls),
        "f1_mean": np.mean(f1s),
        "f1_std": np.std(f1s),
        "accuracy_mean": np.mean(accuracies),
        "accuracy_std": np.std(accuracies),
    }

    print(f"📊 Computed overall statistics from {len(all_metrics)} folds")
    return overall_stats


def compute_per_entity_statistics(
    fold_results: List[Dict],
) -> Dict[str, Dict[str, float]]:
    # Try to extract per-entity metrics from detailed classification reports
    entity_metrics = defaultdict(
        lambda: {"precision": [], "recall": [], "f1": [], "support": []}
    )

    for fold in fold_results:
        # Check if fold has per_class_metrics from detailed_evaluation
        if "per_class_metrics" in fold and fold["per_class_metrics"] is not None:
            per_class = fold["per_class_metrics"]
            for label, metrics in per_class.items():
                if label != "O" and "-" in label:  # Only entity labels, not 'O'
                    entity_type = label.split("-", 1)[
                        1
                    ]  # Extract entity type from B-/I- prefix
                    entity_metrics[entity_type]["precision"].append(
                        metrics.get("precision", 0.0)
                    )
                    entity_metrics[entity_type]["recall"].append(
                        metrics.get("recall", 0.0)
                    )
                    entity_metrics[entity_type]["f1"].append(metrics.get("f1", 0.0))
                    entity_metrics[entity_type]["support"].append(
                        metrics.get("support", 0)
                    )

    if not entity_metrics:
        print("⚠️  No per-entity metrics found in fold results")
        return {}

    # Compute mean and std for each entity type
    per_entity_stats = {}
    for entity_type, metrics in entity_metrics.items():
        if metrics["f1"]:  # Only include entities that have data
            per_entity_stats[entity_type] = {
                "precision_mean": np.mean(metrics["precision"]),
                "precision_std": np.std(metrics["precision"]),
                "recall_mean": np.mean(metrics["recall"]),
                "recall_std": np.std(metrics["recall"]),
                "f1_mean": np.mean(metrics["f1"]),
                "f1_std": np.std(metrics["f1"]),
                "support_mean": np.mean(metrics["support"]),
                "support_std": np.std(metrics["support"]),
            }

    print(f"📊 Computed per-entity statistics for {len(per_entity_stats)} entity types")
    return per_entity_stats


def create_aggregate_report_across_folds(
    fold_results: List[Dict], model_name: str = "Model", display: bool = True
):
    print(f"\n{'='*80}")
    print(f"CREATING AGGREGATE REPORT ACROSS {len(fold_results)} FOLDS")
    print(f"{'='*80}")

    # 1. Plot entity distribution across folds
    print(f"\n📊 Plotting entity distribution across folds...")
    plot_entity_distribution_across_folds(fold_results, model_name, display)

    # 2. Plot training and validation loss
    print(f"\n📉 Plotting training and validation loss...")
    plot_training_validation_loss_across_folds(fold_results, model_name, display)

    # 3. Plot macro/micro-averaged metrics over iterations
    print(f"\n📈 Plotting macro/micro-averaged metrics over iterations...")
    plot_macro_micro_metrics_over_iterations(fold_results, model_name, display)

    # 4. Aggregate training metrics
    print(f"\n📈 Aggregating training metrics...")
    training_metrics = aggregate_training_metrics_across_folds(
        fold_results, model_name, display
    )

    # 5. Aggregate per-class metrics
    print(f"\n📊 Aggregating per-class metrics...")
    per_class_metrics = aggregate_per_class_metrics_across_folds(
        fold_results, model_name, display
    )
    if per_class_metrics is None:
        print("⚠️  No per-class metrics available")

    # 6. Aggregate confusion matrix
    print(f"\n🔥 Aggregating confusion matrices...")
    cm_result = aggregate_confusion_matrix_across_folds(
        fold_results, model_name, display
    )
    cm, labels = None, None
    if cm_result is not None:
        cm, labels = cm_result[0], cm_result[1]

    # 7. Aggregate F1 per class over iterations
    print(f"\n📈 Aggregating F1 per class over iterations...")
    aggregate_f1_per_class_over_iterations(fold_results, model_name, display)

    # 8. Compute overall statistics across folds
    print(f"\n📊 Computing overall statistics across folds...")
    overall_stats = compute_overall_statistics(fold_results)

    # 9. Compute per-entity statistics across folds
    print(f"\n📊 Computing per-entity statistics across folds...")
    per_entity_stats = compute_per_entity_statistics(fold_results)

    print(f"\n✅ Aggregate report completed!")
    print(f"\nAll visualizations displayed in notebook above.")

    return {
        "overall": overall_stats,  # NEW: Overall performance statistics
        "per_entity": per_entity_stats,  # NEW: Per-entity performance statistics
        "training_metrics": training_metrics,
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": cm,
        "labels": labels,
    }

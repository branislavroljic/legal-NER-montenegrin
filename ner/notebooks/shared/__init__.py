# Import key classes and functions for easy access
from .config import (
    ENTITY_TYPES,
    BIO_LABELS,
    get_default_model_config,
    get_model_config,
    get_paths,
    setup_environment,
)

from .data_processing import (
    LabelStudioToBIOConverter,
    load_labelstudio_data,
    analyze_labelstudio_data,
    validate_bio_examples,
    load_mlm_documents,
)

from .dataset import (
    NERDataset,
    tokenize_and_align_labels_with_sliding_window_hybrid,
    create_huggingface_datasets,
)

from .model_utils import (
    load_model_and_tokenizer,
    create_training_arguments,
    create_trainer,
    detailed_evaluation,
    setup_device_and_seed,
    PerClassMetricsCallback,
)

from .evaluation import (
    analyze_entity_distribution_per_fold,
    generate_detailed_classification_report,
    aggregate_training_metrics_across_folds,
    aggregate_per_class_metrics_across_folds,
    aggregate_confusion_matrix_across_folds,
    aggregate_f1_per_class_over_iterations,
    create_aggregate_report_across_folds,
    # New visualization functions
    plot_entity_distribution_across_folds,
    plot_training_validation_loss_across_folds,
    plot_macro_micro_metrics_over_iterations,
)


__version__ = "1.0.0"
__author__ = "Serbian Legal NER Team"

__all__ = [
    # Config
    "ENTITY_TYPES",
    "BIO_LABELS",
    "get_default_model_config",
    "get_model_config",
    "get_paths",
    "setup_environment",
    # Data processing
    "LabelStudioToBIOConverter",
    "load_labelstudio_data",
    "analyze_labelstudio_data",
    "validate_bio_examples",
    "load_mlm_documents",
    # Dataset
    "NERDataset",
    "tokenize_and_align_labels_with_sliding_window_hybrid",
    "create_huggingface_datasets",
    # Model utilities
    "load_model_and_tokenizer",
    "create_training_arguments",
    "create_trainer",
    "detailed_evaluation",
    "setup_device_and_seed",
    "PerClassMetricsCallback",
    # Evaluation - Per-fold tracking
    "analyze_entity_distribution_per_fold",
    "generate_detailed_classification_report",
    # Evaluation - Aggregate across folds
    "aggregate_training_metrics_across_folds",
    "aggregate_per_class_metrics_across_folds",
    "aggregate_confusion_matrix_across_folds",
    "aggregate_f1_per_class_over_iterations",
    "create_aggregate_report_across_folds",
    "plot_entity_distribution_across_folds",
    "plot_training_validation_loss_across_folds",
    "plot_macro_micro_metrics_over_iterations",
]

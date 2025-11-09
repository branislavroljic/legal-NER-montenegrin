import torch
import numpy as np
from typing import Dict, Tuple
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    TrainerCallback,
)
from seqeval.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics import classification_report, precision_recall_fscore_support


def load_model_and_tokenizer(
    model_name: str, num_labels: int, id2label: Dict, label2id: Dict
) -> Tuple[AutoModelForTokenClassification, AutoTokenizer]:

    print(f"🔄 Loading model and tokenizer...")
    print(f"📥 Model: {model_name}")
    print(f"🏷️  Number of labels: {num_labels}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    print(f"✅ Loaded tokenizer (vocab size: {tokenizer.vocab_size})")

    # Load model
    model = AutoModelForTokenClassification.from_pretrained(
        model_name, num_labels=num_labels, id2label=id2label, label2id=label2id
    )

    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    print(f"✅ Loaded model (parameters: {model.num_parameters():,})")
    print(f"🖥️  Device: {device}")

    return model, tokenizer


def create_training_arguments(
    output_dir: str,
    num_epochs: int = 8,
    batch_size: int = 4,
    eval_batch_size: int = 4,
    gradient_accumulation_steps: int = 2,
    learning_rate: float = 3e-5,
    warmup_ratio: int = 0.01,
    weight_decay: float = 0.01,
    eval_steps: int = 100,
    save_steps: int = 500,
    logging_steps: int = 50,
    early_stopping_patience: int = 3,
) -> TrainingArguments:

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        logging_dir=f"{output_dir}/logs",
        logging_steps=logging_steps,
        evaluation_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        greater_is_better=True,
        save_total_limit=3,
        learning_rate=learning_rate,
        fp16=True,
        lr_scheduler_type="linear",
        dataloader_num_workers=0,  # Avoid multiprocessing issues
        remove_unused_columns=False,
        push_to_hub=False,
        report_to=None,  # Disable wandb/tensorboard
    )

    print(f"⚙️  Training configuration:")
    print(f"  Epochs: {num_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {learning_rate}")
    # print(f"  Warmup steps: {warmup_steps}")
    print(f"  Weight decay: {weight_decay}")
    print(f"  Early stopping patience: {early_stopping_patience}")

    return training_args


def compute_metrics(eval_pred, id_to_label: Dict[int, str]):
    predictions, labels = eval_pred

    # Handle both CRF (2D) and standard model (3D) predictions
    if len(predictions.shape) == 3:
        # Standard model: (batch, seq, num_labels) -> apply argmax
        predictions = np.argmax(predictions, axis=2)
    # else: CRF model: (batch, seq) -> already decoded

    # Remove ignored index (special tokens)
    true_predictions = [
        [id_to_label[p] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    true_labels = [
        [id_to_label[l] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]

    # Calculate metrics
    results = {
        "precision": precision_score(true_labels, true_predictions),
        "recall": recall_score(true_labels, true_predictions),
        "f1": f1_score(true_labels, true_predictions),
        "accuracy": accuracy_score(true_labels, true_predictions),
    }

    return results


def create_trainer(
    model,
    training_args,
    train_dataset,
    val_dataset,
    data_collator,
    tokenizer,
    id_to_label: Dict[int, str],
    early_stopping_patience: int = 3,
    additional_callbacks: list = None,
) -> Trainer:

    # Create compute_metrics function with id_to_label bound
    def compute_metrics_fn(eval_pred):
        return compute_metrics(eval_pred, id_to_label)

    # Build callbacks list
    callbacks = [EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)]
    if additional_callbacks:
        if isinstance(additional_callbacks, list):
            callbacks.extend(additional_callbacks)
        else:
            callbacks.append(additional_callbacks)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
        callbacks=callbacks,
    )

    print(
        f"🏋️  Created trainer with early stopping (patience: {early_stopping_patience})"
    )
    if additional_callbacks:
        callback_names = [
            type(cb).__name__
            for cb in (
                additional_callbacks
                if isinstance(additional_callbacks, list)
                else [additional_callbacks]
            )
        ]
        print(f"📊 Additional callbacks: {', '.join(callback_names)}")
    print(f"📊 Training dataset size: {len(train_dataset)}")
    print(f"📊 Validation dataset size: {len(val_dataset)}")

    return trainer


def detailed_evaluation(
    trainer: Trainer,
    dataset,
    dataset_name: str = "Test",
    id_to_label: Dict[int, str] = None,
) -> Dict:
    predictions = trainer.predict(dataset)

    # Handle both CRF (2D) and standard model (3D) predictions
    if len(predictions.predictions.shape) == 3:
        # Standard model: (batch, seq, num_labels) -> apply argmax
        y_pred = np.argmax(predictions.predictions, axis=2)
    else:
        # CRF model: (batch, seq) -> already decoded
        y_pred = predictions.predictions

    y_true = predictions.label_ids

    # Convert to label strings
    if id_to_label is None:
        id_to_label = trainer.model.config.id2label

    true_predictions = [
        [id_to_label[p] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(y_pred, y_true)
    ]
    true_labels = [
        [id_to_label[l] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(y_pred, y_true)
    ]

    # Calculate overall metrics
    precision = precision_score(true_labels, true_predictions)
    recall = recall_score(true_labels, true_predictions)
    f1 = f1_score(true_labels, true_predictions)
    accuracy = accuracy_score(true_labels, true_predictions)

    print(f"\n📊 {dataset_name} Set Results:")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  F1-score: {f1:.4f}")
    print(f"  Accuracy: {accuracy:.4f}")

    # Flatten for classification report
    flat_true = [label for seq in true_labels for label in seq]
    flat_pred = [label for seq in true_predictions for label in seq]

    # Print classification report
    print(f"\n{dataset_name} Set - Detailed Classification Report:")
    print(classification_report(flat_true, flat_pred, zero_division=0))

    # Return both metrics and predictions
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "true_predictions": true_predictions,
        "true_labels": true_labels,
        "flat_true": flat_true,
        "flat_pred": flat_pred,
    }


def setup_device_and_seed(seed: int = 42) -> torch.device:
    import random
    import numpy as np

    # Set random seeds
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"🔧 Setup complete:")
    print(f"  PyTorch version: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"  Device: {device}")
    print(f"  Random seed: {seed}")

    return device


class PerClassMetricsCallback(TrainerCallback):

    def __init__(self, id_to_label: Dict[int, str]):
        self.id_to_label = id_to_label
        self.training_history = []
        self.trainer = None  # Will be set by on_init_end

    def on_init_end(self, args, state, control, **kwargs):
        # Store reference to trainer if available
        if "model" in kwargs:
            self.model = kwargs["model"]

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is None:
            return

        # Try to get model and eval dataset from kwargs or stored references
        model = kwargs.get("model", getattr(self, "model", None))

        # Try to get eval_dataset from kwargs
        eval_dataset = kwargs.get("eval_dataset")

        if model is None or eval_dataset is None:
            # Just store the basic metrics
            self.training_history.append(
                {"step": state.global_step, "epoch": state.epoch, **metrics}
            )
            return

        # Compute per-class metrics
        try:
            per_class_metrics = self._compute_per_class_metrics(
                model, eval_dataset, args.device
            )

            # Store in history
            self.training_history.append(
                {
                    "step": state.global_step,
                    "epoch": state.epoch,
                    "eval_loss": metrics.get("eval_loss", 0),
                    "eval_precision": metrics.get("eval_precision", 0),
                    "eval_recall": metrics.get("eval_recall", 0),
                    "eval_f1": metrics.get("eval_f1", 0),
                    "eval_accuracy": metrics.get("eval_accuracy", 0),
                    "per_class_metrics": per_class_metrics,
                }
            )

        except Exception as e:
            print(f"⚠️  Warning: Could not compute per-class metrics: {e}")
            # Store basic metrics anyway
            self.training_history.append(
                {"step": state.global_step, "epoch": state.epoch, **metrics}
            )

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return

        if "loss" in logs:
            self.training_history.append(
                {"step": state.global_step, "epoch": state.epoch, "loss": logs["loss"]}
            )

    def _compute_per_class_metrics(self, model, eval_dataset, device):
        model.eval()

        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for item, i in enumerate(eval_dataset):
                input_ids = torch.tensor([item["input_ids"]]).to(device)
                attention_mask = torch.tensor([item["attention_mask"]]).to(device)
                labels = item["labels"]

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                if logits.dim() == 3:
                    predictions = torch.argmax(logits, dim=-1)
                else:
                    predictions = logits.long()

                # Get predictions and labels for non-padding tokens
                pred_labels = predictions[0].cpu().numpy()
                true_labels = np.array(labels)

                # Filter out padding (-100)
                mask = true_labels != -100
                pred_labels = pred_labels[mask]
                true_labels = true_labels[mask]

                all_predictions.extend(pred_labels)
                all_labels.extend(true_labels)

        # Convert to label names
        pred_label_names = [self.id_to_label.get(p, "O") for p in all_predictions]
        true_label_names = [self.id_to_label.get(t, "O") for t in all_labels]

        # Compute per-class metrics
        unique_labels = sorted(list(set(true_label_names)))
        precision, recall, f1, support = precision_recall_fscore_support(
            true_label_names,
            pred_label_names,
            labels=unique_labels,
            average=None,
            zero_division=0,
        )

        per_class_metrics = {}
        for i, label in enumerate(unique_labels):
            per_class_metrics[label] = {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }

        return per_class_metrics

    def get_training_history(self):
        return self.training_history

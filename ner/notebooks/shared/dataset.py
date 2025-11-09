import numpy as np
from typing import List, Dict, Tuple
from transformers import AutoTokenizer
from datasets import Dataset as HFDataset


class NERDataset:

    def __init__(self, bio_examples: List[Dict]):
        self.examples = bio_examples
        self.label_to_id = self._create_label_mapping()
        self.id_to_label = {v: k for k, v in self.label_to_id.items()}

    def _create_label_mapping(self) -> Dict[str, int]:
        all_labels = set(["O"])  # Start with 'O' label

        for example in self.examples:
            all_labels.update(example["labels"])

        # Sort labels to ensure consistent ordering
        sorted_labels = sorted(list(all_labels))
        return {label: idx for idx, label in enumerate(sorted_labels)}

    def get_num_labels(self) -> int:
        return len(self.label_to_id)

    def prepare_for_training(self) -> List[Dict]:
        prepared_examples = []

        for example in self.examples:
            prepared_examples.append(
                {
                    "tokens": example["tokens"],
                    "labels": example["labels"],
                    "text": example.get("text", ""),
                }
            )

        return prepared_examples

    def get_label_statistics(self) -> Dict:
        label_counts = {}
        total_tokens = 0

        for example in self.examples:
            for label in example["labels"]:
                label_counts[label] = label_counts.get(label, 0) + 1
                total_tokens += 1

        # Calculate entity type counts (B- and I- combined)
        entity_counts = {}
        for label, count in label_counts.items():
            if label != "O":
                entity_type = label.split("-")[1] if "-" in label else label
                entity_counts[entity_type] = entity_counts.get(entity_type, 0) + count

        return {
            "label_counts": label_counts,
            "entity_counts": entity_counts,
            "total_tokens": total_tokens,
            "num_examples": len(self.examples),
        }


def tokenize_and_align_labels_with_sliding_window_hybrid(
    examples: List[Dict],
    tokenizer: AutoTokenizer,
    label_to_id: Dict[str, int],
    max_length: int = 512,
    stride: int = 128,
    include_word_ids: bool = False,
) -> List[Dict]:
    tokenized_inputs = []
    id_to_label = {v: k for k, v in label_to_id.items()}

    for example in examples:
        tokens = example["tokens"]
        labels = example["labels"]

        # Step 1: Tokenize words without special tokens using fast HF tokenizer
        tokenized = tokenizer(
            tokens, is_split_into_words=True, add_special_tokens=False
        )
        input_ids = tokenized["input_ids"]

        # Step 2: Align labels with subwords
        all_labels = []
        word_ids_map = [] if include_word_ids else None

        for word_idx, word in enumerate(tokens):
            subword_ids = tokenizer.encode(word, add_special_tokens=False)
            if not subword_ids:
                continue

            # First subword gets the label, rest get -100 (ignored in loss)
            all_labels.append(label_to_id[labels[word_idx]])
            all_labels.extend([-100] * (len(subword_ids) - 1))

            # Only track word IDs if requested (for debugging)
            if include_word_ids:
                word_ids_map.extend([word_idx] * len(subword_ids))

        # Step 3: Manual sliding window with full coverage
        effective_max_len = max_length - 2  # Reserve space for [CLS] and [SEP]
        start = 0

        while start < len(input_ids):
            end = min(start + effective_max_len, len(input_ids))

            chunk_input_ids = input_ids[start:end]
            chunk_labels = all_labels[start:end]

            # Only extract word_ids if we're tracking them
            if include_word_ids:
                chunk_word_ids = word_ids_map[start:end]

            # Step 4: BIO correction at chunk boundaries
            # If chunk starts with I-*, convert to B-* (new entity start in this chunk)
            if chunk_labels and chunk_labels[0] != -100:
                label_name = id_to_label.get(chunk_labels[0], "O")
                if label_name.startswith("I-"):
                    # Convert I-ENTITY to B-ENTITY at chunk start
                    new_label_name = "B-" + label_name[2:]
                    if new_label_name in label_to_id:
                        chunk_labels[0] = label_to_id[new_label_name]

            # Step 5: Add special tokens
            chunk_input_ids = (
                [tokenizer.cls_token_id] + chunk_input_ids + [tokenizer.sep_token_id]
            )
            chunk_labels = [-100] + chunk_labels + [-100]
            chunk_attention_mask = [1] * len(chunk_input_ids)

            if include_word_ids:
                chunk_word_ids = [None] + chunk_word_ids + [None]

            # Step 6: Pad to max_length
            padding_len = max_length - len(chunk_input_ids)
            if padding_len > 0:
                chunk_input_ids += [tokenizer.pad_token_id] * padding_len
                chunk_labels += [-100] * padding_len
                chunk_attention_mask += [0] * padding_len

                if include_word_ids:
                    chunk_word_ids += [None] * padding_len

            # Append chunk (only include word_ids if requested)
            chunk_dict = {
                "input_ids": chunk_input_ids,
                "attention_mask": chunk_attention_mask,
                "labels": chunk_labels,
            }

            if include_word_ids:
                chunk_dict["word_ids"] = chunk_word_ids

            tokenized_inputs.append(chunk_dict)

            # Move to next window or break if we've covered everything
            if end == len(input_ids):
                break
            start += stride

    return tokenized_inputs


def create_huggingface_datasets(
    train_tokenized: List[Dict], val_tokenized: List[Dict], test_tokenized: List[Dict]
) -> Tuple[HFDataset, HFDataset, HFDataset]:
    train_dataset = HFDataset.from_list(train_tokenized)
    val_dataset = HFDataset.from_list(val_tokenized)
    test_dataset = HFDataset.from_list(test_tokenized)

    print(f"📦 Created HuggingFace datasets:")
    print(f"  Training: {len(train_dataset)} examples")
    print(f"  Validation: {len(val_dataset)} examples")
    print(f"  Test: {len(test_dataset)} examples")

    return train_dataset, val_dataset, test_dataset

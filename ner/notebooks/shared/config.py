import os
from typing import Dict, List


# NER entity types
ENTITY_TYPES = [
    "COURT",
    "DECISION_DATE",
    "CASE_NUMBER",
    "CRIMINAL_ACT",
    "PROSECUTOR",
    "DEFENDANT",
    "JUDGE",
    "REGISTRAR",
    "SANCTION_TYPE",
    "SANCTION_VALUE",
    "PROVISION_MATERIAL",
    "PROVISION_PROCEDURAL",
    "PROCEDURE_COSTS",
    "VERDICT",
]


# BIO label mapping
def create_bio_labels(entity_types: List[str]) -> List[str]:
    labels = ["O"]  # Outside label
    for entity_type in entity_types:
        labels.extend([f"B-{entity_type}", f"I-{entity_type}"])
    return sorted(labels)


BIO_LABELS = create_bio_labels(ENTITY_TYPES)

# Default paths
DEFAULT_PATHS = {
    # Data paths
    "labelstudio_json": "/datasets/annotations/annotations.json",
    "judgments_dir": "/datasets/judgments",
    # MLM paths
    "mlm_data_dir": "/datasets/dapt-mlm",
    # Output paths
    "models_dir": "/storage/models",
    "logs_dir": "/storage/logs",
    "results_dir": "/storage/results",
}



def get_default_model_config() -> Dict:
    return {
        "max_length": 512,
        "stride": 128,
        "learning_rate": 3e-5,
        "batch_size": 8,
        "num_epochs": 8,
    }


def get_model_config(model_name: str = None) -> Dict:
    config = {
        "max_length": 512,
        "stride": 128,
        "learning_rate": 3e-5,
        "batch_size": 8,
        "num_epochs": 8,
    }
    if model_name:
        config["model_name"] = model_name
    return config


def get_paths(use_local: bool = False) -> Dict[str, str]:
    if use_local:
        return {
            "labelstudio_json": "./ner/annotations.json",
            "judgments_dir": "./mlm",
            "labelstudio_files_dir": "./ner/labelstudio_files",
            "mlm_data_dir": "./mlm",
            "models_dir": "./models",
            "logs_dir": "./logs",
            "results_dir": "./results",
        }
    else:
        return DEFAULT_PATHS


def setup_environment(use_local: bool = False, create_dirs: bool = True) -> Dict:
    paths = get_paths(use_local)

    if create_dirs:
        for path_name, path_value in paths.items():
            if path_name in ["models_dir", "logs_dir", "results_dir"]:
                os.makedirs(path_value, exist_ok=True)

    return {
        "paths": paths,
    }

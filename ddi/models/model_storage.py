"""
model_storage.py

Saves trained models to the saved_models/ folder and loads them again,
so a model does not have to be retrained every time it is needed
(for example in the Streamlit app, or when re-running experiments).

Files are saved with joblib, the standard way to store scikit-learn models.
The saved_models/ folder is listed in .gitignore, so these files are never
uploaded to GitHub - the code can always re-create them.
"""

import joblib

from ddi.config_loader import PROJECT_ROOT_FOLDER

SAVED_MODELS_FOLDER = PROJECT_ROOT_FOLDER / "saved_models"


def build_model_file_path(profile_name, seed, model_name, run_mode):
    """
    Build a file name that says exactly which model it is, e.g.
        credit_default__seed11__random_forest__development.joblib
    """
    if seed is None:
        seed_text = "seedNA"
    else:
        seed_text = f"seed{seed}"

    file_name = f"{profile_name}__{seed_text}__{model_name}__{run_mode}.joblib"
    file_path = SAVED_MODELS_FOLDER / file_name
    return file_path


def save_model_bundle(model_bundle, run_mode):
    """Save one trained model bundle to disk and return the file path."""
    SAVED_MODELS_FOLDER.mkdir(parents=True, exist_ok=True)
    file_path = build_model_file_path(
        model_bundle["profile_name"],
        model_bundle["seed"],
        model_bundle["model_name"],
        run_mode,
    )
    joblib.dump(model_bundle, file_path)
    return file_path


def load_model_bundle(profile_name, seed, model_name, run_mode):
    """Load a saved model bundle. Returns None if it has not been saved yet."""
    file_path = build_model_file_path(profile_name, seed, model_name, run_mode)
    if not file_path.exists():
        return None
    model_bundle = joblib.load(file_path)
    return model_bundle

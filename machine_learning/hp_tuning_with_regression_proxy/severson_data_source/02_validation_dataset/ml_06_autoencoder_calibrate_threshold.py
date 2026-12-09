# Calibrate the outlier-probability threshold of the exported Autoencoder
# model.
#
# Why: the per-cell thresholds in
# hp_06_autoencoder_hyperparam_proxy_severson.csv were each tuned for a
# model fitted on that cell alone. predict_proba scales
# the raw anomaly score by the min/max score of the model's own training
# data, so a threshold only has a meaning for the model it was tuned for.
# Their mean is therefore not a valid threshold for the exported model.
#
# What: the cycles flagged by each per-cell model can be compared across
# models, even though the thresholds cannot. They are used as pseudo-labels:
#   1. Refit each cell's model with its tuned hyperparameters and flag cycles
#      with its tuned threshold. This recreates the predictions of the
#      pipeline, which does not save them.
#   2. Score the same cell with the exported model (no refitting).
#   3. Select the one threshold for the exported model that agrees best with
#      the pseudo-labels (highest MCC, averaged over all validation cells).
# No true labels are used.
#
# Run order: ml_06_autoencoder_hyperparam_proxy_pipeline_severson.py
#            -> ml_06_autoencoder_export_model.py
#            -> ml_06_autoencoder_calibrate_threshold.py   (this script)
#            -> ../03_test_dataset/ml_06_autoencoder_test_pipeline_severson.py

# Standard library
from pathlib import Path

# Third-party libraries
import numpy as np
import pandas as pd
from joblib import load

# Custom osbad library for anomaly detection
import osbad.config as bconf
import osbad.hyperparam as hp
import osbad.modval as modval
from osbad.database import BenchDB, load_unique_cell_index
from osbad.model import ModelRunner

# Outputs are written next to this script, independent of the working dir
SCRIPT_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Path to the database directory
DB_DIR = bconf.DB_DIR

# Cell the exported model was trained on
# (see ml_06_autoencoder_export_model.py)
train_cell_label = "2017-05-12_5_4C-70per_3C_CH17"

# Exported model to calibrate
TRAINED_MODEL_FILEPATH = SCRIPT_DIR.joinpath(
    "exported_models_dir", f"autoencoder_train_{train_cell_label}.joblib"
)

# Tuned hyperparameters and threshold of each validation cell
hyperparam_filepath = SCRIPT_DIR.joinpath(
    "hp_06_autoencoder_hyperparam_proxy_severson.csv"
)

# Output: calibrated thresholds of all models, one row per model
calibrated_thresholds_filepath = SCRIPT_DIR.joinpath(
    "calibrated_thresholds_severson.csv"
)

# --------------------------------------------------------------------------
# Validation dataset (the same cells used for hyperparameter tuning)
db_filepath = DB_DIR.joinpath("train_dataset_severson.db")

db_features_filepath = DB_DIR.joinpath("train_features_severson_improved.db")

# Load only the cell labels; the full table needs several GB of memory
unique_cell_index_train = load_unique_cell_index(
    db_filepath, "df_train_dataset_sv"
)

calibration_cell_count = len(unique_cell_index_train)
print(f"Calibration cell count: {calibration_cell_count}")
print("-" * 70)

# --------------------------------------------------------------------------
if __name__ == "__main__":

    trained_model = load(TRAINED_MODEL_FILEPATH)
    print("Trained model configuration:")
    print(trained_model)
    print("-" * 70)

    cfg = hp.MODEL_CONFIG["autoencoder"]

    df_hyperparam_from_csv = pd.read_csv(hyperparam_filepath)

    # Same model features as in the pipeline and export scripts
    selected_feature_cols = ("log_max_diff_dQ", "log_max_diff_dV")

    outlier_proba_list = []
    pseudo_labels_list = []

    for idx, selected_cell_label in enumerate(unique_cell_index_train):

        benchdb = BenchDB(db_filepath, selected_cell_label)

        # Only the features are loaded, not the true labels
        df_features_per_cell = benchdb.load_features_db(
            db_features_filepath, dataset_type="train"
        )

        runner = ModelRunner(
            cell_label=selected_cell_label,
            df_input_features=df_features_per_cell,
            selected_feature_cols=selected_feature_cols,
        )

        Xdata = runner.create_model_x_input()

        # ----------------------------------------------------------------
        # Pseudo-labels: refit this cell's model with its tuned
        # hyperparameters and flag cycles with its tuned threshold
        df_param_per_cell = df_hyperparam_from_csv[
            df_hyperparam_from_csv["cell_index"] == selected_cell_label
        ]

        if df_param_per_cell.empty:
            raise ValueError(
                f"No hyperparameters for {selected_cell_label} in "
                + f"{hyperparam_filepath}. Run the pipeline first."
            )

        param_dict = df_param_per_cell.iloc[0].to_dict()

        cell_model = cfg.model_param(param_dict)
        cell_model.fit(Xdata)
        cell_proba = cell_model.predict_proba(Xdata)[:, cfg.proba_col]

        pseudo_labels = cell_proba >= param_dict["threshold"]

        # ----------------------------------------------------------------
        # Score the same cell with the exported model (no refitting)
        outlier_proba = trained_model.predict_proba(Xdata)[:, cfg.proba_col]

        outlier_proba_list.append(outlier_proba)
        pseudo_labels_list.append(pseudo_labels)

        print(
            f"cell-{idx} {selected_cell_label}: "
            + f"{pseudo_labels.sum()} pseudo-labelled anomalies"
        )

    print("-" * 70)

    # --------------------------------------------------------------------
    # Threshold with the highest mean MCC over all cells. The pseudo-labels
    # take the place of the true labels, so the selection is label-free.
    calibrated_threshold, best_agreement = modval.calibrate_threshold(
        proba_list=outlier_proba_list,
        y_true_list=pseudo_labels_list,
    )

    if best_agreement <= 0:
        raise ValueError("No threshold agrees with the pseudo-labels.")

    # Agreement of the previous threshold, for comparison
    avg_threshold = float(df_hyperparam_from_csv["threshold"].mean())
    _, avg_agreement = modval.calibrate_threshold(
        proba_list=outlier_proba_list,
        y_true_list=pseudo_labels_list,
        candidate_thresholds=np.array([avg_threshold]),
    )

    print(
        f"Mean of per-cell thresholds: {avg_threshold:.4f} "
        + f"(agreement {avg_agreement:.4f})"
    )
    print(
        f"Calibrated threshold:        {calibrated_threshold:.4f} "
        + f"(agreement {best_agreement:.4f})"
    )
    print("-" * 70)

    # --------------------------------------------------------------------
    # Export the calibrated threshold to the shared CSV of all models.
    # cell_index is the cell the exported model was trained on. The row of
    # this model is replaced; the rows of the other models are kept. Run the
    # calibration scripts one after another: each rewrites the whole file.
    df_calibrated_threshold = pd.DataFrame(
        [
            {
                "ml_model": "autoencoder",
                "cell_index": train_cell_label,
                "threshold": calibrated_threshold,
                "mean_agreement_mcc": best_agreement,
                "calibration_cell_count": calibration_cell_count,
            }
        ]
    )

    hp.export_current_model_metrics(
        model_name="autoencoder",
        selected_cell_label=train_cell_label,
        df_current_eval_metrics=df_calibrated_threshold,
        export_csv_filepath=calibrated_thresholds_filepath,
        if_exists="replace",
    )

    print(
        f"EXPORTED autoencoder threshold to {calibrated_thresholds_filepath}"
    )
    print("*" * 170)

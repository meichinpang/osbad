# Standard library
import os
import pprint
from pathlib import Path
from statistics import mode

# Third-party libraries
import duckdb
import matplotlib
import pandas as pd
from joblib import dump

# Figures are only saved; Tk crashes when worker threads collect its figures
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Custom osbad library for anomaly detection
import osbad.config as bconf
import osbad.hyperparam as hp
import osbad.modval as modval
import osbad.plotstyle as bstyle
import osbad.viz as bviz
from osbad.database import BenchDB, load_unique_cell_index
from osbad.model import ModelRunner

# Apply the shared figure style: LaTeX if available, otherwise mathtext
bstyle.apply_style()

# Outputs are written next to this script, independent of the working dir
SCRIPT_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Path to the database directory
DB_DIR = bconf.DB_DIR

# Robust per-cell scaling of the model features:
# (x - median) / (1.4826 * MAD)
ROBUST_SCALE = False

if ROBUST_SCALE:
    SCORE_MAP_XLABEL = r"Robust score of $\ln(\Delta Q_{\mathrm{scaled,max,cyc}} / \mathrm{Ah})$"
    SCORE_MAP_YLABEL = r"Robust score of $\ln(\Delta V_{\mathrm{scaled,max,cyc}} / \mathrm{V})$"
else:
    SCORE_MAP_XLABEL = (
        r"$\ln(\Delta Q_{\mathrm{scaled,max,cyc}} / \mathrm{Ah})$"
    )
    SCORE_MAP_YLABEL = (
        r"$\ln(\Delta V_{\mathrm{scaled,max,cyc}} / \mathrm{V})$"
    )

# Import frozen hyperparameters from the validation dataset
hyperparam_filepath = SCRIPT_DIR.joinpath("hp_04_lof_hyperparam_severson.csv")

# Export current metrics to CSV
hyperparam_eval_metrics_filepath = SCRIPT_DIR.joinpath(
    "eval_metrics_severson_train_export_model.csv"
)

# --------------------------------------------------------------------------
# Load only the train dataset
# Path to the DuckDB instance:
# "osbad/database/train_dataset_severson.db"
db_filepath = DB_DIR.joinpath("train_dataset_severson.db")

# Define the filepath to ``train_features_severson_improved.db``
# "osbad/database/train_features_severson_improved.db"
db_features_filepath = DB_DIR.joinpath("train_features_severson_improved.db")

# Load only the cell labels; the full table needs several GB of memory
unique_cell_index_train = load_unique_cell_index(
    db_filepath, "df_train_dataset_sv"
)
print(unique_cell_index_train)

training_cell_count = len(unique_cell_index_train)
print(f"Training cell count: {training_cell_count}")

selected_cell_label = "2017-05-12_5_4C-70per_3C_CH17"
print(f"Train model with average hyperparameters on {selected_cell_label}")
print("-" * 70)

# -------------------------------------------------------------------
# Create a subfolder to store fig output
# corresponding to each cell-index
selected_cell_artifacts_dir = bconf.artifacts_output_dir(selected_cell_label)

# -------------------------------------------------------------------
# Import the BenchDB class
# Load only the dataset based on the selected cell
benchdb = BenchDB(db_filepath, selected_cell_label)

# load the benchmarking dataset
df_selected_cell = benchdb.load_benchmark_dataset(dataset_type="train")

if df_selected_cell is not None:

    filter_col = ["cell_index", "cycle_index", "discharge_capacity", "voltage"]

    # Drop true labels from the benchmarking dataset
    # and filter for selected columns only
    df_selected_cell_without_labels = benchdb.drop_labels(
        df_selected_cell, filter_col
    )

    # print a subset of the dataframe
    # for diagnostics running in terminals
    print(df_selected_cell_without_labels.head(10).to_markdown())
    print("-" * 70)

    # --------------------------------------------------------------------
    # Custom features transformation pipeline
    # Load only the training features dataset
    df_features_per_cell = benchdb.load_features_db(
        db_features_filepath, dataset_type="train"
    )
    print(df_features_per_cell.head(10).to_markdown())
    print("-" * 70)

    unique_cycle_count = df_features_per_cell["cycle_index"].unique()

    # --------------------------------------------------------------------
    # Read hyperparameters values from CSV file
    df_hyperparam_from_csv = pd.read_csv(hyperparam_filepath)

    # Fit with mean hyperparameters from the training dataset
    # The 'n_neighbors' parameter of LocalOutlierFactor must be an int
    avg_n_neighbors = int(np.mean(df_hyperparam_from_csv["n_neighbors"]))

    mode_metric = mode(df_hyperparam_from_csv["metric"])

    # The 'leaf_size' parameter of LocalOutlierFactor must be an int
    median_leaf_size = int(np.mean(df_hyperparam_from_csv["leaf_size"]))

    avg_contamination = np.mean(df_hyperparam_from_csv["contamination"])

    avg_threshold = np.mean(df_hyperparam_from_csv["threshold"])

    param_dict = {
        "ml_model": "lof",
        "cell_index": selected_cell_label,
        "contamination": avg_contamination,
        "n_neighbors": avg_n_neighbors,
        "leaf_size": median_leaf_size,
        "metric": mode_metric,
        "threshold": avg_threshold,
    }

    print("Parameter dictionary:")
    pprint.pprint(param_dict)
    print("-" * 70)

    # --------------------------------------------------------------------
    selected_feature_cols = ("log_max_diff_dQ", "log_max_diff_dV")

    # -------------------------------------------------------------------
    # Run the model with average best trial parameters
    # (frozen from the training dataset)
    cfg = hp.MODEL_CONFIG["lof"]

    runner = ModelRunner(
        cell_label=selected_cell_label,
        df_input_features=df_features_per_cell,
        selected_feature_cols=selected_feature_cols,
    )

    Xdata = runner.create_model_x_input(robust_scale=ROBUST_SCALE)

    model = cfg.model_param(param_dict)
    print(model)
    model.fit(Xdata)

    # -------------------------------------------------------------------
    # Calibrate one decision threshold for the exported model on all
    # validation cells. The thresholds in the hyperparameter CSV were tuned
    # on per-cell models with a different probability scale, so their mean
    # does not fit this model.
    # Load each table once and split it by cell. Only the outlier label
    # per cycle is needed, so the labels are aggregated in DuckDB
    # instead of loading the full table (several GB) into memory.
    with duckdb.connect(db_filepath, read_only=True) as label_con:
        df_val_labels_all = label_con.execute(
            "SELECT cell_index, cycle_index, max(outlier) AS outlier "
            + "FROM df_train_dataset_sv GROUP BY cell_index, cycle_index"
        ).fetchdf()
    val_labels_by_cell = df_val_labels_all.groupby("cell_index")[
        ["cycle_index", "outlier"]
    ]

    with duckdb.connect(db_features_filepath, read_only=True) as feat_con:
        df_val_features_all = feat_con.execute(
            "SELECT * FROM df_train_features_sv"
        ).fetchdf()
    val_features_by_cell = df_val_features_all.groupby("cell_index")

    val_proba_list = []
    val_true_list = []
    for val_cell_label in unique_cell_index_train:
        df_val_cell = val_labels_by_cell.get_group(val_cell_label)

        df_val_features = val_features_by_cell.get_group(
            val_cell_label
        ).reset_index(drop=True)

        val_runner = ModelRunner(
            cell_label=val_cell_label,
            df_input_features=df_val_features,
            selected_feature_cols=selected_feature_cols,
        )

        Xdata_val = val_runner.create_model_x_input(
            robust_scale=ROBUST_SCALE, verbose=False
        )

        val_proba_list.append(model.predict_proba(Xdata_val)[:, cfg.proba_col])

        # A cycle is a true outlier if any of its rows is labelled 1
        true_outlier_per_cycle = df_val_cell.groupby("cycle_index")[
            "outlier"
        ].max()
        val_true_list.append(
            df_val_features["cycle_index"]
            .map(true_outlier_per_cycle)
            .fillna(0)
            .astype(int)
            .to_numpy()
        )

    calibrated_threshold, val_mean_mcc = modval.calibrate_threshold(
        proba_list=val_proba_list, y_true_list=val_true_list
    )

    param_dict["threshold"] = calibrated_threshold
    print(
        f"Calibrated threshold: {calibrated_threshold} "
        + f"(mean MCC on {len(val_proba_list)} validation cells: "
        + f"{val_mean_mcc:.4f})"
    )
    print("-" * 70)
    proba = model.predict_proba(Xdata)

    pred_outlier_indices, pred_outlier_score = (
        runner.pred_outlier_indices_from_proba(
            proba=proba,
            threshold=param_dict["threshold"],
            outlier_col=cfg.proba_col,
        )
    )

    # -------------------------------------------------------------------
    # Get df_outliers_pred
    df_outliers_pred = df_features_per_cell[
        df_features_per_cell["cycle_index"].isin(pred_outlier_indices)
    ].copy()

    df_outliers_pred["outlier_prob"] = pred_outlier_score

    # -------------------------------------------------------------------
    # Predict anomaly score map
    axplot = runner.predict_anomaly_score_map(
        selected_model=model,
        model_name="Local Outlier Factor (LOF)",
        xoutliers=runner.df_model_x.loc[
            df_outliers_pred.index, "log_max_diff_dQ"
        ],
        youtliers=runner.df_model_x.loc[
            df_outliers_pred.index, "log_max_diff_dV"
        ],
        pred_outliers_index=pred_outlier_indices,
        refit=True,
        threshold=param_dict["threshold"],
        square_grid=False,
        grid_offset_ratio=0.1,
    )

    axplot.set_xlabel(SCORE_MAP_XLABEL, fontsize=12)

    axplot.set_ylabel(SCORE_MAP_YLABEL, fontsize=12)

    output_fig_filename = "export_model_lof_" + selected_cell_label + ".png"

    fig_output_path = selected_cell_artifacts_dir.joinpath(output_fig_filename)

    plt.savefig(fig_output_path, dpi=600, bbox_inches="tight")

    plt.close()

    # -------------------------------------------------------------------
    # Model performance evaluation
    df_eval_outlier = modval.evaluate_pred_outliers(
        df_benchmark=df_selected_cell, outlier_cycle_index=pred_outlier_indices
    )

    # -------------------------------------------------------------------
    # Confusion Matrix
    axplot = modval.generate_confusion_matrix(
        y_true=df_eval_outlier["true_outlier"],
        y_pred=df_eval_outlier["pred_outlier"],
    )

    axplot.set_title("Local Outlier Factor (LOF)", fontsize=16)

    output_fig_filename = (
        "export_model_conf_matrix_lof_" + selected_cell_label + ".png"
    )

    fig_output_path = selected_cell_artifacts_dir.joinpath(output_fig_filename)

    plt.savefig(fig_output_path, dpi=600, bbox_inches="tight")

    plt.close()

    # -------------------------------------------------------------------
    # Evaluate model performance
    df_current_eval_metrics = modval.eval_model_performance(
        model_name="lof",
        selected_cell_label=selected_cell_label,
        df_eval_outliers=df_eval_outlier,
    )

    # -------------------------------------------------------------------
    # Export model performance metrics to CSV output
    hp.export_current_model_metrics(
        model_name="lof",
        selected_cell_label=selected_cell_label,
        df_current_eval_metrics=df_current_eval_metrics,
        export_csv_filepath=hyperparam_eval_metrics_filepath,
        if_exists="replace",
    )

    # Export model using average parameters trained on selected_cell_label
    # Save all exported models into one directory
    EXPORT_MODEL_DIR = SCRIPT_DIR.joinpath("exported_models_dir")
    if not os.path.exists(EXPORT_MODEL_DIR):
        os.mkdir(EXPORT_MODEL_DIR)

    export_model_filepath = EXPORT_MODEL_DIR.joinpath(
        f"lof_train_{selected_cell_label}.joblib"
    )
    dump(model, export_model_filepath)

    # Save the calibrated threshold next to the model for the test scripts
    calibrated_threshold_filepath = export_model_filepath.with_name(
        export_model_filepath.stem + "_threshold.csv"
    )
    pd.DataFrame(
        {
            "ml_model": [param_dict["ml_model"]],
            "cell_index": [selected_cell_label],
            "threshold": [calibrated_threshold],
            "val_mean_mcc": [val_mean_mcc],
            "n_val_cells": [len(val_proba_list)],
        }
    ).to_csv(calibrated_threshold_filepath, index=False)

    print(
        f"EXPORTED {export_model_filepath} TRAINED "
        + f"ON CELL {selected_cell_label}"
    )
    print("*" * 170)

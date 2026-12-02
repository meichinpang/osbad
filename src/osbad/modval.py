"""
Evaluation utilities for benchmarking anomaly detection models.

This module provides functions to compare predicted anomalous cycles
against ground-truth labels from a benchmarking dataset. It includes
utilities for aligning predictions with labels, visualizing results via
confusion matrices, and summarizing performance metrics.

Key features:
    - ``evaluate_pred_outliers``: Aligns predicted outlier indices with the
      benchmarking dataset and produces a DataFrame containing cycle-wise
      true and predicted outlier labels.
    - ``generate_confusion_matrix``: Generates a customized confusion
      matrix heatmap, highlighting correct predictions in palegreen and
      misclassifications in salmon.
    - ``eval_model_performance``: Computes and prints standard evaluation
      metrics (accuracy, precision, recall, F1-score, Matthews correlation
      coefficient) and returns them in a single-row DataFrame.
    - ``calibrate_threshold``: Selects one outlier-probability threshold
      that maximizes the mean Matthews correlation coefficient across
      several cells.
    - ``summarize_eval_metrics``: Aggregates per-cell evaluation metrics
      into a single row per model, reporting the mean and the standard
      deviation of each metric across the evaluated cells.
    - ``check_evaluated_cells``: Checks that every model was evaluated on
      exactly the expected cells before the metrics are compared.

    .. code-block:: python

        import osbad.modval as modval
"""
# Standard library
from typing import Union

# Third-party libraries
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)

# Custom osbad library
import osbad.plotstyle as bstyle


def evaluate_pred_outliers(
    df_benchmark: pd.DataFrame,
    outlier_cycle_index: np.ndarray) -> pd.DataFrame:
    """
    Evaluate the predicted outliers against the true outliers for each
    cycle in a new dataframe.

    Args:
        df_benchmark (pd.DataFrame): Benchmarking dataset of the selected
            cell.
        outlier_cycle_index (np.ndarray): Predicted outliers from
            statistical methods or ML models.

    Returns:
        pd.DataFrame: A dataframe with predicted outliers and true
        outliers from the benchmarking dataset for each cycle.

    Example:
        .. code-block::

            df_eval_outlier_sd_dV = modval.evaluate_pred_outliers(
                df_benchmark=df_selected_cell,
                outlier_cycle_index=std_outlier_dV_index)
    """
    # create a copy without the true labels
    df_pred_outliers = df_benchmark[
        ["cycle_index",
        "cell_index",
        "voltage",
        "discharge_capacity"]].copy()

    # Define the default label as zero
    df_pred_outliers["outlier_pred"] = 0

    # Conditional update the label based on predicted outlier_cycle_index
    outlier_conditions = [
        df_pred_outliers["cycle_index"].isin(outlier_cycle_index)]
    outlier_values = [1]
    df_pred_outliers["outlier_pred"] = np.select(
        outlier_conditions,
        outlier_values)

    unique_cycle_count = df_benchmark["cycle_index"].unique()

    true_outlier_cycle_label = []
    pred_outlier_cycle_label = []

    for cycle_count in unique_cycle_count:

        # Extract the outlier label per cycle from the
        # benchmarking dataset for true outliers
        df_cycle_true = df_benchmark[
            df_benchmark["cycle_index"] == cycle_count]
        if (df_cycle_true["outlier"] == 1).any():
            true_cycle_label = 1
            true_outlier_cycle_label.append(true_cycle_label)
        else:
            true_cycle_label = 0
            true_outlier_cycle_label.append(true_cycle_label)

        # Extract outlier label per cycle
        # For predicted outliers
        df_cycle_pred = df_pred_outliers[
            df_pred_outliers["cycle_index"] == cycle_count]
        if (df_cycle_pred["outlier_pred"] == 1).any():
            pred_cycle_label = 1
            pred_outlier_cycle_label.append(pred_cycle_label)
        else:
            pred_cycle_label = 0
            pred_outlier_cycle_label.append(pred_cycle_label)

    outlier_eval_dict = {
        "cycle_index": unique_cycle_count,
        "true_outlier": true_outlier_cycle_label,
        "pred_outlier": pred_outlier_cycle_label
    }

    df_eval_outlier = pd.DataFrame.from_dict(outlier_eval_dict)

    return df_eval_outlier


def generate_confusion_matrix(
    y_true: Union[pd.Series,np.ndarray],
    y_pred: Union[pd.Series,np.ndarray]) -> matplotlib.axes._axes.Axes:
    """
    Generate a custom confusion matrix for true and false predictions,
    where the color palegreen indicates true predictions, whereas the
    color salmon denotes false predictions.

    Args:
        y_true (pd.Series | np.ndarray): True outliers from the
            benchmarking dataset.
        y_pred (pd.Series | np.ndarray): Predicted outliers from the
            statistical methods or ML models.

    Returns:
        matplotlib.axes._axes.Axes: Matplotlib axes for additional
        external customization.

    Example:
        .. code-block::

            df_eval_outlier_sd_dV = modval.evaluate_pred_outliers(
                df_benchmark=df_selected_cell,
                outlier_cycle_index=std_outlier_dV_index)

            axplot = modval.generate_confusion_matrix(
                y_true=np.array(df_eval_outlier_sd_dV["true_outlier"]),
                y_pred=np.array(df_eval_outlier_sd_dV["pred_outlier"]))

            fig_title=(r"SD on $\\Delta V_\\mathrm{scaled,max,cyc}$")
            axplot.set_title(fig_title + "\\n", fontsize=16)

            plt.show()
    """

    # Ref:
    # https://medium.com/@dtuk81/confusion-matrix-visualization-fc31e3f30fea
    # https://stackoverflow.com/questions/73709628/labelling-both-percentages-and-absolute-values-on-the-cells-in-seaborn-heatmap-c


    import seaborn as sns

    conf_matrix = confusion_matrix(y_true, y_pred)

    bstyle.apply_style()

    fig, ax = plt.subplots(figsize=(6,4))
    sns.set(font_scale=0.8)

    group_names = ["True Neg", "False Pos", "False Neg", "True Pos"]
    group_counts = ["{0:0.0f}".format(value) for value in
        conf_matrix.flatten()]
    pct_symbol = bstyle.escape_text("%")
    group_pct = [str(np.round(value,2)) + pct_symbol for
        value in (conf_matrix.flatten()/np.sum(conf_matrix))*100]

    labels = [f"{v1}\n{v2}\n{v3}" for v1, v2, v3 in zip(
        group_names,
        group_counts,
        group_pct)]

    labels = np.asarray(labels, dtype=object).reshape(2,2)

    ax = sns.heatmap(
        np.eye(2),
        annot=labels,
        fmt='',
        cbar=False,
        annot_kws={"fontsize":12},
        cmap=sns.color_palette(["salmon", "palegreen"], as_cmap=True))

    ax.set_xlabel(r"Predicted anomalous cycle", labelpad=20, fontsize=14)
    ax.set_ylabel(r"True anomalous cycle", labelpad=20, fontsize=14)

    return ax

def eval_model_performance(
    model_name,
    selected_cell_label: str,
    df_eval_outliers: pd.DataFrame) -> pd.DataFrame:
    """
    Evaluate and summarize model performance metrics.

    This function computes model performance metrics (accuracy,
    precision, recall, F1-score, and Matthews correlation coefficient)
    using ground-truth and predicted outlier labels. It prints each
    metric to the console and returns the results as a one-row DataFrame
    for the specified model and cell.

    Args:
        model_name (str): Name of the machine learning model being
            evaluated.
        selected_cell_label (str): Identifier for the evaluated cell.
        df_eval_outliers (pd.DataFrame): DataFrame containing two columns:
            - ``true_outlier``: Ground-truth outlier labels.
            - ``pred_outlier``: Predicted outlier labels.

    Returns:
        pd.DataFrame: Single-row DataFrame with the evaluation metrics and
        metadata including ``ml_model`` and ``cell_index``.

    Example:
        .. code-block::

            df_current_eval_metrics = modval.eval_model_performance(
                model_name="iforest",
                selected_cell_label=selected_cell_label,
                df_eval_outliers=df_eval_outlier)

    .. note::

        - Both ``true_outlier`` and ``pred_outlier`` must be binary
          labels where ``0`` = inlier and ``1`` = outlier.
    """

    y_true=df_eval_outliers["true_outlier"]
    y_pred=df_eval_outliers["pred_outlier"]

    accuracy = accuracy_score(y_true, y_pred)
    print(f"Accuracy: {accuracy}")

    precision = precision_score(y_true, y_pred)
    print(f"Precision: {precision}")

    recall = recall_score(y_true, y_pred)
    print(f"Recall: {recall}")

    f1score = f1_score(y_true, y_pred)
    print(f"F1-score: {f1score}")

    mcc_score = matthews_corrcoef(y_true, y_pred)
    print(f"MCC-score: {mcc_score}")
    print("*"*100)

    eval_dict = {
        "ml_model": model_name,
        "cell_index": selected_cell_label,
        "accuracy": [accuracy],
        "precision": [precision],
        "recall": [recall],
        "f1_score": [f1score],
        "mcc_score": [mcc_score]
    }

    df_current_eval_metrics = pd.DataFrame.from_dict(eval_dict)

    return df_current_eval_metrics


def calibrate_threshold(
    proba_list: list[np.ndarray],
    y_true_list: list[np.ndarray],
    candidate_thresholds: np.ndarray | None = None,
) -> tuple[float, float]:
    """
    Select one outlier-probability threshold for several cells.

    For each candidate threshold, a cycle is predicted as outlier if its
    outlier probability is greater than or equal to the threshold. The MCC
    is computed per cell and averaged over the cells; the threshold with
    the highest mean MCC is returned. If several thresholds reach the
    highest mean MCC, the middle one of the tied thresholds is returned,
    so the threshold does not sit at the edge of the optimal range.

    Args:
        proba_list (list[np.ndarray]): Outlier probabilities per cell, one
            1D array per cell.
        y_true_list (list[np.ndarray]): True binary outlier labels per
            cell (``1`` = outlier), aligned with ``proba_list``.
        candidate_thresholds (np.ndarray | None, optional): Thresholds to
            evaluate. Defaults to None, which uses 1001 linearly spaced
            values in [0, 1] plus 401 log-spaced values in [1e-4, 1], so
            that small thresholds are resolved as well.

    Returns:
        tuple[float, float]: The selected threshold and the mean MCC
        across the cells at this threshold.

    Raises:
        ValueError: If no cells are given or the lengths of the inputs do
            not match.

    Example:
        .. code-block::

            calibrated_threshold, val_mean_mcc = modval.calibrate_threshold(
                proba_list=val_proba_list,
                y_true_list=val_true_list)

    .. note::

        The MCC is set to ``0`` where it is undefined (zero denominator),
        as in ``sklearn.metrics.matthews_corrcoef``.
    """
    if len(proba_list) == 0 or len(proba_list) != len(y_true_list):
        raise ValueError(
            "proba_list and y_true_list must be non-empty and have the "
            "same number of cells.")

    if candidate_thresholds is None:
        candidate_thresholds = np.concatenate([
            np.linspace(0, 1, 1001),
            np.geomspace(1e-4, 1, 401)])
    thresholds = np.unique(np.asarray(candidate_thresholds, dtype=float))

    mcc_sum = np.zeros(len(thresholds))
    for proba, y_true in zip(proba_list, y_true_list):
        proba = np.asarray(proba, dtype=float)
        y_true = np.asarray(y_true).astype(bool)
        if proba.shape != y_true.shape:
            raise ValueError(
                "Each probability array must have the same shape as its "
                "label array.")

        # Confusion matrix for all thresholds at once:
        # rows = thresholds, columns = cycles
        y_pred = proba[np.newaxis, :] >= thresholds[:, np.newaxis]
        tp = (y_pred & y_true).sum(axis=1).astype(float)
        fp = y_pred.sum(axis=1) - tp
        fn = y_true.sum() - tp
        tn = len(y_true) - tp - fp - fn

        denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        with np.errstate(divide="ignore", invalid="ignore"):
            mcc = np.where(
                denominator > 0,
                (tp * tn - fp * fn) / denominator,
                0.0)
        mcc_sum += mcc

    mean_mcc = mcc_sum / len(proba_list)
    best_mean_mcc = mean_mcc.max()
    tied_thresholds = thresholds[
        np.isclose(mean_mcc, best_mean_mcc, rtol=0, atol=1e-12)]
    selected_threshold = tied_thresholds[len(tied_thresholds) // 2]

    return float(selected_threshold), float(best_mean_mcc)


def summarize_eval_metrics(
    df_eval_metrics: pd.DataFrame,
    ddof: int = 1,
    drop_duplicate_cells: bool = True) -> pd.DataFrame:
    """
    Summarize per-cell evaluation metrics across all evaluated cells.

    This function aggregates the per-cell output of
    :func:`eval_model_performance` into a single row per model,
    reporting both the mean and the standard deviation of each metric
    across the evaluated cells. The standard deviation describes how
    consistently a model performs from cell to cell, which a mean value
    alone does not convey.

    Args:
        df_eval_metrics (pd.DataFrame): Per-cell evaluation metrics
            containing the columns ``ml_model``, ``cell_index``,
            ``accuracy``, ``precision``, ``recall``, ``f1_score`` and
            ``mcc_score``.
        ddof (int): Delta degrees of freedom used for the standard
            deviation. Defaults to ``1`` (sample standard deviation),
            since the evaluated cells are a sample of all available
            cells.
        drop_duplicate_cells (bool): If ``True``, keep only the first
            record for each ``ml_model`` and ``cell_index`` pair before
            aggregating. Defaults to ``True``.

    Returns:
        pd.DataFrame: One row per model containing ``ml_model``,
        ``n_cells`` and an ``avg_<metric>`` and ``std_<metric>`` column
        for each evaluated metric.

    Raises:
        KeyError: If any of the required columns is missing from
            ``df_eval_metrics``.

    Example:
        .. code-block::

            df_eval_metrics_test = pd.read_csv(TEST_DATASET_METRICS_PATH)

            df_compare_metrics_test = modval.summarize_eval_metrics(
                df_eval_metrics=df_eval_metrics_test)

    .. note::

        - Models are returned in order of first appearance rather than
          in alphabetical order, so that the row order follows the
          evaluation pipeline and stays aligned with the axis labels
          used in the comparison plots.
        - A model evaluated on a single cell yields a standard
          deviation of ``NaN`` when ``ddof=1``, because the spread
          across cells is undefined for a single observation.
    """

    metric_columns = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "mcc_score"]

    required_columns = ["ml_model", "cell_index"] + metric_columns

    missing_columns = [
        column for column in required_columns
        if column not in df_eval_metrics.columns]

    if missing_columns:
        raise KeyError(
            "Missing required columns in df_eval_metrics: "
            f"{missing_columns}")

    if drop_duplicate_cells:
        df_eval_metrics = df_eval_metrics.drop_duplicates(
            subset=["ml_model", "cell_index"],
            keep="first")

    # sort=False keeps the models in order of first appearance, so that
    # the summary rows stay aligned with the axis labels of the
    # comparison plots.
    grouped_by_model = df_eval_metrics.groupby("ml_model", sort=False)

    summary_dict = {"n_cells": grouped_by_model["cell_index"].nunique()}

    for metric in metric_columns:
        summary_dict[f"avg_{metric}"] = grouped_by_model[metric].mean()
        summary_dict[f"std_{metric}"] = grouped_by_model[metric].std(
            ddof=ddof)

    df_summary_metrics = pd.DataFrame(summary_dict).reset_index()

    return df_summary_metrics


def check_evaluated_cells(
    df_eval_metrics: pd.DataFrame,
    expected_cells: list,
    expected_models: Union[list, None] = None) -> None:
    """
    Check that every model was evaluated on exactly the expected cells.

    Use this check before summarizing or plotting per-cell metrics, so
    that a missing or extra cell does not silently change the averages
    of a model.

    Args:
        df_eval_metrics (pd.DataFrame): Per-cell evaluation metrics
            containing the columns ``ml_model`` and ``cell_index``.
        expected_cells (list): Cell labels that each model must have
            been evaluated on.
        expected_models (list, optional): Model names that must be
            present in ``df_eval_metrics``. If ``None``, only the models
            found in ``df_eval_metrics`` are checked. Defaults to
            ``None``.

    Raises:
        KeyError: If ``ml_model`` or ``cell_index`` is missing from
            ``df_eval_metrics``.
        ValueError: If a model is missing, or if any model has missing
            or unexpected cells. The message lists every problem found.

    Example:
        .. code-block::

            modval.check_evaluated_cells(
                df_eval_metrics=df_eval_metrics_test,
                expected_cells=unique_cell_index_test,
                expected_models=list(MODEL_LABELS))

    .. note::

        Duplicate rows of the same ``ml_model`` and ``cell_index`` are
        not reported, because :func:`summarize_eval_metrics` drops them
        by default.
    """
    missing_columns = [
        column for column in ["ml_model", "cell_index"]
        if column not in df_eval_metrics.columns]

    if missing_columns:
        raise KeyError(
            "Missing required columns in df_eval_metrics: "
            f"{missing_columns}")

    expected_cell_set = set(expected_cells)
    found_models = list(df_eval_metrics["ml_model"].unique())

    problems = []

    if expected_models is not None:
        missing_models = [
            model for model in expected_models
            if model not in found_models]
        if missing_models:
            problems.append(f"missing models: {missing_models}")

    for model in found_models:
        evaluated_cells = set(
            df_eval_metrics.loc[
                df_eval_metrics["ml_model"] == model, "cell_index"])

        missing_cells = sorted(expected_cell_set - evaluated_cells)
        extra_cells = sorted(evaluated_cells - expected_cell_set)

        if missing_cells:
            problems.append(f"{model} has missing cells: {missing_cells}")
        if extra_cells:
            problems.append(
                f"{model} has unexpected cells: {extra_cells}")

    if problems:
        raise ValueError(
            "Evaluated cells do not match the expected cells:\n- "
            + "\n- ".join(problems))

    n_cells = len(expected_cell_set)
    print(
        f"All {len(found_models)} models evaluated on the {n_cells} "
        f"expected {'cell' if n_cells == 1 else 'cells'}.")

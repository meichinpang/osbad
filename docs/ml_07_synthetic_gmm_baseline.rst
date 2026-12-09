Example (7): Baseline Gaussian Mixture Model (GMM) without Hyperparameter Tuning (Synthetic Dataset)
=====================================================================================================

Prerequisites
---------------

* Python 3.12 (recommended)
* Files on disk:

  * ``machine_learning/baseline_models/synthetic_outliers/multivariate_dataset.csv``
    (the pre-generated synthetic multivariate dataset)

* (Optional) LaTeX installation if you want Matplotlib to render text with
  LaTeX:

  * A TeX distribution (e.g., TeX Live/MacTeX/MiKTeX), dvipng, and fonts
    like cm-super.
  * Figure styling is handled by ``osbad.plotstyle``. By default
    (``use_latex_for_fig: auto`` in ``plotstyle.yaml``), LaTeX is used when it is
    installed and the code is not running on Databricks; otherwise figures
    fall back to Matplotlib's built-in mathtext renderer, so no change is
    needed. Set ``use_latex_for_fig`` to ``true`` or ``false`` to force a mode, or
    call ``bstyle.apply_style(use_latex=False)`` in a notebook.

Before running the example in the ``machine_learning/baseline_models``
section, please evaluate whether the global directory path specified in
``src/osbad/config.py`` needs to be updated:

.. code-block:: python

    # Modify this global directory path if needed
    PIPELINE_OUTPUT_DIR = Path.cwd().joinpath("artifacts_output_dir")

This example illustrates how **osbad** generalizes beyond the Severson and
Tohoku battery datasets. The synthetic multivariate dataset is deliberately
decoupled from any specific battery chemistry or application. Because the
Gaussian Mixture Model (GMM) operates on generic feature vectors, the same
workflow can be applied to entirely new domains, materials, and
applications without modification.

The following example of running a baseline GMM model (without hyperparameter
tuning) is also provided as a notebook in
``machine_learning/baseline_models/synthetic_outliers/ml_03_gmm_baseline_synthetic.ipynb``.

Step-1: Load libraries
---------------------------

Import the libraries into your local development environment, including the
``osbad`` library for benchmarking anomaly detection.

* ``Path`` is used for robust, cross-platform file paths.
* ``pprint`` pretty-prints data structures for readable diagnostics.
* ``pandas`` and ``numpy`` handle the tabular dataset and array operations.
* ``bconf``: project config utilities (e.g., where to write artifacts).
* ``ModelRunner``, ``hp``, ``modval``, ``bstyle``: modeling,
  hyperparameters, model validation, and figure style helpers for the
  benchmarking study.

.. code-block:: python

    import pprint

    # Standard library
    from pathlib import Path

    # Third-party libraries
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    # Custom osbad library for anomaly detection
    import osbad.config as bconf
    import osbad.hyperparam as hp
    import osbad.modval as modval
    import osbad.plotstyle as bstyle
    from osbad.model import ModelRunner

    # Apply the shared figure style: LaTeX if available, otherwise mathtext
    bstyle.apply_style()

Step-2: Load the Synthetic Multivariate Dataset
--------------------------------------------------

* Define a label for the synthetic dataset. It is used to organize the
  figure output and to tag the evaluation metrics.

.. code-block:: python

    # Label used to organize the figure output for this synthetic dataset
    dataset_label = "synthetic_multivariate"

    # Create a subfolder to store fig output
    dataset_artifacts_dir = bconf.artifacts_output_dir(dataset_label)

* Read the pre-generated 2D dataset from ``multivariate_dataset.csv``. It
  contains 207 samples with an ``index``, ``feature_1``, and ``feature_2``
  column.
* Because the CSV does not store the labels, the ground-truth outliers are
  recovered by matching the known injected outlier coordinates against the
  loaded rows. Their ``index`` values (``true_outlier_index``) then serve as
  the ground-truth labels for evaluating the GMM detector.

.. code-block:: python

    # Load the pre-generated synthetic dataset
    df_multivariate = pd.read_csv("multivariate_dataset.csv")

    # The known outlier coordinates injected when the dataset was created
    injected_outliers = np.array(
        [
            [10, 12],
            [90, 88],
            [5, 95],
            [95, 8],
            [15, 90],
            [88, 15],
            [100, 100],
        ]
    )

    # Recover the ground-truth outlier index by matching injected coordinates
    features = df_multivariate[["feature_1", "feature_2"]].to_numpy()
    is_outlier_mask = np.any(
        np.all(features[:, None, :] == injected_outliers[None, :, :], axis=2),
        axis=1,
    )

    true_outlier_index = df_multivariate.loc[is_outlier_mask, "index"].to_numpy()

    print(f"Number of samples: {df_multivariate.shape[0]}")
    print(f"Number of injected outliers: {true_outlier_index.size}")
    print(f"Injected outlier index: {true_outlier_index.tolist()}")
    df_multivariate.describe()

Step-3: Plot the Synthetic Dataset
-------------------------------------

* Visualize the compact inlier cluster (tomato) together with the injected
  multivariate outliers (crimson crosses) scattered around the edges of the
  feature space. Since the injected outliers are known in advance, they serve
  as the ground truth for benchmarking.

.. code-block:: python

    # Plot the multivariate dataset, highlighting the injected outliers
    is_outlier = df_multivariate["index"].isin(true_outlier_index)

    # Reset any global style changes (e.g. from seaborn) before plotting
    bstyle.apply_style()

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(
        df_multivariate.loc[~is_outlier, "feature_1"],
        df_multivariate.loc[~is_outlier, "feature_2"],
        color="tomato",
        label="Inliers",
        alpha=0.7,
    )
    ax.scatter(
        df_multivariate.loc[is_outlier, "feature_1"],
        df_multivariate.loc[is_outlier, "feature_2"],
        color="crimson",
        label="Outliers",
        marker="X",
        s=80,
    )

    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.set_title("Simulated Multivariate Dataset with Outliers")
    ax.legend()
    plt.tight_layout()

    output_fig_filename = "synthetic_data_with_labels_" + dataset_label + ".png"

    fig_output_path = dataset_artifacts_dir.joinpath(output_fig_filename)

    plt.savefig(fig_output_path, dpi=600, bbox_inches="tight")

    plt.show()

.. image:: docs_figure/synthetic_multivariate_dataset.png
   :height: 450px
   :width: 600 px
   :alt: Synthetic multivariate dataset with injected outliers
   :align: center

Step-4: Baseline GMM (without hyperparameter tuning)
------------------------------------------------------

The GMM outlier detector fits a mixture of Gaussians to the data and scores
each sample by its likelihood under the fitted density: points that fall in
low-density regions receive higher anomaly scores. Here the two synthetic
features are used directly as model inputs through the OSBAD ``ModelRunner``.

* Create a ``ModelRunner`` instance with the selected features
  (``feature_1``, ``feature_2``) and the ``dataset_label`` defined in
  Step-2.
* Build the training input matrix ``Xdata``
  (shape: n_samples × n_features).
* Instantiate the baseline GMM model using
  ``cfg.baseline_model_param()`` (default hyperparameters, no tuning).
* Fit the model, compute probabilistic outlier scores, and extract the
  predicted outlier indices using a threshold of ``0.7``.

.. code-block:: python

    # Use both synthetic features as model inputs
    selected_feature_cols = ("feature_1", "feature_2")

    # Instantiate ModelRunner with selected features and label
    runner = ModelRunner(
        cell_label=dataset_label,
        df_input_features=df_multivariate,
        selected_feature_cols=selected_feature_cols,
    )

    # create Xdata array
    Xdata = runner.create_model_x_input()

    # Extract the model configuration for GMM
    cfg = hp.MODEL_CONFIG["gmm"]

    # create model instance without hyperparameter tuning
    model = cfg.baseline_model_param()
    model.fit(Xdata)

    # Predict probabilistic outlier score
    proba = model.predict_proba(Xdata)

    # Get predicted outlier index and score from
    # the probabilistic outlier score
    pred_outlier_indices, pred_outlier_score = (
        runner.pred_outlier_indices_from_proba(
            proba=proba, threshold=0.7, outlier_col=cfg.proba_col
        )
    )

    print("Predicted outlier index:")
    print(pred_outlier_indices)
    print("-" * 70)
    print("Predicted corresponding outlier score:")
    print(pred_outlier_score)

To inspect the default hyperparameters of the baseline model:

.. code-block:: python

    # Access the default hyperparameters without tuning
    baseline_model_param = model.get_params()
    pprint.pp(baseline_model_param)

Step-5: Predict Probabilistic Anomaly Score Map
--------------------------------------------------

* ``pred_outlier_indices`` is a list of sample indices predicted as anomalous
  by the baseline GMM model. Using ``.isin()``, the dataframe is filtered to
  keep only samples identified as anomalies.
* A new column, ``outlier_prob``, is added to store the outlier probability
  computed by the model, making it easy to track how confidently the
  algorithm flags each sample.
* ``runner.predict_anomaly_score_map`` generates a 2D contour map of anomaly
  scores (outlier probability).

.. code-block:: python

    # Filter the samples based on predicted outlier indices
    df_outliers_pred = df_multivariate[
        df_multivariate["index"].isin(pred_outlier_indices)
    ].copy()

    df_outliers_pred["outlier_prob"] = pred_outlier_score

    # Plot the anomaly score map
    axplot = runner.predict_anomaly_score_map(
        selected_model=model,
        model_name="Gaussian Mixture Models (GMM)",
        xoutliers=runner.df_model_x.loc[df_outliers_pred.index, "feature_1"],
        youtliers=runner.df_model_x.loc[df_outliers_pred.index, "feature_2"],
        pred_outliers_index=pred_outlier_indices,
        refit=True,
        threshold=0.7,
        annotation_label="Predicted anomalies",
        square_grid=False,
        grid_offset_ratio=0.1,
    )

    axplot.set_xlabel(r"Feature 1", fontsize=12)

    axplot.set_ylabel(r"Feature 2", fontsize=12)

    output_fig_filename = "anomaly_score_map_gmm_" + dataset_label + ".png"

    fig_output_path = dataset_artifacts_dir.joinpath(output_fig_filename)

    plt.savefig(fig_output_path, dpi=600, bbox_inches="tight")

    plt.show()

.. image:: docs_figure/ml_07_synthetic_gmm_baseline/anomaly_score_map_gmm_synthetic_multivariate.png
   :height: 420px
   :width: 600 px
   :alt: GMM anomaly score map from ``synthetic_multivariate``
   :align: center

The figure shows the anomaly score map produced by the baseline GMM model:

* **Background Heatmap**:

  * Red regions: high anomaly probability (more likely to contain outliers).
  * Blue/white regions: low anomaly probability (normal samples).

* **Dashed Black Contour**:

  * Represents the decision boundary defined by the GMM threshold. Points
    outside are considered anomalies.

* **Black Dots**:

  * Represent the majority of normal samples (inlier data).

* **Yellow Stars with Labels**:

  * Mark the detected anomalous samples. Their positions in the 2D feature
    space highlight where they deviate from the compact inlier cluster.

* **Colorbar (right)**:

  * Quantifies anomaly probability (0 = normal, 1 = highly anomalous).

Histogram of the anomaly score
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    outlier_score = model.decision_function(Xdata)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(outlier_score, color="skyblue", edgecolor="black", bins=25)

    ax.set_xlabel("Predicted anomaly score", fontsize=12)

    ax.grid(color="grey", linestyle="-", linewidth=0.25, alpha=0.7)

    plt.show()

To access the threshold computed by the baseline model:

.. code-block:: python

    # threshold without hyperparameter tuning
    model.threshold_

Step-6: Model Performance Evaluation
-----------------------------------------

* ``modval.evaluate_pred_outliers`` is tailored to the cycle-based battery
  datasets, so it is not used here. Instead, the per-sample evaluation
  dataframe is assembled directly, keyed by the sample ``index`` and holding
  the ``true_outlier`` and ``pred_outlier`` columns expected by
  ``modval.eval_model_performance``.

  * ``true_outlier_index`` holds the ground-truth injected outlier indices.
  * ``pred_outlier_indices`` is the list of sample indices flagged by the
    model.

.. code-block:: python

    # Compare predicted outliers against the true injected outliers
    df_eval_outlier = pd.DataFrame(
        {
            "index": df_multivariate["index"],
            "true_outlier": df_multivariate["index"]
            .isin(true_outlier_index)
            .astype(int),
            "pred_outlier": df_multivariate["index"]
            .isin(pred_outlier_indices)
            .astype(int),
        }
    )
    df_eval_outlier

Confusion matrix
^^^^^^^^^^^^^^^^^^

* The confusion matrix aggregates counts of:

  * ``True Negative (TN)``: predicted 0, truth 0.
  * ``False Positive (FP)``: predicted 1, truth 0.
  * ``False Negative (FN)``: predicted 0, truth 1.
  * ``True Positive (TP)``: predicted 1, truth 1.

.. code-block:: python

    axplot = modval.generate_confusion_matrix(
        y_true=df_eval_outlier["true_outlier"],
        y_pred=df_eval_outlier["pred_outlier"],
    )

    # Replace the default axis labels with generic sample labels
    axplot.set_xlabel("Predicted Label", fontsize=12)
    axplot.set_ylabel("True Label", fontsize=12)

    axplot.set_title("Gaussian Mixture Models (GMM)", fontsize=16)

    output_fig_filename = "conf_matrix_gmm_" + dataset_label + ".png"

    fig_output_path = dataset_artifacts_dir.joinpath(output_fig_filename)

    plt.savefig(fig_output_path, dpi=600, bbox_inches="tight")

    plt.show()

.. image:: docs_figure/ml_07_synthetic_gmm_baseline/conf_matrix_gmm_synthetic_multivariate.png
   :height: 480px
   :width: 600 px
   :alt: GMM confusion matrix from ``synthetic_multivariate``
   :align: center

Evaluation metrics
^^^^^^^^^^^^^^^^^^^^

In this study, five different metrics are used to evaluate model performance:

* **Accuracy**: :math:`\frac{\textrm{TP} + \textrm{TN}}{\textrm{Total prediction}}`
* **Precision**: :math:`\frac{\textrm{TP}}{\textrm{TP + FP}}`
* **Recall**: :math:`\frac{\textrm{TP}}{\textrm{TP + FN}}`
* **F1-score**: :math:`\frac{2(\textrm{Precision}\times \textrm{Recall})}{\textrm{Precision} + \textrm{Recall}}`
* **MCC**: :math:`\frac{TP \times TN - FP \times FN}{\sqrt{(TP + FP)(TP + FN)(TN + FP)(TN+FN)}}`

.. code-block:: python

    df_current_eval_metrics = modval.eval_model_performance(
        model_name="gmm",
        selected_cell_label=dataset_label,
        df_eval_outliers=df_eval_outlier,
    )

    df_current_eval_metrics

Step-7: Export Evaluation Metrics
------------------------------------

* Export the evaluation metrics to a CSV file for record-keeping and
  comparison across models.

.. code-block:: python

    # Export current metrics to CSV
    metrics_eval_filepath = Path.cwd().joinpath("eval_metrics_no_hp_synthetic.csv")

    hp.export_current_model_metrics(
        model_name="gmm",
        selected_cell_label=dataset_label,
        df_current_eval_metrics=df_current_eval_metrics,
        export_csv_filepath=metrics_eval_filepath,
        if_exists="replace",
    )

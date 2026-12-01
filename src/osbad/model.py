"""
Utilities for anomaly detection benchmarking on battery cell data.

This module provides the :class:`ModelRunner` class to orchestrate data
preparation, prediction, evaluation, and visualization for a single cell.
It supports several PyOD models via the :data:`PyODModelType` type alias
and produces publication-ready figures saved per cell in an artifacts
directory.

Key features:
    - ``create_model_x_input``: Extracts selected feature columns from the
      input DataFrame, optionally robust-scales them per cell (median and
      flexible MAD), and stores them as ``self.Xdata``.
    - ``pred_outlier_indices_from_proba``: Identifies indices of predicted
      outliers based on probability outputs and a decision threshold.
    - ``evaluate_indices``: Compares predicted outliers against benchmark
      labels and computes recall and precision scores.
    - ``create_2d_mesh_grid``: Builds a 2D mesh grid from the first two
      features of ``self.Xdata`` for plotting decision surfaces.
    - ``predict_anomaly_score_map``: Fits a PyOD model, visualizes anomaly
      probabilities with a decision boundary, highlights predicted outliers,
      and returns the resulting figure axes.

.. code-block::

    from osbad.model import ModelRunner
"""
# Standard library
import contextlib
import io
import logging
import os
import pathlib
import sys
from typing import Any, Callable, Dict, List, Literal, Tuple, Union

# Third-party libraries
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.text as mpl_text
import matplotlib.transforms as mpl_transforms
import numpy as np
from matplotlib import cm
import pyod
from pyod.models.auto_encoder import AutoEncoder
from pyod.models.gmm import GMM
from pyod.models.iforest import IForest
from pyod.models.knn import KNN
from pyod.models.lof import LOF
from pyod.models.pca import PCA
from sklearn.metrics import precision_score, recall_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Custom osbad library for anomaly detection
import osbad.config as bconf
import osbad.modval as modval
import osbad.plotstyle as bstyle
import osbad.stats as bstats
from osbad.config import CustomFormatter

SELECTED_FEATURE_COLS = ("log_max_diff_dQ", "log_max_diff_dV")

# Fixed MAD factor (Gaussian) for the robust scaling of the model features.
# The flexible MAD factor is estimated from the mean and std, which the
# outliers inflate, so it is not used for the model input.
ROBUST_SCALE_MAD_FACTOR = 1.4826

# Type alias for supported anomaly detection models ---------------------
PyODModelType = Union[
    pyod.models.iforest.IForest,
    pyod.models.knn.KNN,
    pyod.models.gmm.GMM,
    pyod.models.lof.LOF,
    pyod.models.pca.PCA,
    pyod.models.auto_encoder.AutoEncoder]
"""
Type alias for supported PyOD anomaly detection models.

This alias groups together the most commonly used PyOD estimators for
outlier detection. It allows functions and methods to accept any of
these model types without explicitly listing each one in the type
annotations.

Models included:
    - IForest (Isolation Forest)
    - KNN (k-Nearest Neighbors)
    - GMM (Gaussian Mixture Model)
    - LOF (Local Outlier Factor)
    - PCA (Principal Component Analysis for outliers)
    - AutoEncoder (Neural-network-based autoencoder for anomalies)

"""
class ModelRunner:
    def __init__(
        self,
        cell_label: str,
        df_input_features: pd.DataFrame,
        selected_feature_cols: Union[Tuple, List]):
        """
        Run anomaly-detection workflows for a single battery cell.

        This class organizes data preparation, model execution, evaluation,
        and figure export for a selected cell. It manages an artifacts
        directory per cell where generated plots are saved.

        Args:
            cell_label (str): Label identifying the evaluated cell.
            df_input_features (pd.DataFrame): Input feature dataset containing
                per-cycle metrics for the cell. Must include the columns
                required by ``SELECTED_FEATURE_COLS``.
            selected_feature_cols (Union[Tuple, List]): Names of columns used
                as model inputs.

        .. note::

            The input dataset is expected to contain the following feature
            columns:
                - max_diff_dQ
                - log_max_diff_dQ
                - cycle_index
                - max_diff_dV
                - log_max_diff_dV
                - cell_index

        """
        self._selected_cell_label = cell_label
        self.df_input_features = df_input_features
        self.selected_features = selected_feature_cols

        # create a new folder for each evaluated cell
        # store all figures output for each evaluated
        # cell into its corresponding folder
        self._selected_cell_artifacts = bconf.PIPELINE_OUTPUT_DIR.joinpath(
            self._selected_cell_label)
        if not os.path.exists(self._selected_cell_artifacts):
            os.mkdir(self._selected_cell_artifacts)

    def create_model_x_input(
        self,
        robust_scale: bool = False,
        verbose: bool = True):
        """
        Extract selected feature columns as a NumPy array.

        This method selects the feature columns specified in
        ``self.selected_features`` from the input DataFrame
        ``self.df_input_features``. The values are converted into a NumPy
        array and stored in ``self.Xdata`` for downstream model training and
        visualization. The same values are kept as a DataFrame in
        ``self.df_model_x`` (index and columns of the input features), e.g.
        to place predicted outliers on the anomaly score map.

        With ``robust_scale=True`` every feature column is scaled per cell
        with ``osbad.stats.calculate_robust_score``, i.e.
        ``(x - median) / (mad_factor * MAD)`` with the fixed
        ``mad_factor = ROBUST_SCALE_MAD_FACTOR`` (1.4826, Gaussian). A few
        extreme cycles then do not stretch the feature scale, and the normal
        cycles of different cells share a common centre.

        Args:
            robust_scale (bool, optional): Scale each feature with its
                median and scaled MAD. Defaults to False (raw features).
            verbose (bool, optional): Print the median and MAD statistics of
                each feature when scaling. Defaults to True.

        Returns:
            np.ndarray: Array of shape (n_samples, n_features) containing the
            selected (and optionally robust-scaled) feature values.

        .. code-block::

            selected_feature_cols = (
                "log_max_diff_dQ",
                "log_max_diff_dV")

            runner = ModelRunner(
                cell_label=selected_cell_label,
                df_input_features=df_features_per_cell,
                selected_feature_cols=selected_feature_cols
            )

            Xdata = runner.create_model_x_input(robust_scale=True)
        """
        df_features = self.df_input_features.loc[:, self.selected_features]

        if robust_scale:
            with contextlib.redirect_stdout(
                    sys.stdout if verbose else io.StringIO()):
                df_features = df_features.apply(
                    lambda feature: bstats.calculate_robust_score(
                        feature, mad_factor=ROBUST_SCALE_MAD_FACTOR))

        self.df_model_x = df_features.astype(float)
        self.Xdata = self.df_model_x.to_numpy()

        return self.Xdata

    def pred_outlier_indices_from_proba(
        self,
        proba: np.ndarray,
        threshold: float,
        outlier_col: int = 1) -> np.ndarray:
        """
        Identify outlier sample indices from probability predictions.

        In PyOD, probability output has shape (n_samples, 2), where:

        - column 0 = inlier probability
        - column 1 = outlier probability

        This function selects all indices where the outlier probability is
        greater than or equal to the given threshold.

        Args:
            proba (np.ndarray):
                Array of shape (n_samples, 2) with predicted probabilities.
            threshold (float):
                Probability threshold above which a sample is flagged
                as outlier.
            outlier_col (int, optional):
                Column index for outlier probability. Defaults to 1.

        Returns:
            Tuple[np.ndarray, np.ndarray]:
                - pred_outlier_indices: Array of indices for samples
                  classified as outliers.
                - pred_outlier_score: Outlier probability scores for the
                  samples classified as outliers.
        """
        outlier_prob = proba[:, outlier_col]

        # outliers indices that are non-zero in the flattened version
        # example output anomalous cycle = array([  0,  40, 147, 148])
        pred_outlier_indices = np.flatnonzero(outlier_prob >= threshold)

        # probability outlier score
        # example output score = array(
        #   [0.9366292 , 0.97598594, 0.99033612, 1.  ])
        pred_outlier_score = outlier_prob[pred_outlier_indices]

        return (pred_outlier_indices, pred_outlier_score)

    def evaluate_indices(
        self,
        df_benchmark_dataset: pd.DataFrame,
        pred_indices: np.ndarray) -> Tuple[float, float]:
        """
        Evaluate predicted outlier indices against benchmark labels.

        Uses ``modval.evaluate_pred_outliers`` to align predicted outlier
        indices with the benchmark dataset. The resulting DataFrame is
        expected to contain the columns ``true_outlier`` and
        ``pred_outlier``. Recall and precision are then computed from
        these columns.

        Args:
            df_benchmark_dataset (pd.DataFrame):
                Benchmark dataset containing ground-truth outlier labels.
            pred_indices (np.ndarray):
                Indices of predicted outliers from the model.

        Returns:
            Tuple[float, float]:
                - recall: Fraction of true outliers correctly identified.
                - precision: Fraction of predicted outliers that are true.

        .. note::

            Both recall and precision use ``zero_division=0``. This means
            that if there is a zero division, for example when the denominator
            is zero (TP + FP = 0 for precision) or (TP + FN = 0 for recall),
            the calculated ``recall_score`` or ``precision_score``
            will be zero.
        """
        # Expect modval.evaluate_pred_outliers to return columns
        # 'true_outlier', 'pred_outlier'
        df_eval = modval.evaluate_pred_outliers(
            df_benchmark=df_benchmark_dataset,
            outlier_cycle_index=pred_indices
        )
        y_true = df_eval["true_outlier"].to_numpy()
        y_pred = df_eval["pred_outlier"].to_numpy()

        recall = recall_score(y_true, y_pred, zero_division=0)
        precision = precision_score(y_true, y_pred, zero_division=0)
        return recall, precision

    def proxy_evaluate_indices(
        self,
        pred_indices: np.ndarray,
        cycle_idx: np.ndarray,
        features: np.ndarray) -> Tuple[float, float]:
        """
        Evaluates the quality of predicted outlier indices using a proxy
        regression-based approach and calculates proxy evaluation metrics
        like, regression loss score and inlier count score by fitting a
        linear regression model on the predicted inlier data.

        Args:
            pred_indices (np.ndarray):
                Indices of predicted outliers from the model.
            cycle_idx (np.ndarray):
                All predictor cycle indices or cycle numbers for proxy
                regression model obtained from model input Xdata if
                'cycle_index' is one of the features selected to be
                extracted from ``self.df_input_features``.
            features: (np.ndarray):
                All target features like voltage feature or capacity
                discharge feature obtained from model input Xdata, apart
                from the predictor 'cycle_index' feature.

        Returns:
            Tuple[float, float]: A tuple containing loss_score and
            inlier_score.


        .. note::

            - loss_score: Normalized MSE regression loss for predicted
              inliers. A lower value (closer to 0) indicates that the
              outlier detection model performed well in excluding true
              positives (points that were indeed outliers. A value closer
              to 1 implies model was unable to remove true positives.

            - inlier_score: Normalized inlier count score. It represents
              the proportion of data points retained after excluding
              predicted outliers. A higher value (closer to 1) means
              fewer points were removed, while a lower value indicates
              more aggressive outlier removal.
        """
        features_in = np.delete(features, pred_indices, axis=0)
        cycle_idx_in = np.delete(cycle_idx, pred_indices, axis=0)

        #fit linear regression
        rgr = LinearRegression()
        rgr.fit(cycle_idx_in, features_in)

        # predict
        features_pred = rgr.predict(cycle_idx)
        features_in_pred = rgr.predict(cycle_idx_in)

        # calculate MSE loss
        max_loss = mean_squared_error(features, features_pred)
        in_loss = mean_squared_error(features_in, features_in_pred)

        # normalized regression loss score
        loss_score = in_loss/max_loss

        # normalized inlier count score
        in_count = len(features_in)
        inlier_score = in_count/len(features)

        return loss_score, inlier_score


    def create_2d_mesh_grid(
        self,
        square_grid: bool=True,
        grid_offset:Union[int, float] =1,
        grid_offset_ratio: float | None = 0.1):
        """
        Create a mesh grid spanning the first two feature dimensions.

        Generates linearly spaced grids from ``self.Xdata`` whose bounds are
        padded on each side. By default the padding of each axis is
        ``grid_offset_ratio`` times the data range of that axis, so the grid
        adapts to the feature scale (e.g. raw log features or robust scores).
        With ``grid_offset_ratio=None`` every axis is padded by the fixed
        ``grid_offset`` units instead. When ``square_grid`` is True, both
        axes share the combined min and max range to form a square plotting
        area.

        Args:
            square_grid (bool, optional): Enforce equal axis bounds for a
                square grid. Defaults to True.
            grid_offset (Union[int, float], optional): Fixed margin added to
                each axis bound if ``grid_offset_ratio`` is None. Also used
                for an axis whose data range is zero. Defaults to 1.
            grid_offset_ratio (float | None, optional): Margin added to each
                axis bound as a fraction of that axis's data range (0.1 =
                10%). Takes precedence over ``grid_offset``. Defaults to 0.1.

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray]: ``xx`` and ``yy`` mesh
            arrays plus a flattened ``meshgrid`` suitable for contour
            evaluation.
        """
        def _axis_bounds(values):
            min_value = np.min(values)
            max_value = np.max(values)
            data_range = max_value - min_value
            if grid_offset_ratio is not None and data_range > 0:
                offset = grid_offset_ratio * data_range
            else:
                offset = grid_offset
            return min_value - offset, max_value + offset

        min_xrange, max_xrange = _axis_bounds(self.Xdata[:, 0])
        min_yrange, max_yrange = _axis_bounds(self.Xdata[:, 1])

        if square_grid:
            min_ax = np.min([min_xrange, min_yrange])
            max_ax = np.max([max_xrange, max_yrange])

            # Create a linearly spaced square xgrid and ygrid
            # using the min and max values from xdata and ydata
            xgrid = np.linspace(min_ax, max_ax, 100)
            ygrid = np.linspace(min_ax, max_ax, 100)
        else:
            # Create a linearly spaced xgrid and ygrid
            # using the min and max values from xdata and ydata
            xgrid = np.linspace(min_xrange, max_xrange, 100)
            ygrid = np.linspace(min_yrange, max_yrange, 100)

        # Create 2D meshgrid
        xx, yy = np.meshgrid(
            xgrid,
            ygrid)
        # print(f"xx shape: {xx.shape}")
        # print(f"yy shape: {yy.shape}")
        # print("*"*100)

        # flatten each grid to a vector
        r1, r2 = xx.flatten(), yy.flatten()

        # reshape the vector
        r1, r2 = (
            r1.reshape(len(r1),1),
            r2.reshape(len(r2),1))

        # stack each vector into a grid
        # the first column corresponds to x-axis
        # the second column corresponds to y-axis
        meshgrid = np.hstack((r1, r2))

        return (xx, yy, meshgrid)

    def _split_list(
        self,
        cycle_list,
        chunk_size=5):

        all_sublists_list = []

        if len(cycle_list) <= chunk_size:
            list_to_string = str(cycle_list)

        else:
            for i in range(0, len(cycle_list), chunk_size):
                sublist = cycle_list[i:i+chunk_size]
                all_sublists_list.append(sublist)

            list_to_string = "\n".join(
                str(sublist) for sublist in all_sublists_list)

        return list_to_string

    @staticmethod
    def _place_textbox_away_from_points(
        ax: plt.Axes,
        textbox: mpl_text.Text,
        priority_xy: np.ndarray,
        priority_artists: list[mpl_text.Text],
        other_xy: np.ndarray,
        marker_pad_px: float = 10.0):
        """
        Move a textbox to the candidate position that hides the fewest points.

        Candidate positions are the corners and edge centers of the axes,
        tried in order. The textbox goes to the first candidate with the
        lowest overlap count. Overlap with ``priority_xy`` points and
        ``priority_artists`` always outweighs overlap with ``other_xy``.

        Args:
            ax (plt.Axes): Axes that contains the textbox.
            textbox (mpl_text.Text): Textbox in axes coordinates to move.
            priority_xy (np.ndarray): Data points of shape (n, 2) that the
                textbox must not cover, e.g. predicted anomalous cycles.
            priority_artists (list[mpl_text.Text]): Artists that the textbox
                must not cover, e.g. labels of the anomalous cycles.
            other_xy (np.ndarray): Data points of shape (m, 2) that the
                textbox should preferably not cover.
            marker_pad_px (float, optional): Padding in pixels added around
                the textbox to account for the marker size. Defaults to 10.

        Returns:
            None: The textbox position and alignment are updated in place.

        Example:
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import matplotlib.pyplot as plt
            >>> fig, ax = plt.subplots()
            >>> _ = ax.scatter([0.95], [0.95])
            >>> _ = ax.set_xlim(0, 1), ax.set_ylim(0, 1)
            >>> box = ax.text(0.98, 0.98, "info", transform=ax.transAxes)
            >>> ModelRunner._place_textbox_away_from_points(
            ...     ax, box, np.array([[0.95, 0.95]]), [], np.empty((0, 2)))
            >>> box.get_position()
            (0.02, 0.98)
        """
        # (x, y, horizontal alignment, vertical alignment) in axes coords
        candidates = [
            (0.98, 0.98, "right", "top"),
            (0.02, 0.98, "left", "top"),
            (0.50, 0.98, "center", "top"),
            (0.98, 0.02, "right", "bottom"),
            (0.02, 0.02, "left", "bottom"),
            (0.50, 0.02, "center", "bottom"),
            (0.98, 0.50, "right", "center"),
            (0.02, 0.50, "left", "center"),
        ]

        renderer = ax.figure.canvas.get_renderer()
        priority_px = ax.transData.transform(
            np.asarray(priority_xy, dtype=float).reshape(-1, 2))
        other_px = ax.transData.transform(
            np.asarray(other_xy, dtype=float).reshape(-1, 2))
        artist_bboxes = [
            artist.get_window_extent(renderer)
            for artist in priority_artists]

        def count_inside(bbox, points_px):
            return int(np.sum(
                (points_px[:, 0] >= bbox.x0) & (points_px[:, 0] <= bbox.x1)
                & (points_px[:, 1] >= bbox.y0) & (points_px[:, 1] <= bbox.y1)))

        best_candidate = candidates[0]
        best_score = None
        for x, y, ha, va in candidates:
            textbox.set_position((x, y))
            textbox.set_ha(ha)
            textbox.set_va(va)
            bbox = textbox.get_window_extent(renderer)
            bbox = mpl_transforms.Bbox.from_extents(
                bbox.x0 - marker_pad_px, bbox.y0 - marker_pad_px,
                bbox.x1 + marker_pad_px, bbox.y1 + marker_pad_px)

            n_priority = count_inside(bbox, priority_px) + sum(
                bbox.overlaps(artist_bbox) for artist_bbox in artist_bboxes)
            score = (n_priority, count_inside(bbox, other_px))

            if best_score is None or score < best_score:
                best_candidate, best_score = (x, y, ha, va), score
            if score == (0, 0):
                break

        x, y, ha, va = best_candidate
        textbox.set_position((x, y))
        textbox.set_ha(ha)
        textbox.set_va(va)

    def predict_anomaly_score_map(
        self,
        selected_model: PyODModelType,
        model_name: str,
        xoutliers: pd.Series,
        youtliers: pd.Series,
        pred_outliers_index: np.ndarray,
        threshold: float= 0.7,
        square_grid=True,
        grid_offset=1,
        annotation_label: str = "Predicted anomalous cycles:",
        refit: bool = True,
        grid_offset_ratio: float | None = 0.1,
        label_offset_ratio: float = 0.01,
        annotation_loc: str | tuple[float, float] = "best"):
        """
        Plot a 2D anomaly score map with decision boundaries.

        This function fits the selected PyOD model to the dataset (unless
        ``refit`` is False) and
        visualizes the predicted anomaly scores across a 2D mesh grid.
        It creates a contour plot showing anomaly probabilities, a dashed
        decision boundary at the specified threshold, and highlights the
        predicted anomalous cycles. Annotations and a legend are added to
        label outliers.

        Args:
            selected_model (PyODModelType):
                Trained PyOD model used to predict anomaly scores.
            model_name (str): Name of the model, used as the plot title.
            xoutliers (pd.Series): x-coordinates of predicted anomalous
                samples.
            youtliers (pd.Series): y-coordinates of predicted anomalous
                samples.
            pred_outliers_index (np.ndarray): Indices of the predicted
                anomalous samples.
            threshold (np.float64, optional): Probability threshold for the
                anomaly decision boundary. Defaults to 0.7.
            square_grid (bool, optional): Use shared bounds for both axes to
                render a square mesh. Defaults to True.
            grid_offset (Union[int, float], optional): Fixed margin added to
                the axis limits of the mesh grid if ``grid_offset_ratio`` is
                None. Defaults to 1.
            annotation_label (str, optional): Heading text shown in the
                annotation textbox above the list of predicted anomalous
                cycles. Defaults to "Predicted anomalous cycles:".
            refit (bool, optional): Fit ``selected_model`` on ``self.Xdata``
                before plotting. Set to False for an already trained model,
                e.g. an exported model evaluated on a test cell; refitting
                would overwrite it with a model of the current cell.
                Defaults to True.
            grid_offset_ratio (float | None, optional): Margin added to each
                axis of the mesh grid as a fraction of that axis's data range
                (0.1 = 10%). Takes precedence over ``grid_offset``; set to
                None to use the fixed ``grid_offset``. Defaults to 0.1.
            label_offset_ratio (float, optional): Horizontal gap between a
                predicted anomalous cycle and its cycle label, as a fraction
                of the plotted x-axis range. Defaults to 0.01.
            annotation_loc (str | tuple[float, float], optional): Position of
                the annotation textbox. ``"best"`` picks the candidate
                position (corners and edge centers of the axes) that covers
                the fewest predicted anomalous cycles, their labels and other
                cycles. A tuple ``(x, y)`` in axes coordinates places the
                top center of the textbox at that point. Defaults to
                ``"best"``.

        Returns:
            matplotlib.axes.Axes: Axes object containing the anomaly score
            contour plot.

        .. code-block::

            axplot = runner.predict_anomaly_score_map(
                selected_model=model,
                model_name="Isolation Forest",
                xoutliers=df_outliers_pred["log_max_diff_dQ"],
                youtliers=df_outliers_pred["log_max_diff_dV"],
                pred_outliers_index=pred_outlier_indices,
                refit=True,
                threshold=param_dict["threshold"],
                square_grid=False,
                grid_offset_ratio=0.1,
            )

        .. note::

            Currently supported PyOD models in this benchmarking study are:
                * ``pyod.models.iforest.IForest``
                * ``pyod.models.knn.KNN``
                * ``pyod.models.gmm.GMM``
                * ``pyod.models.lof.LOF``
                * ``pyod.models.pca.PCA``
                * ``pyod.models.auto_encoder.Autoencoder``
        """
        xx, yy, meshgrid = self.create_2d_mesh_grid(
            square_grid,
            grid_offset,
            grid_offset_ratio)

        label_offset = label_offset_ratio * (np.max(xx) - np.min(xx))

        selected_colormap = cm.RdBu_r

        if refit:
            selected_model.fit(self.Xdata)

        # Predict the probability of the data point
        # on the grid being an outlier
        yhat_grid_score = selected_model.predict_proba(meshgrid)

        # We only want to plot the outlier probability
        yhat_grid_outlier = yhat_grid_score[:, 1]

        # Reshape yhat_grid_outlier into the
        # size of the grid
        zz_grid_outlier_score = yhat_grid_outlier.reshape(xx.shape)

        # Reset any global style changes (e.g. from seaborn) before plotting
        bstyle.apply_style()

        fig, ax = plt.subplots(figsize=(8,5))

        # The contour plot using the model on the grid
        ax_contourplot = ax.contourf(
            xx,
            yy,
            zz_grid_outlier_score,
            cmap=selected_colormap,
            vmin=0,
            vmax=1)

        # Define the threshold for anomalies
        # Threshold: 70% of anomaly probabilities
        decision_boundary = ax.contour(
            xx,
            yy,
            zz_grid_outlier_score,
            levels=[threshold],
            linewidths=2,
            linestyles="dashed",
            colors='black')

        # Set the limits for the colorbar
        cbar_limit = plt.cm.ScalarMappable(cmap=selected_colormap)
        cbar_limit.set_array(zz_grid_outlier_score)
        cbar_limit.set_clim(0., 1.)

        cbar = fig.colorbar(cbar_limit, ax=ax, shrink=0.9)
        cbar.ax.set_ylabel(
            'Outliers probability',
            fontsize=14)

        # Scatterplot of all cycles
        ax.scatter(
            self.Xdata[:, 0],
            self.Xdata[:, 1],
            s=10,
            alpha=1,
            marker="o",
            c="black")

        # Scatterplot for predicted anomalies
        ax.scatter(
            xoutliers,
            youtliers,
            s=150,
            alpha=1,
            zorder=2,
            marker="*",
            c="gold")

        # -------------------------------------------------------------------
        # Text beside each flagged cycle to label the
        # anomalous cycle
        if len(pred_outliers_index) != 0:
            cycle_labels = []
            for cycle in pred_outliers_index:
                dQ_text_position = xoutliers.loc[cycle]
                dV_text_position = youtliers.loc[cycle]

                # print(f"Anomalous cycle: {cycle}")
                # print(f"dQ text position: {dQ_text_position}")
                # print(f"dV text position: {dV_text_position}")

                cycle_label = ax.text(
                    # x-position of the text, shifted by a fraction of the
                    # x-axis range so the text does not overlap the symbol
                    x = dQ_text_position + label_offset,
                    # y-position of the text
                    y = dV_text_position,
                    # text-string is the cycle number
                    s = cycle,
                    horizontalalignment='left',
                    size='medium',
                    color='white',
                    weight='bold')
                cycle_labels.append(cycle_label)
                # print("*"*70)

            # Textbox for the legend to label anomalous cycles ---------------
            # properties for bbox
            props = dict(
                boxstyle='round',
                facecolor='white',
                alpha=0.8)

            label_pred_outliers_index = self._split_list(pred_outliers_index)

            # Create textbox to annotate anomalous cycle
            textstr = '\n'.join((
                annotation_label,
                f"{label_pred_outliers_index}"))

            textbox = ax.text(
                0.75, 0.95,
                textstr,
                transform=ax.transAxes,
                fontsize=12,
                ha="center", va='top',
                multialignment="center",
                bbox=props)

            if annotation_loc == "best":
                self._place_textbox_away_from_points(
                    ax=ax,
                    textbox=textbox,
                    priority_xy=np.column_stack([xoutliers, youtliers]),
                    priority_artists=cycle_labels,
                    other_xy=self.Xdata)
            else:
                textbox.set_position(annotation_loc)

            ax.set_title(model_name, fontsize=16)

        return ax
"""Tests for :mod:`osbad.model`."""
import numpy as np
import pandas as pd
import pytest

import osbad.config as bconf
from osbad.model import ModelRunner


@pytest.fixture
def input_features():
    """Feature dataframe with the columns expected by ModelRunner."""
    n = 20
    cycle = np.arange(n)
    return pd.DataFrame(
        {
            "cell_index": ["cellA"] * n,
            "cycle_index": cycle,
            "log_max_diff_dQ": np.linspace(-3.0, 0.0, n),
            "log_max_diff_dV": np.linspace(-2.0, 1.0, n),
        }
    )


@pytest.fixture
def runner(input_features, tmp_path, monkeypatch):
    """A ModelRunner whose artifacts are written to a temp directory."""
    monkeypatch.setattr(bconf, "PIPELINE_OUTPUT_DIR", tmp_path)
    return ModelRunner(
        cell_label="cellA",
        df_input_features=input_features,
        selected_feature_cols=("log_max_diff_dQ", "log_max_diff_dV"),
    )


class TestCreateModelXInput:
    """Tests for :meth:`ModelRunner.create_model_x_input`."""

    def test_shape(self, runner, input_features):
        xdata = runner.create_model_x_input()
        assert xdata.shape == (len(input_features), 2)

    def test_values_match_columns(self, runner, input_features):
        xdata = runner.create_model_x_input()
        assert np.allclose(xdata[:, 0], input_features["log_max_diff_dQ"])
        assert np.allclose(xdata[:, 1], input_features["log_max_diff_dV"])

    def test_robust_scale_uses_gaussian_mad_factor(
            self, runner, input_features):
        xdata = runner.create_model_x_input(robust_scale=True)
        for col_idx, col in enumerate(("log_max_diff_dQ", "log_max_diff_dV")):
            feature = input_features[col]
            median = feature.median()
            mad = (feature - median).abs().median()
            expected = (feature - median) / (1.4826 * mad)
            assert np.allclose(xdata[:, col_idx], expected)

    def test_robust_scale_ignores_extreme_cycle(self, runner, input_features):
        # One huge jump must not compress the scaled values of normal cycles
        df_extreme = input_features.copy()
        df_extreme.loc[0, "log_max_diff_dQ"] = 1e6
        runner.df_input_features = df_extreme
        xdata = runner.create_model_x_input(robust_scale=True)
        runner.df_input_features = input_features
        xdata_ref = runner.create_model_x_input(robust_scale=True)
        assert np.allclose(xdata[1:, 0], xdata_ref[1:, 0], atol=0.2)
        assert xdata[0, 0] > 1e5


class TestPredOutlierIndicesFromProba:
    """Tests for :meth:`ModelRunner.pred_outlier_indices_from_proba`."""

    def test_indices_and_scores(self, runner):
        proba = np.array(
            [
                [0.9, 0.1],
                [0.2, 0.8],
                [0.4, 0.6],
                [0.95, 0.05],
            ]
        )
        indices, scores = runner.pred_outlier_indices_from_proba(
            proba, threshold=0.6)
        assert list(indices) == [1, 2]
        assert np.allclose(scores, [0.8, 0.6])

    def test_no_outliers_above_threshold(self, runner):
        proba = np.array([[0.9, 0.1], [0.8, 0.2]])
        indices, scores = runner.pred_outlier_indices_from_proba(
            proba, threshold=0.5)
        assert len(indices) == 0
        assert len(scores) == 0


class TestCreate2dMeshGrid:
    """Tests for :meth:`ModelRunner.create_2d_mesh_grid`."""

    def test_shapes(self, runner):
        runner.create_model_x_input()
        xx, yy, meshgrid = runner.create_2d_mesh_grid()
        assert xx.shape == (100, 100)
        assert yy.shape == (100, 100)
        assert meshgrid.shape == (100 * 100, 2)

    def test_square_grid_shares_bounds(self, runner):
        runner.create_model_x_input()
        xx, yy, _ = runner.create_2d_mesh_grid(square_grid=True)
        assert np.isclose(xx.min(), yy.min())
        assert np.isclose(xx.max(), yy.max())

    def test_offset_relative_to_each_axis_range(self, runner):
        # x spans [-3, 0], y spans [-2, 1]: 10% padding is 0.3 per side
        runner.create_model_x_input()
        xx, yy, _ = runner.create_2d_mesh_grid(
            square_grid=False, grid_offset=50, grid_offset_ratio=0.1)
        assert np.isclose(xx.min(), -3.3) and np.isclose(xx.max(), 0.3)
        assert np.isclose(yy.min(), -2.3) and np.isclose(yy.max(), 1.3)

    def test_fixed_offset_without_ratio(self, runner):
        runner.create_model_x_input()
        xx, yy, _ = runner.create_2d_mesh_grid(
            square_grid=False, grid_offset=1, grid_offset_ratio=None)
        assert np.isclose(xx.min(), -4.0) and np.isclose(xx.max(), 1.0)
        assert np.isclose(yy.min(), -3.0) and np.isclose(yy.max(), 2.0)


class TestPredictAnomalyScoreMap:
    """Tests for :meth:`ModelRunner.predict_anomaly_score_map`."""

    @pytest.mark.parametrize("refit", [True, False])
    def test_refit_controls_model_fit(self, runner, input_features, refit):
        import matplotlib.pyplot as plt
        from pyod.models.knn import KNN

        # Train on other data so a refit would change the fitted model
        trained_model = KNN(n_neighbors=3).fit(
            input_features[["log_max_diff_dQ", "log_max_diff_dV"]].values
            * 3.0)
        trained_scores = trained_model.decision_scores_.copy()

        runner.create_model_x_input()
        runner.predict_anomaly_score_map(
            selected_model=trained_model,
            model_name="KNN",
            xoutliers=runner.df_model_x["log_max_diff_dQ"].iloc[:0],
            youtliers=runner.df_model_x["log_max_diff_dV"].iloc[:0],
            pred_outliers_index=np.array([], dtype=int),
            refit=refit)
        plt.close("all")

        unchanged = np.allclose(trained_model.decision_scores_, trained_scores)
        assert unchanged is (not refit)

    def test_textbox_does_not_cover_outliers(self, runner):
        import matplotlib.pyplot as plt
        from pyod.models.knn import KNN

        # Outliers in the top-right region where the textbox used to sit
        runner.df_input_features.loc[[18, 19], "log_max_diff_dQ"] = [-0.5, 0.0]
        runner.df_input_features.loc[[18, 19], "log_max_diff_dV"] = [0.9, 1.0]
        runner.create_model_x_input()
        outliers = np.array([18, 19])
        ax = runner.predict_anomaly_score_map(
            selected_model=KNN(n_neighbors=3),
            model_name="KNN",
            xoutliers=runner.df_model_x.loc[outliers, "log_max_diff_dQ"],
            youtliers=runner.df_model_x.loc[outliers, "log_max_diff_dV"],
            pred_outliers_index=outliers)

        ax.figure.canvas.draw()
        renderer = ax.figure.canvas.get_renderer()
        textbox = ax.texts[-1]
        box = textbox.get_bbox_patch().get_window_extent(renderer)
        outliers_px = ax.transData.transform(
            runner.df_model_x.loc[outliers].values)
        plt.close("all")

        assert not any(box.contains(x, y) for x, y in outliers_px)


class TestProxyEvaluateIndices:
    """Tests for :meth:`ModelRunner.proxy_evaluate_indices`."""

    def test_returns_two_scores(self, runner):
        cycle_idx = np.arange(20).reshape(-1, 1)
        features = (2.0 * cycle_idx.ravel()).astype(float)
        features[5] = 500.0  # inject an outlier
        loss_score, inlier_score = runner.proxy_evaluate_indices(
            pred_indices=np.array([5]),
            cycle_idx=cycle_idx,
            features=features,
        )
        assert isinstance(loss_score, float)
        assert isinstance(inlier_score, float)

    def test_inlier_score_reflects_removed_points(self, runner):
        cycle_idx = np.arange(20).reshape(-1, 1)
        features = (2.0 * cycle_idx.ravel()).astype(float)
        features[5] = 500.0
        _, inlier_score = runner.proxy_evaluate_indices(
            pred_indices=np.array([5]),
            cycle_idx=cycle_idx,
            features=features,
        )
        # One of 20 points removed leaves 19/20 as inliers.
        assert np.isclose(inlier_score, 19 / 20)


class TestEvaluateIndices:
    """Tests for :meth:`ModelRunner.evaluate_indices`."""

    def test_recall_precision_range(self, runner, benchmark_dataframe):
        recall, precision = runner.evaluate_indices(
            df_benchmark_dataset=benchmark_dataframe,
            pred_indices=np.array([2]),
        )
        assert 0.0 <= recall <= 1.0
        assert 0.0 <= precision <= 1.0

    def test_perfect_prediction(self, runner, benchmark_dataframe):
        recall, precision = runner.evaluate_indices(
            df_benchmark_dataset=benchmark_dataframe,
            pred_indices=np.array([2]),
        )
        assert recall == 1.0
        assert precision == 1.0


class TestSplitList:
    """Tests for the private :meth:`ModelRunner._split_list` helper."""

    def test_short_list_returns_str(self, runner):
        result = runner._split_list([1, 2, 3], chunk_size=5)
        assert isinstance(result, str)
        assert result == "[1, 2, 3]"

    def test_long_list_is_chunked(self, runner):
        result = runner._split_list(list(range(12)), chunk_size=5)
        assert isinstance(result, str)
        assert result.count("\n") == 2

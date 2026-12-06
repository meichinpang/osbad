"""Tests for :mod:`osbad.viz`.

The visualization module is mostly figure-producing code. Here we cover the
pure ``calculate_bubble_size_ratio`` transform and a smoke test that
``hist_boxplot`` returns a Matplotlib Axes using the Agg backend.
"""
import matplotlib
import numpy as np
import pandas as pd
import pytest

import osbad.viz as bviz


class TestCalculateBubbleSizeRatio:
    """Tests for :func:`osbad.viz.calculate_bubble_size_ratio`."""

    def test_returns_standardized_series(self):
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = bviz.calculate_bubble_size_ratio(series)
        assert len(result) == len(series)
        assert np.isclose(np.mean(result), 0.0, atol=1e-9)

    def test_zero_at_mean(self):
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = bviz.calculate_bubble_size_ratio(series)
        # Value equal to the mean (3.0) maps to a ratio of 0.
        assert np.isclose(result.iloc[2], 0.0)

    def test_accepts_ndarray(self):
        result = bviz.calculate_bubble_size_ratio(
            np.array([10.0, 20.0, 30.0]))
        assert len(result) == 3


class TestHistBoxplot:
    """Smoke test for :func:`osbad.viz.hist_boxplot`."""

    def test_returns_axes(self):
        data = pd.Series(np.linspace(0, 1, 50))
        ax = bviz.hist_boxplot(data)
        assert isinstance(ax, matplotlib.axes.Axes)
        matplotlib.pyplot.close("all")


class TestPlotBubbleChart:
    """Tests for the textbox placement in :func:`osbad.viz.plot_bubble_chart`."""

    def test_best_textbox_does_not_cover_bubbles(self):
        # Large anomalous bubble in the top-right corner, where the old
        # fixed textbox position would cover it
        x = np.array([0.0, 0.1, 0.2, 10.0])
        y = np.array([0.0, 0.1, 0.2, 10.0])
        bubble_size = np.array([1.0, 1.0, 1.0, 20.0])

        ax = bviz.plot_bubble_chart(
            xseries=pd.Series(x),
            yseries=pd.Series(y),
            bubble_size=bubble_size,
            unique_cycle_count=np.arange(4),
            cycle_outlier_idx_label=np.array([3]),
        )

        fig = ax.figure
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        textbox = next(
            t for t in ax.texts if "Anomalous cycles" in t.get_text())
        bbox = textbox.get_window_extent(renderer)
        points_px = ax.transData.transform(np.column_stack([x, y]))
        radii_px = np.sqrt(bubble_size * 100) / 2 * fig.dpi / 72

        for (px, py), r in zip(points_px, radii_px):
            assert (px + r < bbox.x0 or px - r > bbox.x1
                    or py + r < bbox.y0 or py - r > bbox.y1)
        matplotlib.pyplot.close("all")

"""Tests for :mod:`osbad.plotstyle`.

Covers how the LaTeX/non-LaTeX rendering mode is resolved (``plotstyle.yaml``,
environment variable, Databricks, LaTeX availability), the global style application, the
text helpers, and that figures render in the non-LaTeX fallback without
missing-glyph warnings.
"""

import io
import logging
import subprocess

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import seaborn as sns

import osbad.plotstyle as bstyle
import osbad.viz as bviz


@pytest.fixture(autouse=True)
def restore_style(monkeypatch):
    """Isolate global Matplotlib and plotstyle state between tests."""
    saved_rc = mpl.rcParams.copy()
    saved_session = bstyle._session_use_latex
    monkeypatch.delenv("DATABRICKS_RUNTIME_VERSION", raising=False)
    bstyle._session_use_latex = None
    yield
    plt.close("all")
    bstyle._session_use_latex = saved_session
    mpl.rcParams.update(saved_rc)


@pytest.fixture
def latex_installed(monkeypatch):
    """Pretend that a working LaTeX installation is available."""
    monkeypatch.setattr(bstyle, "latex_available", lambda: True)


@pytest.fixture
def latex_missing(monkeypatch):
    """Pretend that LaTeX is not installed."""
    monkeypatch.setattr(bstyle, "latex_available", lambda: False)


class TestParseSetting:
    """Tests for :func:`osbad.plotstyle._parse_setting`."""

    @pytest.mark.parametrize("value", [True, "True", "true", "1", "yes", " ON "])
    def test_true_values(self, value):
        assert bstyle._parse_setting(value) is True

    @pytest.mark.parametrize("value", [False, "False", "false", "0", "no", "off"])
    def test_false_values(self, value):
        assert bstyle._parse_setting(value) is False

    @pytest.mark.parametrize("value", [None, "", "auto", "AUTO"])
    def test_auto_values(self, value):
        assert bstyle._parse_setting(value) is None

    def test_invalid_value_warns_and_uses_auto(self):
        with pytest.warns(UserWarning, match="Unrecognized"):
            assert bstyle._parse_setting("maybe") is None


class TestConfigFile:
    """Tests for reading ``plotstyle.yaml``."""

    @pytest.mark.parametrize(
        "content, expected",
        [
            ("use_latex_for_fig: auto\n", "auto"),
            ("use_latex_for_fig: true\n", True),
            ("use_latex_for_fig: False\n", False),
            ("# only comments\n", None),
            ("other_key: 1\n", None),
        ],
    )
    def test_read_config_file(self, tmp_path, content, expected):
        cfg = tmp_path / "plotstyle.yaml"
        cfg.write_text(content)
        assert bstyle.read_config_file(cfg) == expected

    def test_non_mapping_warns(self, tmp_path):
        cfg = tmp_path / "plotstyle.yaml"
        cfg.write_text("- true\n")
        with pytest.warns(UserWarning, match="expected a mapping"):
            assert bstyle.read_config_file(cfg) is None

    def test_yaml_used_when_env_var_unset(self, monkeypatch, latex_installed):
        monkeypatch.delenv("USE_LATEX_FOR_FIG", raising=False)
        monkeypatch.setattr(bstyle, "load_config_setting", lambda: False)
        assert bstyle.resolve_use_latex() is False

    def test_env_var_overrides_yaml(self, monkeypatch, latex_installed):
        monkeypatch.setenv("USE_LATEX_FOR_FIG", "True")
        monkeypatch.setattr(bstyle, "load_config_setting", lambda: False)
        assert bstyle.resolve_use_latex() is True


class TestResolveUseLatex:
    """Tests for :func:`osbad.plotstyle.resolve_use_latex`."""

    def test_auto_uses_latex_when_available(self, monkeypatch, latex_installed):
        monkeypatch.setenv("USE_LATEX_FOR_FIG", "auto")
        assert bstyle.resolve_use_latex() is True

    def test_auto_without_latex(self, monkeypatch, latex_missing):
        monkeypatch.setenv("USE_LATEX_FOR_FIG", "auto")
        assert bstyle.resolve_use_latex() is False

    def test_auto_on_databricks(self, monkeypatch, latex_installed):
        monkeypatch.setenv("USE_LATEX_FOR_FIG", "auto")
        monkeypatch.setenv("DATABRICKS_RUNTIME_VERSION", "15.4")
        assert bstyle.resolve_use_latex() is False

    def test_unset_env_var_is_auto(self, monkeypatch, latex_installed):
        monkeypatch.delenv("USE_LATEX_FOR_FIG", raising=False)
        monkeypatch.setattr(bstyle, "load_config_setting", lambda: None)
        assert bstyle.resolve_use_latex() is True

    def test_env_false_overrides_detection(self, monkeypatch, latex_installed):
        monkeypatch.setenv("USE_LATEX_FOR_FIG", "False")
        assert bstyle.resolve_use_latex() is False

    def test_env_true_without_latex_falls_back(self, monkeypatch, latex_missing):
        monkeypatch.setenv("USE_LATEX_FOR_FIG", "True")
        with pytest.warns(UserWarning, match="no working LaTeX"):
            assert bstyle.resolve_use_latex() is False

    def test_explicit_argument_overrides_env(self, monkeypatch, latex_installed):
        monkeypatch.setenv("USE_LATEX_FOR_FIG", "False")
        assert bstyle.resolve_use_latex(True) is True

    def test_explicit_true_on_databricks_with_latex(self, monkeypatch, latex_installed):
        monkeypatch.setenv("DATABRICKS_RUNTIME_VERSION", "15.4")
        assert bstyle.resolve_use_latex(True) is True


class TestLatexAvailable:
    """Tests for :func:`osbad.plotstyle.latex_available`."""

    @pytest.fixture(autouse=True)
    def clear_cache(self):
        bstyle.latex_available.cache_clear()
        yield
        bstyle.latex_available.cache_clear()

    def test_missing_executable(self, monkeypatch):
        monkeypatch.setattr(bstyle.shutil, "which", lambda name: None)
        assert bstyle.latex_available() is False

    def test_missing_latex_package(self, monkeypatch):
        monkeypatch.setattr(bstyle.shutil, "which", lambda name: f"/usr/bin/{name}")
        monkeypatch.setattr(
            bstyle.subprocess,
            "run",
            lambda *args, **kwargs: subprocess.CompletedProcess(
                args, 1, stdout="/tex/type1cm.sty\n"
            ),
        )
        assert bstyle.latex_available() is False

    def test_all_requirements_found(self, monkeypatch):
        monkeypatch.setattr(bstyle.shutil, "which", lambda name: f"/usr/bin/{name}")
        found = "\n".join(f"/tex/{pkg}" for pkg in bstyle._LATEX_PACKAGES)
        monkeypatch.setattr(
            bstyle.subprocess,
            "run",
            lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout=found),
        )
        assert bstyle.latex_available() is True


class TestApplyStyle:
    """Tests for :func:`osbad.plotstyle.apply_style`."""

    def test_fallback_settings(self):
        assert bstyle.apply_style(use_latex=False) is False
        assert mpl.rcParams["text.usetex"] is False
        assert mpl.rcParams["mathtext.fontset"] == "cm"

    def test_latex_settings(self, latex_installed):
        assert bstyle.apply_style(use_latex=True) is True
        assert mpl.rcParams["text.usetex"] is True

    def test_explicit_choice_is_remembered(self, monkeypatch, latex_installed):
        monkeypatch.setenv("USE_LATEX_FOR_FIG", "True")
        bstyle.apply_style(use_latex=False)
        assert bstyle.apply_style() is False

    def test_reset_removes_foreign_style(self):
        sns.set_theme(font_scale=2)
        bstyle.apply_style(use_latex=False)
        assert mpl.rcParams["axes.facecolor"] == "white"
        assert mpl.rcParams["font.size"] == mpl.rcParamsDefault["font.size"]

    def test_no_reset_keeps_user_settings(self):
        mpl.rcParams["lines.linewidth"] = 7
        bstyle.apply_style(use_latex=False, reset=False)
        assert mpl.rcParams["lines.linewidth"] == 7

    def test_plot_functions_reset_foreign_style(self):
        sns.set_theme()
        bstyle.apply_style(use_latex=False, reset=False)
        bviz.hist_boxplot(pd.Series(np.linspace(0, 1, 20)))
        assert mpl.rcParams["axes.facecolor"] == "white"
        assert mpl.rcParams["text.usetex"] is False


class TestTextHelpers:
    """Tests for :func:`bold` and :func:`escape_text`."""

    def test_bold_fallback(self):
        bstyle.apply_style(use_latex=False)
        assert bstyle.bold("Anomalous cycle: 5%") == (
            r"$\mathbf{Anomalous\ cycle\colon{}\ 5\%}$"
        )

    def test_bold_latex(self):
        mpl.rcParams["text.usetex"] = True
        assert bstyle.bold("Top 5% & more") == (r"\textbf{Top 5\% \& more}")

    def test_escape_text_fallback_is_identity(self):
        bstyle.apply_style(use_latex=False)
        assert bstyle.escape_text("95% #1 $x") == "95% #1 $x"

    def test_escape_text_latex(self):
        mpl.rcParams["text.usetex"] = True
        assert bstyle.escape_text("95% #1") == r"95\% \#1"


def _render_sample_figure() -> None:
    """Draw labels similar to the notebooks and save to PNG and PDF."""
    fig, (ax1, ax2) = plt.subplots(1, 2)
    ax1.plot([-1, 2], [-3, 4])
    ax1.set_xlabel(r"Discharge capacity, $Q_\mathrm{dis}$ [Ah]")
    ax1.set_ylabel(r"$\ln(\Delta V_{\mathrm{scaled,max,cyc}} / \mathrm{V})$")
    ax1.set_title("Cell 2017-05-12_5_4C-50per_3C_CH13")
    ax2.plot([1, 2], [3e-5, 4e2])
    ax2.set_yscale("log")
    ax2.text(
        0.05,
        0.5,
        "\n".join((bstyle.bold("Cycle index with anomalies:"), "[12, 45]")),
        transform=ax2.transAxes,
    )
    ax2.set_xlabel("Share " + bstyle.escape_text("95%"))
    for fmt in ("png", "pdf"):
        fig.savefig(io.BytesIO(), format=fmt)


def test_fallback_renders_without_missing_glyphs(caplog):
    bstyle.apply_style(use_latex=False)
    with caplog.at_level(logging.WARNING, logger="matplotlib"):
        _render_sample_figure()
    assert "does not have a glyph" not in caplog.text


@pytest.mark.skipif(not bstyle.latex_available(), reason="LaTeX is not installed")
def test_latex_renders():
    assert bstyle.apply_style(use_latex=True) is True
    _render_sample_figure()

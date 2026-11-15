"""
Shared Matplotlib styling for every figure produced by osbad.

LaTeX text rendering is used when a working LaTeX installation is found and
the code is not running on Databricks. Otherwise, figures fall back to
Matplotlib's built-in mathtext engine with Computer Modern math, which needs
no external dependencies.

The rendering mode is controlled by the ``use_latex_for_fig`` key in the
``plotstyle.yaml`` file at the repository root. The ``USE_LATEX_FOR_FIG``
environment variable, if set, overrides the file:

* ``auto`` (default, also used when unset): use LaTeX if available and not
  on Databricks.
* ``true``: request LaTeX. Falls back with a warning if LaTeX is missing.
* ``false``: never use LaTeX.

Importing this module applies the style once. Plotting functions call
:func:`apply_style` again before creating a figure so that settings changed
elsewhere (e.g. by ``seaborn.set``) do not leak into osbad figures.

.. code-block::

    import osbad.plotstyle as bstyle

    # Apply the default (auto-detected) style
    bstyle.apply_style()

    # Force the non-LaTeX fallback for the rest of the session
    bstyle.apply_style(use_latex=False)

    # Text helpers that work with and without LaTeX
    textstr = "\\n".join((
        bstyle.bold("Cycle index with anomalies:"),
        f"{outlier_cycle_index}"))
"""

# Standard libraries
import functools
import os
import shutil
import subprocess
import warnings
from pathlib import Path
from typing import Optional, Union

# Third-party libraries
import matplotlib as mpl
import yaml

# Custom osbad library for anomaly detection
import osbad.config as bconf

CONFIG_FILENAME = "plotstyle.yaml"
CONFIG_KEY = "use_latex_for_fig"
ENV_VAR_NAME = "USE_LATEX_FOR_FIG"

_TRUE_VALUES = {"true", "1", "yes", "on"}
_FALSE_VALUES = {"false", "0", "no", "off"}
_AUTO_VALUES = {"", "auto"}

# Executables needed by Matplotlib's usetex for raster and vector output
_LATEX_EXECUTABLES = ("latex", "dvipng")

# LaTeX packages loaded by Matplotlib's usetex preamble
_LATEX_PACKAGES = ("type1cm.sty", "type1ec.sty", "geometry.sty", "underscore.sty")

_LATEX_RCPARAMS = {
    "text.usetex": True,
}

_FALLBACK_RCPARAMS = {
    "text.usetex": False,
    "mathtext.fontset": "cm",
}

# Explicit choice from apply_style(use_latex=...), reused by later calls
_session_use_latex: Optional[bool] = None


def read_config_file(path: Union[str, Path]) -> Optional[Union[str, bool]]:
    """Read the ``use_latex_for_fig`` setting from a plot style YAML file.

    Args:
        path (str | Path): Path to the ``plotstyle.yaml`` file.

    Returns:
        str | bool | None: The raw setting, or ``None`` if it is not set.

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     cfg = Path(tmp, "plotstyle.yaml")
        ...     _ = cfg.write_text("use_latex_for_fig: false\\n")
        ...     read_config_file(cfg)
        False
    """
    with open(path, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if config is None:
        return None
    if not isinstance(config, dict):
        warnings.warn(
            f"Ignoring {path}: expected a mapping such as " f"'{CONFIG_KEY}: auto'.",
            stacklevel=2,
        )
        return None
    return config.get(CONFIG_KEY)


@functools.lru_cache(maxsize=None)
def load_config_setting() -> Optional[Union[str, bool]]:
    """Load the LaTeX setting from ``plotstyle.yaml`` at the repository root.

    The file is searched from the current working directory upwards. A
    missing file is silently ignored. The result is cached for the lifetime
    of the Python process, so restart the kernel after editing the file.

    Returns:
        str | bool | None: The raw setting, or ``None`` if no file is found.

    Example:
        >>> load_config_setting() in (None, True, False, "auto")
        True
    """
    try:
        root_dir = bconf.find_repo_root(CONFIG_FILENAME)
    except FileNotFoundError:
        return None
    return read_config_file(root_dir.joinpath(CONFIG_FILENAME))


def is_databricks() -> bool:
    """Return whether the code is running on a Databricks cluster.

    Detection relies on the ``DATABRICKS_RUNTIME_VERSION`` environment
    variable that Databricks sets on every cluster.

    Returns:
        bool: ``True`` on Databricks, ``False`` otherwise.

    Example:
        >>> isinstance(is_databricks(), bool)
        True
    """
    return bool(os.environ.get("DATABRICKS_RUNTIME_VERSION"))


@functools.lru_cache(maxsize=None)
def latex_available() -> bool:
    """Return whether Matplotlib can render text with LaTeX.

    Checks that the ``latex`` and ``dvipng`` executables are on the PATH and,
    when ``kpsewhich`` is available, that the LaTeX packages required by
    Matplotlib's usetex preamble are installed. The result is cached for the
    lifetime of the Python process.

    Returns:
        bool: ``True`` if LaTeX rendering is expected to work.

    Example:
        >>> isinstance(latex_available(), bool)
        True
    """
    if any(shutil.which(exe) is None for exe in _LATEX_EXECUTABLES):
        return False

    kpsewhich = shutil.which("kpsewhich")
    if kpsewhich is None:
        return True

    try:
        result = subprocess.run(
            [kpsewhich, *_LATEX_PACKAGES],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False

    found_packages = [line for line in result.stdout.splitlines() if line]
    return len(found_packages) == len(_LATEX_PACKAGES)


def _parse_setting(value: Optional[Union[str, bool]]) -> Optional[bool]:
    """Parse a ``use_latex_for_fig`` value from YAML or the environment.

    Args:
        value (str | bool | None): Raw setting. YAML may already have
            parsed it to a bool.

    Returns:
        bool | None: ``True``/``False`` for an explicit request, ``None``
        for automatic detection.

    Example:
        >>> _parse_setting("True")
        True
        >>> _parse_setting(False)
        False
        >>> _parse_setting("auto") is None
        True
    """
    if isinstance(value, bool):
        return value

    normalized = "" if value is None else str(value).strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    if normalized not in _AUTO_VALUES:
        warnings.warn(
            f"Unrecognized {CONFIG_KEY}={value!r}; expected 'auto', "
            "'true' or 'false'. Falling back to 'auto'.",
            stacklevel=3,
        )
    return None


def resolve_use_latex(use_latex: Optional[bool] = None) -> bool:
    """Decide whether figures should be rendered with LaTeX.

    Precedence (highest first):

    1. The ``use_latex`` argument.
    2. The ``USE_LATEX_FOR_FIG`` environment variable, if set.
    3. The ``use_latex_for_fig`` key in ``plotstyle.yaml``.
    4. Automatic detection: LaTeX is used if it is installed and the code is
       not running on Databricks.

    A request for LaTeX when LaTeX is not installed falls back to the
    non-LaTeX renderer with a warning.

    Args:
        use_latex (bool | None, optional): Explicit choice. Defaults to
            ``None`` (use the environment variable, ``plotstyle.yaml`` or
            auto-detection).

    Returns:
        bool: ``True`` if LaTeX should be used.

    Example:
        >>> resolve_use_latex(False)
        False
        >>> isinstance(resolve_use_latex(), bool)
        True
    """
    if use_latex is None:
        raw_setting = os.environ.get(ENV_VAR_NAME)
        if raw_setting is None:
            raw_setting = load_config_setting()
        use_latex = _parse_setting(raw_setting)

    if use_latex is None:
        return (not is_databricks()) and latex_available()

    if use_latex and not latex_available():
        warnings.warn(
            "LaTeX rendering was requested but no working LaTeX "
            "installation was found. Falling back to Matplotlib mathtext.",
            stacklevel=3,
        )
        return False

    return bool(use_latex)


def apply_style(
    use_latex: Optional[bool] = None,
    reset: bool = True,
) -> bool:
    """Apply the shared osbad Matplotlib style globally.

    Call this once at the top of a notebook or script, and again whenever
    another library (e.g. seaborn) may have changed the global style.

    Args:
        use_latex (bool | None, optional): Force LaTeX on or off. The choice
            is remembered for later calls without an argument. Defaults to
            ``None`` (reuse the last explicit choice, otherwise the
            environment variable, ``plotstyle.yaml`` or auto-detection).
        reset (bool, optional): Reset all rcParams to Matplotlib defaults
            before applying the style. Defaults to ``True``.

    Returns:
        bool: ``True`` if LaTeX rendering is active.

    Example:
        >>> apply_style(use_latex=False)
        False
        >>> import matplotlib as mpl
        >>> mpl.rcParams["mathtext.fontset"]
        'cm'
    """
    global _session_use_latex

    if use_latex is not None:
        _session_use_latex = bool(use_latex)
    active = resolve_use_latex(_session_use_latex)

    if reset:
        mpl.rcParams.update(mpl.rcParamsDefault)
    mpl.rcParams.update(_LATEX_RCPARAMS if active else _FALLBACK_RCPARAMS)
    return active


def using_latex() -> bool:
    """Return whether LaTeX text rendering is currently active.

    Reads ``rcParams["text.usetex"]``, so it also reflects manual changes.

    Returns:
        bool: Current value of ``rcParams["text.usetex"]``.

    Example:
        >>> _ = apply_style(use_latex=False)
        >>> using_latex()
        False
    """
    return bool(mpl.rcParams["text.usetex"])


def escape_text(text: str) -> str:
    """Escape characters that are special in LaTeX text mode.

    Use this for plain (non-math) text such as ``"95%"`` so it renders with
    and without LaTeX. Without LaTeX the text is returned unchanged.

    Args:
        text (str): Plain text without math (``$...$``) segments.

    Returns:
        str: Text that is safe for the active renderer.

    Example:
        >>> _ = apply_style(use_latex=False)
        >>> escape_text("95%")
        '95%'
    """
    if not using_latex():
        return text

    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def bold(text: str) -> str:
    """Format plain text as bold for the active renderer.

    Uses ``\\textbf`` with LaTeX and ``\\mathbf`` mathtext otherwise, so the
    same code produces a bold label in both modes. Do not pass math
    (``$...$``) segments.

    Args:
        text (str): Plain text to render in bold.

    Returns:
        str: Formatted string for a Matplotlib text element.

    Example:
        >>> _ = apply_style(use_latex=False)
        >>> bold("Anomalous cycle:")
        '$\\\\mathbf{Anomalous\\\\ cycle\\\\colon{}}$'
    """
    if using_latex():
        return r"\textbf{" + escape_text(text) + "}"

    # "\colon" keeps punctuation spacing (":" is a relation in mathtext)
    replacements = {
        " ": r"\ ",
        ":": r"\colon{}",
        "\\": r"\backslash{}",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    escaped = "".join(replacements.get(char, char) for char in text)
    return r"$\mathbf{" + escaped + "}$"


apply_style(reset=False)

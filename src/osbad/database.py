"""
Utilities for loading and visualizing benchmarking data from DuckDB.

This module defines :class:`BenchDB`, a helper for accessing battery cell
datasets stored in DuckDB, removing labels for modeling, extracting ground-
truth outlier indices, and plotting cycling curves. Figures are saved to a
per-cell artifacts directory under ``bconf.PIPELINE_OUTPUT_DIR`` and may be
shown interactively if ``bconf.SHOW_FIG_STATUS`` is enabled.

Key features:
    - ``load_benchmark_dataset``: Load the training or test dataset
      for the selected cell from a DuckDB database (including the label
      column).
    - ``drop_labels``: Remove the ``outlier`` label column and,
      optionally, keep only a specified subset of columns.
    - ``get_true_outlier_cycle_index``: Retrieve the cycle indices
      labeled as anomalous (``outlier == 1``) for the selected cell.
    - ``plot_cycle_data``: Plot discharge voltage vs. capacity
      cycles; optionally highlight and annotate known anomalous cycles.
      Saves the figure to the cell's artifacts directory and can display it.
    - ``load_features_db``: Load precomputed features (train or
      test) for the selected cell from a DuckDB features database.
    - ``load_unique_cell_index``: Load only the cell labels of a dataset
      table, without loading the full table into memory.

Example:
    .. code-block::

        from osbad.database import BenchDB
"""
# Standard library
import os
import pathlib
from pathlib import Path
from typing import Union


# Third-party libraries
import duckdb
import numpy as np
import pandas as pd

# Custom osbad library for anomaly detection
import osbad.config as bconf
import osbad.plotstyle as bstyle
import osbad.viz as bviz


def load_unique_cell_index(
    db_filepath: Union[pathlib.PosixPath, str],
    table_name: str,
) -> np.ndarray:
    """Load the unique cell labels of a dataset table in storage order.

    Only the ``cell_index`` column is read, so the full table (several GB
    for the Severson datasets) is not loaded into memory. The order matches
    ``df["cell_index"].unique()`` on the full table.

    Args:
        db_filepath (Union[pathlib.PosixPath, str]): Path to the DuckDB
            database file.
        table_name (str): Name of the dataset table, e.g.
            ``"df_train_dataset_sv"``.

    Returns:
        np.ndarray: Unique cell labels in the order they first appear.

    Example:
        .. code-block::

            unique_cell_index_train = load_unique_cell_index(
                db_filepath, "df_train_dataset_sv")
    """
    with duckdb.connect(str(db_filepath), read_only=True) as con:
        df_cells = con.execute(
            f"SELECT cell_index FROM {table_name} "
            "GROUP BY cell_index ORDER BY min(rowid)"
        ).fetchdf()

    return df_cells["cell_index"].to_numpy()


class BenchDB:
    """Load and analyze benchmarking datasets for a single cell.

    The ``BenchDB`` class provides utilities for accessing and managing
    benchmarking datasets stored in DuckDB. It supports loading training
    and test datasets, extracting features, removing labels, plotting
    cycling data, and retrieving ground-truth outlier indices. Figures
    are saved to a per-cell artifacts directory, with optional display
    enabled via configuration.

    Args:
        input_db_filepath (str): Path to the DuckDB benchmarking database
            file.
        cell_label (str): Label of the cell to be analyzed.
    """
    def __init__(
        self,
        input_db_filepath: str,
        cell_label: str):

        self._db_filepath = input_db_filepath
        self._selected_cell_label = cell_label

        # create a new folder for each evaluated cell
        # store all figures output for each evaluated
        # cell into its corresponding folder
        self._selected_cell_artifacts = bconf.artifacts_output_dir(
            self._selected_cell_label)

    def load_benchmark_dataset(
        self,
        dataset_type="train",
        table_name: str | None = None) -> pd.DataFrame: # type: ignore
        """
        Load benchmarking dataset for the selected cell from DuckDB.

        This function connects to the DuckDB benchmarking database, loads
        either the training or test dataset, and filters the records for the
        selected cell label. The resulting DataFrame contains all cycles for
        that cell, including true outlier labels.

        Args:
            dataset_type (str, optional): Type of dataset to load. Must be
                one of:
                - ``"train"``: Load training dataset from
                ``df_train_dataset_sv``.
                - ``"test"``: Load test dataset from
                ``df_test_dataset_sv``.
                Defaults to ``"train"``. Ignored if ``table_name`` is
                given.
            table_name (str | None, optional): Name of the table to load,
                e.g. ``"df_tohoku_dataset"`` for a database that stores
                all cells in one table. Defaults to None, which selects
                the table from ``dataset_type``.

        Returns:
            pd.DataFrame: Benchmarking dataset filtered for the selected
            cell label.

        Raises:
            AssertionError: If the selected cell label is not found in the
                database.

        Example:
            .. code-block::

                # Path to the DuckDB instance: "train_dataset_severson.db"
                # osbad/database/train_dataset_severson.db
                db_filepath = (
                    Path.cwd()
                    .parent.parent.parent
                    .joinpath("database","train_dataset_severson.db"))

                # Get the cell-ID from cell_inventory
                selected_cell_label = "2017-05-12_5_4C-70per_3C_CH17"

                # Import the BenchDB class
                # Load only the dataset based on the selected cell
                benchdb = BenchDB(
                    db_filepath,
                    selected_cell_label)

                # load the benchmarking dataset
                df_selected_cell = benchdb.load_benchmark_dataset(
                    dataset_type="train")
        """
        if os.path.exists(self._db_filepath):
            print("Database is found in the given filepath.")
            print(f"Loading benchmarking dataset now...")

            if table_name is None:
                if dataset_type == "train":
                    table_name = "df_train_dataset_sv"
                elif dataset_type == "test":
                    table_name = "df_test_dataset_sv"

            # Query only the selected cell: loading the full table first
            # needs several GB of memory. The row position in the table is
            # kept as the index, as with filtering the full table.
            with duckdb.connect(
                    str(self._db_filepath), read_only=True) as con:
                df_selected_cell = con.execute(
                    "SELECT rowid AS _row_position, * "
                    + f"FROM {table_name} WHERE cell_index = ? "
                    + "ORDER BY rowid",
                    [self._selected_cell_label]).fetchdf()

            df_selected_cell = df_selected_cell.set_index(
                "_row_position").rename_axis(None)

            assert len(df_selected_cell) > 0, (
                f"{self._selected_cell_label} does not exist in database")

            print("*"*100)

            return df_selected_cell

        else:
            print("Filepath is not valid. Please ensure that database "
                  + "can be found in the given filepath.")

    def drop_labels(
        self,
        df_selected_cell: pd.DataFrame,
        filter_col: list = None) -> pd.DataFrame: # type: ignore
        """
        Remove true outlier labels from a cell cycling dataset.

        This function drops the ``outlier`` column from the benchmarking
        dataset for the selected cell. Optionally, it can also filter the
        dataset to retain only the specified columns.

        Args:
            df_selected_cell (pd.DataFrame): Input cycling dataset for a
                single cell, including the ``outlier`` label column.
            filter_col (list, optional): List of column names to retain after
                dropping labels. If None, all remaining columns are returned.
                Defaults to None.

        Returns:
            pd.DataFrame: DataFrame without the ``outlier`` column. If
            ``filter_col`` is provided, only the specified columns are kept.

        Example:
            .. code-block::

                # Import the BenchDB class
                # Load only the dataset based on the selected cell
                benchdb = BenchDB(
                    db_filepath,
                    selected_cell_label)

                # load the benchmarking dataset
                df_selected_cell = benchdb.load_benchmark_dataset(
                    dataset_type="train")

                if df_selected_cell is not None:

                    filter_col = [
                        "cell_index",
                        "cycle_index",
                        "discharge_capacity",
                        "voltage"]

                    # Drop true labels from the benchmarking dataset
                    # and filter for selected columns only
                    benchdb.drop_labels(
                        df_selected_cell,
                        filter_col)
            """
        # Drop the label from the benchmarking dataset
        df_selected_cell_no_label = df_selected_cell.drop(
            "outlier", axis=1).reset_index(drop=True)

        if filter_col is not None:
            df_selected_cell_no_label_filtered = df_selected_cell_no_label[
                filter_col].reset_index(drop=True)

            return df_selected_cell_no_label_filtered

        else:
            return df_selected_cell_no_label

    def get_true_outlier_cycle_index(
        self,
        df_selected_cell: pd.DataFrame) -> np.ndarray:
        """
        Extract true outlier labels from the benchmarking dataset.

        Args:
            df_selected_cell (pd.DataFrame): Cell cycling dataset based on
                selected cell index.

        Returns:
            np.ndarray: True outliers labels from the benchmarking dataset.

        Example:
            .. code-block::

                # Extract true outliers cycle index
                # from benchmarking dataset
                true_outlier_cycle_idx = benchdb.get_true_outlier_cycle_index(
                    df_selected_cell)
                print(f"True outlier cycle index: {true_outlier_cycle_idx}")
        """
        # Anomalous cycle has label = 1
        # Normal cycle has label = 0
        # true outliers from benchmarking dataset
        df_true_outlier = df_selected_cell[
            df_selected_cell["outlier"] == 1]

        # Get the cycle index of anomalous cycle
        true_outlier_cycle_index = df_true_outlier["cycle_index"].unique()

        return true_outlier_cycle_index


    def plot_cycle_data(
        self,
        df_selected_cell_without_labels: pd.DataFrame,
        true_outlier_cycle_index: list=None): # type: ignore
        """
        Visualize discharge voltage vs. capacity cycles for a cell.

        This function plots cycling data for the selected cell. If a list of
        true outlier cycle indices is provided, those cycles are highlighted
        and annotated on the plot. Otherwise, no annotations of anomalies will
        be shown. The figure is saved in the cell’s artifacts directory.

        Args:
            df_selected_cell_without_labels (pd.DataFrame): DataFrame
                containing discharge capacity, voltage, and cycle index for
                the selected cell (without labels).
            true_outlier_cycle_index (list, optional): List of cycle indices
                known to be anomalous. If None, cycles are plotted without
                outlier highlights. Defaults to None.

        Returns:
            matplotlib.axes.Axes: Axes object containing the cycle plot.

        Example:
            .. code-block::

                # Plot cell data with true anomalies
                # If the true outlier cycle index is not known,
                # cycling data will be plotted without labels
                benchdb.plot_cycle_data(
                    df_selected_cell_without_labels,
                    true_outlier_cycle_index)
        """
        # Reset any global style changes (e.g. from seaborn) before plotting
        bstyle.apply_style()

        if true_outlier_cycle_index is not None:
            # Anomalous cycle has label = 1
            # Normal cycle has label = 0
            # true outliers from benchmarking dataset
            df_true_outlier = df_selected_cell_without_labels[
                df_selected_cell_without_labels.cycle_index.isin(
                    true_outlier_cycle_index)]

            # Plot normal cycles with true outliers
            axplot = bviz.plot_cycle_data(
                xseries=(
                    df_selected_cell_without_labels["discharge_capacity"]),
                yseries=df_selected_cell_without_labels["voltage"],
                cycle_index_series=(
                    df_selected_cell_without_labels["cycle_index"]),
                xoutlier=df_true_outlier["discharge_capacity"],
                youtlier=df_true_outlier["voltage"])

            # Create textbox to annotate anomalous cycle
            textstr = '\n'.join((
                "Cycle index with anomalies:",
                f"{true_outlier_cycle_index}"))

            # properties for bbox
            props = dict(
                boxstyle='round',
                facecolor='wheat',
                alpha=0.5)

            # first 0.95 corresponds to the left right alignment starting
            # from left, second 0.95 corresponds to up down alignment
            # starting from bottom
            axplot.text(
                0.95, 0.95,
                textstr,
                transform=axplot.transAxes,
                fontsize=12,
                # ha means right alignment of the text
                ha="right", va='top',
                bbox=props)
        else:
            # Plot normal cycles without outliers
            axplot = bviz.plot_cycle_data(
                xseries=(
                    df_selected_cell_without_labels["discharge_capacity"]),
                yseries=df_selected_cell_without_labels["voltage"],
                cycle_index_series=(
                    df_selected_cell_without_labels["cycle_index"]))

        axplot.set_xlabel(
            r"Discharge capacity [Ah]",
            fontsize=14)
        axplot.set_ylabel(
            r"Discharge voltage [V]",
            fontsize=14)

        axplot.set_title(
            f"Cell {self._selected_cell_label}",
            fontsize=16)

        return axplot


    def load_features_db(
        self,
        db_features_filepath: Union[pathlib.PosixPath, str],
        dataset_type: str):
        """
        Load features for the selected cell from a DuckDB database.

        This function connects to a DuckDB database containing precomputed
        features for battery cells. It supports loading either training or
        test datasets, filters the data for the selected cell label, and
        returns the resulting feature DataFrame.

        Args:
            db_features_filepath (Union[pathlib.PosixPath, str]): Path to the
                DuckDB features database file.
            dataset_type (str): Type of dataset to load. Must be one of:
                - ``"train"``: Load training features from
                ``df_train_features_sv``.
                - ``"test"``: Load test features from
                ``df_test_features_sv``.

        Returns:
            pd.DataFrame: DataFrame containing features for the selected cell.

        Raises:
            AssertionError: If the selected cell label is not found in the
                database.

        Example:
            .. code-block::

                # Define the filepath to
                # ``train_features_severson_improved.db`` DuckDB instance.
                # osbad/database/train_features_severson_improved.db
                db_features_filepath = (
                    Path.cwd()
                    .parent.parent.parent
                    .joinpath(
                        "database",
                        "train_features_severson_improved.db"))

                # Load only the training features dataset
                df_features_per_cell = benchdb.load_features_db(
                    db_features_filepath,
                    dataset_type="train")

                unique_cycle_count = (
                    df_features_per_cell["cycle_index"].unique())
        """

        if os.path.exists(db_features_filepath):
            print("Features database is found in the given filepath.")


            # Create a DuckDB connection
            con = duckdb.connect(
                db_features_filepath,
                read_only=True)

            if dataset_type == "train":
                df_merge_features_train = con.execute(
                    "SELECT * FROM df_train_features_sv").fetchdf()
            elif dataset_type == "test":
                df_merge_features_train = con.execute(
                    "SELECT * FROM df_test_features_sv").fetchdf()

            # Filter dataset for specific selected cell only
            assert (self._selected_cell_label
                in df_merge_features_train["cell_index"].unique()), (
                f"{self._selected_cell_label} does not exist in database")

            df_features_per_cell = (df_merge_features_train[
                df_merge_features_train["cell_index"] ==
                self._selected_cell_label]
                .reset_index(drop=True))

            print(f"Features database is loaded.")
            print("*"*100)
            return df_features_per_cell

        else:
            print("Filepath is not valid. Please ensure that features "
                  + "database can be found in the given filepath.")
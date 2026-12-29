import os
import sqlite3
import tempfile
from pathlib import Path
from collections import OrderedDict

import pandas as pd

from PySide6.QtCore import (
    Qt,
    QAbstractTableModel,
    QModelIndex,
    QThread,
    Signal,
)
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QFileDialog,
    QTableView,
    QComboBox,
    QFrame,
    QMessageBox,
    QHeaderView,
    QAbstractItemView,
)

from src.ml.data_loader import (
    load_dataset,
    iter_dataset_chunks,
    detect_label_column,
)


# ---------------------------------------------------------
# Background dataset loader
# ---------------------------------------------------------

class DatasetLoadWorker(QThread):
    loaded = Signal(str, int, list, str)
    error = Signal(str)

    def __init__(self, file_path: str, parent=None):
        super().__init__(parent)
        self.file_path = file_path
        self.cache_path = None

    def run(self):
        try:
            fd, cache_path = tempfile.mkstemp(
                prefix="ai_network_dataset_",
                suffix=".sqlite",
            )
            os.close(fd)
            self.cache_path = cache_path

            connection = sqlite3.connect(cache_path)
            columns = []
            total_rows = 0
            table_created = False

            try:
                connection.execute("PRAGMA journal_mode=OFF")
                connection.execute("PRAGMA synchronous=OFF")

                for chunk in iter_dataset_chunks(
                    self.file_path,
                    chunksize=20_000,
                ):
                    if not table_created:
                        columns = [str(col) for col in chunk.columns]

                        if not columns:
                            raise ValueError("The dataset has no columns.")

                        sqlite_columns = [
                            f'"c{i}" TEXT'
                            for i in range(len(columns))
                        ]

                        connection.execute(
                            "CREATE TABLE dataset "
                            "(row_id INTEGER PRIMARY KEY AUTOINCREMENT, "
                            + ", ".join(sqlite_columns)
                            + ")"
                        )

                        table_created = True

                    placeholders = ", ".join(
                        ["?"] * len(columns)
                    )

                    insert_sql = (
                        f"INSERT INTO dataset "
                        f"({', '.join([f'c{i}' for i in range(len(columns))])}) "
                        f"VALUES ({placeholders})"
                    )

                    rows_to_insert = []

                    for row in chunk.itertuples(
                        index=False,
                        name=None,
                    ):
                        converted_row = []

                        for value in row:
                            if pd.isna(value):
                                converted_row.append(None)
                            else:
                                converted_row.append(str(value))

                        rows_to_insert.append(tuple(converted_row))

                    if rows_to_insert:
                        connection.executemany(
                            insert_sql,
                            rows_to_insert,
                        )
                        total_rows += len(rows_to_insert)

                    connection.commit()

# Handle a dataset that contains column headers but no rows.
                if not table_created:
                    empty_df = load_dataset(
                        self.file_path,
                        nrows=0,
                    )
                    columns = [str(col) for col in empty_df.columns]

                    if not columns:
                        raise ValueError(
                            "The dataset is empty or has no columns."
                        )
                        sqlite_columns = [
                        f'"c{i}" TEXT'
                        for i in range(len(columns))
                    ]

                    connection.execute(
                        "CREATE TABLE dataset "
                        "(row_id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        + ", ".join(sqlite_columns)
                        + ")"
                    )
                    connection.commit()

            finally:
                connection.close()

            preview = pd.DataFrame(columns=columns)
            label_column = detect_label_column(preview) or ""

            self.loaded.emit(
                cache_path,
                total_rows,
                columns,
                label_column,
            )

        except Exception as exc:
            if self.cache_path and os.path.exists(self.cache_path):
                try:
                    os.remove(self.cache_path)
                except OSError:
                    pass

            self.error.emit(str(exc))


# ---------------------------------------------------------
# Table model backed by SQLite
# ---------------------------------------------------------

class SQLiteDatasetModel(QAbstractTableModel):
    PAGE_SIZE = 500
    MAX_CACHED_PAGES = 6

    def __init__(
        self,
        database_path: str,
        total_rows: int,
        columns: list,
        parent=None,
    ):
        super().__init__(parent)

        self.database_path = database_path
        self.total_rows = total_rows
        self.columns = columns

        self.connection = sqlite3.connect(
            database_path,
            check_same_thread=False,
        )

        self.page_cache = OrderedDict()

    def rowCount(self, parent=QModelIndex()):
        if parent.isValid():
            return 0

        return self.total_rows

    def columnCount(self, parent=QModelIndex()):
        if parent.isValid():
            return 0

        return len(self.columns)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None

        if role != Qt.ItemDataRole.DisplayRole:
            return None

        row_number = index.row()
        column_number = index.column()

        page_number = row_number // self.PAGE_SIZE

        if page_number not in self.page_cache:
            self._load_page(page_number)

        page_rows = self.page_cache.get(page_number, [])

        position_in_page = row_number % self.PAGE_SIZE

        if position_in_page >= len(page_rows):
            return ""

        value = page_rows[position_in_page][column_number]

        return "" if value is None else str(value)

    def _load_page(self, page_number):
        offset = page_number * self.PAGE_SIZE

        column_sql = ", ".join(
            [f"c{i}" for i in range(len(self.columns))]
        )

        query = (
            f"SELECT {column_sql} FROM dataset "
            f"ORDER BY row_id LIMIT ? OFFSET ?"
        )

        cursor = self.connection.execute(
            query,
            (self.PAGE_SIZE, offset),
        )

        self.page_cache[page_number] = cursor.fetchall()

        self.page_cache.move_to_end(page_number)

        while len(self.page_cache) > self.MAX_CACHED_PAGES:
            self.page_cache.popitem(last=False)

    def headerData(
        self,
        section,
        orientation,
        role=Qt.ItemDataRole.DisplayRole,
    ):
        if role != Qt.ItemDataRole.DisplayRole:
            return None

        if orientation == Qt.Orientation.Horizontal:
            if 0 <= section < len(self.columns):
                return str(self.columns[section])

        if orientation == Qt.Orientation.Vertical:
            return str(section + 1)

        return None

    def flags(self, index):
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags

        return (
            Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsSelectable
        )

    def close(self):
        self.page_cache.clear()
        if self.connection:
            self.connection.close()
            self.connection = None


# ---------------------------------------------------------
# Dataset page
# ---------------------------------------------------------

class DatasetPage(QWidget):
    dataset_ready = Signal(str, object)

    def __init__(self, parent=None):
        super().__init__(parent)

        self.current_file = ""
        self.detected_label = None
        self.cache_path = None
        self.table_model = None
        self.worker = None

        self._build_ui()

    def _build_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(22, 22, 22, 22)
        main_layout.setSpacing(14)

        title = QLabel("DATASET CENTER")
        title.setStyleSheet(
            "font-size: 23px; font-weight: bold; color: #e5e7eb;"
        )

        subtitle = QLabel(
            "Load, inspect and explore your network traffic datasets."
        )
        subtitle.setStyleSheet(
            "font-size: 12px; color: #9ca3af;"
        )

        main_layout.addWidget(title)
        main_layout.addWidget(subtitle)

        # File selection row
        file_row = QHBoxLayout()

        self.file_label = QLabel("No dataset selected")
        self.file_label.setWordWrap(True)
        self.file_label.setStyleSheet(
            "color: #cbd5e1; padding: 8px; "
            "background: #111827; border-radius: 6px;"
        )

        self.choose_button = QPushButton("Choose Dataset")
        self.choose_button.setMinimumHeight(38)
        self.choose_button.clicked.connect(self.choose_dataset)

        file_row.addWidget(self.file_label, 1)
        file_row.addWidget(self.choose_button)

        main_layout.addLayout(file_row)

        # Information cards
        cards_row = QHBoxLayout()

        self.rows_value = self._create_info_card(
            cards_row,
            "TOTAL ROWS",
            "0",
        )

        self.columns_value = self._create_info_card(
            cards_row,
            "TOTAL COLUMNS",
            "0",
        )

        self.label_value = self._create_info_card(
            cards_row,
            "LABEL STATUS",
            "Not detected",
        )

        main_layout.addLayout(cards_row)

        # Label selection
        label_row = QHBoxLayout()

        label_title = QLabel("Label column:")
        label_title.setStyleSheet("color: #cbd5e1;")

        self.label_combo = QComboBox()
        self.label_combo.addItem("Auto detect", "AUTO")
        self.label_combo.setMinimumWidth(220)
        self.label_combo.currentIndexChanged.connect(
            self._on_label_changed
        )

        label_row.addWidget(label_title)
        label_row.addWidget(self.label_combo)
        label_row.addStretch()

        main_layout.addLayout(label_row)

        # Status
        self.status_label = QLabel(
            "Choose a dataset to begin."
        )
        self.status_label.setStyleSheet(
            "color: #94a3b8; padding: 4px;"
        )
        main_layout.addWidget(self.status_label)

        # Dataset table
        self.table = QTableView()
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )

        self.table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.table.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive
        )
        self.table.horizontalHeader().setDefaultSectionSize(150)

        self.table.verticalHeader().setDefaultSectionSize(25)
        self.table.setStyleSheet("""
            QTableView {
                background-color: #111827;
                alternate-background-color: #172033;
                color: #e5e7eb;
                gridline-color: #334155;
                border: 1px solid #334155;
                selection-background-color: #164e63;
                selection-color: white;
            }

            QHeaderView::section {
                background-color: #1e293b;
                color: #67e8f9;
                padding: 7px;
                border: 1px solid #334155;
                font-weight: bold;
            }
        """)

        main_layout.addWidget(self.table, 1)

    def _create_info_card(self, parent_layout, title, value):
        card = QFrame()
        card.setFrameShape(QFrame.Shape.StyledPanel)
        card.setStyleSheet("""
            QFrame {
                background-color: #111827;
                border: 1px solid #263449;
                border-radius: 8px;
            }
        """)

        card_layout = QVBoxLayout(card)

        title_label = QLabel(title)
        title_label.setStyleSheet(
            "color: #94a3b8; font-size: 10px; font-weight: bold;"
        )

        value_label = QLabel(value)
        value_label.setStyleSheet(
            "color: #67e8f9; font-size: 19px; font-weight: bold;"
        )

        card_layout.addWidget(title_label)
        card_layout.addWidget(value_label)

        parent_layout.addWidget(card)

        return value_label

    def choose_dataset(self):
        if self.worker and self.worker.isRunning():
            QMessageBox.information(
                self,
                "Dataset loading",
                "Please wait until the current dataset finishes loading.",
            )
            return

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Dataset",
            "",
            "Dataset Files (*.csv *.xlsx *.xls *.json)",
        )

        if not file_path:
            return

        self._start_loading(file_path)

    def _start_loading(self, file_path):
        self.choose_button.setEnabled(False)
        self.status_label.setText(
            "Loading dataset into the table cache..."
        )

        self.file_label.setText(Path(file_path).name)

        self.worker = DatasetLoadWorker(file_path, self)
        self.worker.loaded.connect(self._on_dataset_loaded)
        self.worker.error.connect(self._on_loading_error)
        self.worker.finished.connect(self._on_worker_finished)

        self.worker.start()

    def _on_dataset_loaded(
        self,
        cache_path,
        total_rows,
        columns,
        label_column,
    ):
        self._close_current_model()

        self.current_file = self.worker.file_path
        self.cache_path = cache_path
        self.detected_label = label_column or None

        self.table_model = SQLiteDatasetModel(
            cache_path,
            total_rows,
            columns,
            self,
        )

        self.table.setModel(self.table_model)

        self.rows_value.setText(f"{total_rows:,}")
        self.columns_value.setText(str(len(columns)))

        if self.detected_label:
            self.label_value.setText("Detected")
        else:
            self.label_value.setText("Not detected")

        self.label_combo.blockSignals(True)
        self.label_combo.clear()
        self.label_combo.addItem("Auto detect", "AUTO")

        for column in columns:
            self.label_combo.addItem(str(column), str(column))

        self.label_combo.setCurrentIndex(0)

        if self.detected_label:
            index = self.label_combo.findData(self.detected_label)
            if index >= 0:
                self.label_combo.setCurrentIndex(index)

        self.label_combo.blockSignals(False)

        self.status_label.setText(
            f"Loaded {total_rows:,} rows and {len(columns)} columns. "
            "Use both scrollbars to explore the complete dataset."
        )

        self._emit_dataset_ready()
    def _on_loading_error(self, message):
        self.status_label.setText("Dataset loading failed.")

        QMessageBox.critical(
            self,
            "Dataset Error",
            message,
        )

    def _on_worker_finished(self):
        self.choose_button.setEnabled(True)
        self.worker = None

    def _on_label_changed(self, index):
        if self.current_file:
            self._emit_dataset_ready()

    def _emit_dataset_ready(self):
        selected = self.label_combo.currentData()

        if selected == "AUTO":
            selected = self.detected_label

        self.dataset_ready.emit(
            self.current_file,
            selected,
        )

    def _close_current_model(self):
        if self.table_model:
            self.table.setModel(None)
            self.table_model.close()
            self.table_model.deleteLater()
            self.table_model = None

        if self.cache_path and os.path.exists(self.cache_path):
            try:
                os.remove(self.cache_path)
            except OSError:
                pass

        self.cache_path = None

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.worker.wait()

        self._close_current_model()
        super().closeEvent(event)
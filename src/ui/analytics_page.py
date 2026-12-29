"""Professional dataset-driven Analytics Dashboard."""

from pathlib import Path

from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import (
    QPainter,
    QPen,
    QFont,
    QColor,
    QBrush,
)
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QComboBox,
    QFrame,
    QGridLayout,
    QDialog,
    QScrollArea,
    QSizePolicy,
)


BACKGROUND = "#0a1220"
PANEL = "#101e30"
PANEL_LIGHT = "#162840"
BORDER = "#29435f"
TEXT = "#edf5ff"
MUTED = "#91a6bf"

PALETTE = [
    "#27c5d9",
    "#47d7a2",
    "#a78bfa",
    "#ffb454",
    "#f472b6",
    "#60a5fa",
    "#fb7185",
    "#a3e635",
    "#22d3ee",
    "#c084fc",
]


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0


class ChartDialog(QDialog):
    """Reusable enlarged chart window."""

    def __init__(self, title, chart, parent=None):
        super().__init__(parent)

        self.setWindowTitle(title)
        self.resize(1100, 760)
        self.setStyleSheet(
            f"QDialog {{ background: {BACKGROUND}; color: {TEXT}; }}"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)

        chart.setParent(self)
        chart.expandable = False
        chart.setMinimumSize(850, 600)
        layout.addWidget(chart, 1)

        close_button = QPushButton("Close")
        close_button.setFixedHeight(40)
        close_button.clicked.connect(self.accept)
        layout.addWidget(close_button)


class BarChart(QWidget):
    """Colorful Qt-native bar chart with double-click enlargement."""

    def __init__(
        self,
        title="",
        labels=None,
        values=None,
        parent=None,
        expandable=True,
        empty_message="No chart data available",
    ):
        super().__init__(parent)

        self.title = title
        self.labels = labels or []
        self.values = values or []
        self.expandable = expandable
        self.empty_message = empty_message

        self.setMinimumHeight(310)
        self.setMinimumWidth(320)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        if expandable:
            self.setToolTip("Double-click to enlarge this chart")

    def set_data(
        self,
        title,
        labels=None,
        values=None,
        empty_message=None,
    ):
        self.title = title
        self.labels = labels or []
        self.values = values or []

        if empty_message is not None:
            self.empty_message = empty_message

        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        painter.fillRect(self.rect(), QColor(PANEL))

        title_font = QFont()
        title_font.setPointSize(11)
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.setPen(QColor(TEXT))
        painter.drawText(18, 28, self.title)

        valid_values = [
            _number(value)
            for value in self.values
        ]

        if not valid_values or not any(
            value > 0 for value in valid_values
        ):
            painter.setPen(QColor(MUTED))
            painter.drawText(
                self.rect().adjusted(15, 40, -15, -15),
                Qt.AlignmentFlag.AlignCenter,
                self.empty_message,
            )
            return

        left = 55
        right = self.width() - 22
        top = 65
        bottom = self.height() - 85

        chart_width = max(1, right - left)
        chart_height = max(1, bottom - top)

        max_value = max(valid_values) or 1
        count = len(valid_values)
        slot = chart_width / count
        bar_width = max(5, min(48, slot * 0.58))

        painter.setPen(QPen(QColor(BORDER), 1))
        for step in range(5):
            y = bottom - (chart_height * step / 4)
            painter.drawLine(
                left,
                int(y),
                right,
                int(y),
            )

        painter.setPen(QColor(MUTED))
        small_font = QFont()
        small_font.setPointSize(8)
        painter.setFont(small_font)

        for index, value in enumerate(valid_values):
            height = (
                value / max_value
            ) * (chart_height - 18)

            x = left + index * slot + (
                slot - bar_width
            ) / 2

            y = bottom - height

            color = QColor(PALETTE[index % len(PALETTE)])

            painter.setBrush(QBrush(color))
            painter.setPen(Qt.PenStyle.NoPen)

            painter.drawRoundedRect(
                QRectF(
                    x,
                    y,
                    bar_width,
                    max(2, height),
                ),
                5,
                5,
            )

            painter.setPen(QColor(TEXT))
            painter.drawText(
                int(x - 12),
                int(max(top - 4, y - 22)),
                int(bar_width + 24),
                20,
                Qt.AlignmentFlag.AlignCenter,
                f"{value:.3g}",
            )

            label = (
                str(self.labels[index])
                if index < len(self.labels)
                else str(index + 1)
            )

            if len(label) > 17:
                label = label[:16] + "…"

            painter.setPen(QColor("#b9cadd"))
            painter.drawText(
                int(left + index * slot),
                bottom + 10,
                int(slot),
                55,
                Qt.AlignmentFlag.AlignHCenter
                | Qt.AlignmentFlag.AlignTop,
                label,
            )

    def mouseDoubleClickEvent(self, event):
        if not self.expandable:
            return

        enlarged = BarChart(
            self.title,
            self.labels,
            self.values,
            expandable=False,
            empty_message=self.empty_message,
        )

        dialog = ChartDialog(
            self.title or "Chart",
            enlarged,
            self,
        )
        dialog.exec()
        event.accept()


class ConfusionMatrixChart(QWidget):
    """Colorful confusion matrix with enlargement."""

    def __init__(
        self,
        labels=None,
        matrix=None,
        parent=None,
        expandable=True,
    ):
        super().__init__(parent)

        self.labels = labels or []
        self.matrix = matrix or []
        self.expandable = expandable

        self.setMinimumHeight(310)
        self.setMinimumWidth(320)

        if expandable:
            self.setToolTip("Double-click to enlarge this matrix")

    def set_data(self, labels=None, matrix=None):
        self.labels = labels or []
        self.matrix = matrix or []
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(PANEL))

        font = QFont()
        font.setPointSize(11)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(TEXT))
        painter.drawText(18, 28, "Confusion Matrix")

        if not self.matrix or not self.labels:
            painter.setPen(QColor(MUTED))
            painter.drawText(
                self.rect().adjusted(15, 40, -15, -15),
                Qt.AlignmentFlag.AlignCenter,
                "Confusion matrix unavailable",
            )
            return

        rows = len(self.matrix)
        cols = min(
            len(self.matrix[0]),
            len(self.labels),
        )

        if not rows or not cols:
            return

        available_width = self.width() - 125
        available_height = self.height() - 105
        cell_width = min(
            110,
            available_width / cols,
        )
        cell_height = min(
            72,
            available_height / rows,
        )

        start_x = 105
        start_y = 80

        max_value = max(
            (
                _number(value)
                for row in self.matrix
                for value in row[:cols]
            ),
            default=1,
        ) or 1

        small_font = QFont()
        small_font.setPointSize(8)
        painter.setFont(small_font)

        for col in range(cols):
            label = str(self.labels[col])

            if len(label) > 12:
                label = label[:11] + "…"

            painter.setPen(QColor("#b9cadd"))
            painter.drawText(
                int(start_x + col * cell_width),
                55,
                int(cell_width),
                22,
                Qt.AlignmentFlag.AlignCenter,
                label,
            )

        for row in range(min(rows, len(self.labels))):
            label = str(self.labels[row])

            if len(label) > 12:
                label = label[:11] + "…"

            y = int(start_y + row * cell_height)

            painter.setPen(QColor("#b9cadd"))
            painter.drawText(
                5,
                y,
                95,
                int(cell_height),
                Qt.AlignmentFlag.AlignCenter,
                label,
            )

            for col in range(cols):
                value = _number(self.matrix[row][col])
                intensity = min(1.0, value / max_value)

                color = QColor(
                    int(18 + 25 * intensity),
                    int(55 + 145 * intensity),
                    int(75 + 140 * intensity),
                )

                x = int(start_x + col * cell_width)

                painter.setBrush(QBrush(color))
                painter.setPen(QPen(QColor(BORDER), 1))

                painter.drawRoundedRect(
                    x,
                    y,
                    max(1, int(cell_width - 4)),
                    max(1, int(cell_height - 4)),
                    5,
                    5,
                )

                painter.setPen(QColor("#ffffff"))
                painter.drawText(
                    x,
                    y,
                    int(cell_width - 4),
                    int(cell_height - 4),
                    Qt.AlignmentFlag.AlignCenter,
                    f"{value:g}",
                )

    def mouseDoubleClickEvent(self, event):
        if not self.expandable:
            return

        enlarged = ConfusionMatrixChart(
            self.labels,
            self.matrix,
            expandable=False,
        )

        dialog = ChartDialog(
            "Confusion Matrix",
            enlarged,
            self,
        )
        dialog.exec()
        event.accept()


class CorrelationChart(QWidget):
    """Correlation heatmap with an enlarged view."""

    def __init__(
        self,
        labels=None,
        values=None,
        parent=None,
        expandable=True,
    ):
        super().__init__(parent)

        self.labels = labels or []
        self.values = values or []
        self.expandable = expandable

        self.setMinimumHeight(330)
        self.setMinimumWidth(320)

        if expandable:
            self.setToolTip("Double-click to enlarge correlation heatmap")

    def set_data(self, labels=None, values=None):
        self.labels = labels or []
        self.values = values or []
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(PANEL))

        font = QFont()
        font.setPointSize(11)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(TEXT))
        painter.drawText(18, 28, "Correlation Heatmap")
        if not self.values or not self.labels:
            painter.setPen(QColor(MUTED))
            painter.drawText(
                self.rect().adjusted(15, 40, -15, -15),
                Qt.AlignmentFlag.AlignCenter,
                "Correlation data unavailable",
            )
            return

        count = min(len(self.labels), len(self.values))

        left = 110
        top = 78

        cell_size = min(
            45,
            max(
                14,
                min(
                    (self.width() - left - 20) / count,
                    (self.height() - top - 20) / count,
                ),
            ),
        )

        font = QFont()
        font.setPointSize(7)
        painter.setFont(font)

        for row in range(count):
            label = str(self.labels[row])
            if len(label) > 13:
                label = label[:12] + "…"

            y = int(top + row * cell_size)

            painter.setPen(QColor("#b9cadd"))
            painter.drawText(
                5,
                y,
                100,
                int(cell_size),
                Qt.AlignmentFlag.AlignVCenter
                | Qt.AlignmentFlag.AlignRight,
                label,
            )

            for col in range(
                min(count, len(self.values[row]))
            ):
                value = max(
                    -1.0,
                    min(1.0, _number(self.values[row][col])),
                )

                if value >= 0:
                    color = QColor(
                        int(20 + 30 * (1 - value)),
                        int(65 + 150 * value),
                        int(100 + 100 * value),
                    )
                else:
                    intensity = abs(value)
                    color = QColor(
                        int(90 + 155 * intensity),
                        int(55 + 30 * (1 - intensity)),
                        int(75 + 35 * (1 - intensity)),
                    )

                x = int(left + col * cell_size)

                painter.setBrush(QBrush(color))
                painter.setPen(QPen(QColor(BACKGROUND), 1))

                painter.drawRect(
                    x,
                    y,
                    max(1, int(cell_size - 2)),
                    max(1, int(cell_size - 2)),
                )

                if cell_size >= 28:
                    painter.setPen(QColor("#ffffff"))
                    painter.drawText(
                        x,
                        y,
                        int(cell_size - 2),
                        int(cell_size - 2),
                        Qt.AlignmentFlag.AlignCenter,
                        f"{value:.1f}",
                    )

        legend_y = int(top + count * cell_size + 12)
        painter.setPen(QColor(MUTED))
        painter.drawText(
            left,
            legend_y,
            self.width() - left - 10,
            20,
            Qt.AlignmentFlag.AlignLeft,
            "Blue/Green: positive     Red: negative",
        )

    def mouseDoubleClickEvent(self, event):
        if not self.expandable:
            return

        enlarged = CorrelationChart(
            self.labels,
            self.values,
            expandable=False,
        )

        dialog = ChartDialog(
            "Correlation Heatmap",
            enlarged,
            self,
        )
        dialog.exec()
        event.accept()


class AnalyticsPage(QWidget):
    """Live analytics for the currently selected dataset."""

    def __init__(self):
        super().__init__()

        self.current_dataset_path = None
        self.current_label_column = None
        self.current_report = {}

        self.setStyleSheet(f"""
            QWidget {{
                color: {TEXT};
                font-family: Segoe UI;
            }}

            QLabel#PageTitle {{
                color: #f1f6fc;
                font-size: 23pt;
                font-weight: 800;
            }}

            QLabel#Muted {{
                color: {MUTED};
                font-size: 10pt;
            }}
[12/25/2026 5:40 AM] Lanya: QLabel#SectionTitle {{
                color: #55d9e8;
                font-size: 14pt;
                font-weight: 700;
                padding-top: 8px;
            }}

            QFrame#AnalyticsCard {{
                background: {PANEL};
                border: 1px solid {BORDER};
                border-radius: 12px;
            }}

            QPushButton, QComboBox {{
                background: {PANEL_LIGHT};
                color: {TEXT};
                border: 1px solid {BORDER};
                border-radius: 7px;
                padding: 9px 12px;
            }}

            QPushButton:hover {{
                background: #203c59;
                border-color: #27c5d9;
            }}

            QComboBox QAbstractItemView {{
                background: {PANEL};
                color: {TEXT};
                selection-background-color: #24516d;
            }}

            QScrollArea {{
                border: none;
                background: {BACKGROUND};
            }}
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        header = QHBoxLayout()

        title = QLabel("Analytics Dashboard")
        title.setObjectName("PageTitle")
        header.addWidget(title)
        header.addStretch()

        self.status_label = QLabel("WAITING FOR DATA")
        self.status_label.setStyleSheet(
            "color: #ffb454; font-weight: bold; padding: 8px;"
        )
        header.addWidget(self.status_label)

        root.addLayout(header)

        description = QLabel(
            "Advanced dataset intelligence • Model performance "
            "• Feature analysis • Correlation"
        )
        description.setObjectName("Muted")
        description.setWordWrap(True)
        root.addWidget(description)

        self.dataset_label = QLabel(
            "No dataset selected. Choose one in Dataset Center."
        )
        self.dataset_label.setObjectName("Muted")
        self.dataset_label.setWordWrap(True)
        root.addWidget(self.dataset_label)

        self.summary_label = QLabel(
            "Select a dataset and run ML analysis."
        )
        self.summary_label.setObjectName("Muted")
        self.summary_label.setWordWrap(True)
        root.addWidget(self.summary_label)

        self.content = QWidget()
        self.content.setStyleSheet(
            f"background: {BACKGROUND};"
        )

        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(4, 8, 4, 16)
        self.content_layout.setSpacing(16)

        self.stats_grid = QGridLayout()
        self.stats_grid.setSpacing(12)
        self.content_layout.addLayout(self.stats_grid)

        self._add_section("MODEL PERFORMANCE")

        self.metrics_chart = BarChart(
            "Model Performance (%)",
            empty_message="Classification metrics unavailable",
        )

        self._add_section("DATASET INTELLIGENCE")

        self.distribution_chart = BarChart(
            "Class / Anomaly Distribution"
        )

        self.feature_chart = BarChart(
            "Feature Importance",
            empty_message="Feature importance unavailable",
        )

        self.matrix_chart = ConfusionMatrixChart()
        self.correlation_chart = CorrelationChart()

        self.score_chart = BarChart(
            "Anomaly Score Distribution",
        )

        self.score_chart.hide()

        charts_grid = QGridLayout()
        charts_grid.setSpacing(14)

        charts_grid.addWidget(self.metrics_chart, 0, 0)
        charts_grid.addWidget(self.distribution_chart, 0, 1)
        charts_grid.addWidget(self.feature_chart, 1, 0)
        charts_grid.addWidget(self.matrix_chart, 1, 1)
        charts_grid.addWidget(self.correlation_chart, 2, 0, 1, 2)
        charts_grid.addWidget(self.score_chart, 3, 0, 1, 2)

        self.content_layout.addLayout(charts_grid)
        self.matrix_note = QLabel("")
        self.matrix_note.setObjectName("Muted")
        self.matrix_note.setWordWrap(True)
        self.content_layout.addWidget(self.matrix_note)

        self._add_section("DATASET COLUMN EXPLORER")

        column_row = QHBoxLayout()

        column_row.addWidget(QLabel("Select dataset column:"))

        self.column_combo = QComboBox()
        self.column_combo.currentIndexChanged.connect(
            self._show_column_chart
        )

        column_row.addWidget(self.column_combo, 1)
        self.content_layout.addLayout(column_row)

        self.column_chart = BarChart(
            "Column Distribution",
        )
        self.content_layout.addWidget(self.column_chart)

        self.column_info = QLabel(
            "Column statistics will appear here."
        )
        self.column_info.setObjectName("Muted")
        self.column_info.setWordWrap(True)
        self.content_layout.addWidget(self.column_info)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.content)

        root.addWidget(scroll, 1)

    def _add_section(self, text):
        label = QLabel(text)
        label.setObjectName("SectionTitle")
        self.content_layout.addWidget(label)

    def _clear_stats(self):
        while self.stats_grid.count():
            item = self.stats_grid.takeAt(0)
            widget = item.widget()

            if widget:
                widget.deleteLater()

    def _add_stat(self, row, column, title, value, accent):
        card = QFrame()
        card.setObjectName("AnalyticsCard")
        card.setMinimumHeight(105)

        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        name = QLabel(title)
        name.setObjectName("Muted")
        name.setWordWrap(True)

        number = QLabel(str(value))
        number.setStyleSheet(
            f"font-size: 19pt; font-weight: bold; color: {accent};"
        )
        number.setWordWrap(True)

        layout.addWidget(name)
        layout.addWidget(number)
        layout.addStretch()

        self.stats_grid.addWidget(card, row, column)

    def _clear_charts(self):
        self.metrics_chart.set_data(
            "Model Performance (%)",
            empty_message="Classification metrics unavailable",
        )

        self.distribution_chart.set_data(
            "Class / Anomaly Distribution"
        )

        self.feature_chart.set_data(
            "Feature Importance",
            empty_message="Feature importance unavailable",
        )

        self.matrix_chart.set_data()
        self.correlation_chart.set_data()

        self.score_chart.set_data(
            "Anomaly Score Distribution"
        )
        self.score_chart.hide()

        self.matrix_note.setText("")
        self.column_info.setText(
            "Column statistics will appear here."
        )

        self.column_combo.blockSignals(True)
        self.column_combo.clear()
        self.column_combo.blockSignals(False)

        self.column_chart.set_data(
            "Column Distribution"
        )

    def set_dataset(self, path: str, label_column=None):
        """Called when Dataset Center selects a new dataset."""

        self.current_dataset_path = str(path)
        self.current_label_column = label_column or None
        self.current_report = {}

        self.dataset_label.setText(
            f"SELECTED DATASET: {Path(path).name}"
        )

        self.summary_label.setText(
            "Dataset selected. Run ML Workbench to generate analytics."
        )

        self.status_label.setText("DATASET SELECTED")
        self.status_label.setStyleSheet(
            "color: #ffb454; font-weight: bold; padding: 8px;"
        )

        self._clear_stats()
        self._clear_charts()

    def set_analysis_result(self, summary):
        """Called when ML Workbench completes successfully."""

        if not isinstance(summary, dict):
            return

        result_path = summary.get("source_file")
        if self.current_dataset_path and result_path:
            try:
                current = Path(
                    self.current_dataset_path
                ).resolve()

                completed = Path(result_path).resolve()

                if current != completed:
                    return

            except (OSError, ValueError):
                return

        self.current_report = summary

        self.status_label.setText("ANALYSIS COMPLETE")
        self.status_label.setStyleSheet(
            "color: #47d7a2; font-weight: bold; padding: 8px;"
        )

        self._update_summary()
        self._update_column_list()
        self._update_ml_results()

    def refresh(self):
        """Refresh the current live dashboard."""

        if self.current_report:
            self._update_summary()
            self._update_ml_results()

    def _update_summary(self):
        report = self.current_report

        self._clear_stats()

        rows = report.get("rows", 0)
        columns = report.get("columns", 0)
        test_rows = report.get("test_rows", 0)
        task = report.get("task", "Unknown")

        name = report.get(
            "dataset_name",
            Path(report.get("source_file", "Unknown")).name,
        )

        overview = report.get("dataset_overview", {})

        self.dataset_label.setText(
            f"DATASET: {name}"
        )

        self.summary_label.setText(
            f"Task: {task.replace('_', ' ').title()} "
            f"  •  Label: {report.get('label_column') or 'Not provided'}"
        )

        values = [
            ("Dataset Rows", rows, "#27c5d9"),
            ("Dataset Columns", columns, "#47d7a2"),
            ("Test Rows", test_rows, "#a78bfa"),
            (
                "Numeric Columns",
                overview.get("numeric_columns", "—"),
                "#60a5fa",
            ),
            (
                "Categorical Columns",
                overview.get("categorical_columns", "—"),
                "#ffb454",
            ),
            (
                "Missing Cells",
                overview.get("missing_cells", "—"),
                "#f472b6",
            ),
        ]

        for index, (title, value, accent) in enumerate(values):
            self._add_stat(
                index // 3,
                index % 3,
                title,
                value,
                accent,
            )

        if task == "classification":
            metrics = report.get("metrics", {})
            accuracy = metrics.get("accuracy")

            if isinstance(accuracy, (int, float)):
                self._add_stat(
                    2,
                    0,
                    "Test Accuracy",
                    f"{accuracy * 100:.2f}%",
                    "#47d7a2",
                )

            f1 = metrics.get("f1_macro")

            if isinstance(f1, (int, float)):
                self._add_stat(
                    2,
                    1,
                    "Macro F1 Score",
                    f"{f1 * 100:.2f}%",
                    "#27c5d9",
                )

        else:
            anomaly_counts = report.get("anomaly_counts", {})
            anomaly_total = sum(
                _number(value)
                for key, value in anomaly_counts.items()
                if str(key).lower() not in ("normal", "0", "false")
            )

            self._add_stat(
                2,
                0,
                "Predicted Anomalies",
                int(anomaly_total),
                "#ffb454",
            )

    def _update_column_list(self):
        self.column_combo.blockSignals(True)
        self.column_combo.clear()

        profiles = self.current_report.get(
            "column_profiles",
            [],
        )

        for profile in profiles:
            self.column_combo.addItem(
                profile.get("name", "Unnamed column"),
                profile,
            )
            self.column_combo.blockSignals(False)

        if profiles:
            self.column_combo.setCurrentIndex(0)
            self._show_column_chart()
        else:
            self.column_chart.set_data(
                "Dataset Column Distribution"
            )

    def _show_column_chart(self, index=None):
        profile = self.column_combo.currentData()

        if not profile:
            return

        name = profile.get("name", "Column")
        kind = profile.get("kind", "unknown")

        title = (
            f"{name} — "
            f"{'Numeric Distribution' if kind == 'numeric' else 'Category Distribution'}"
        )

        self.column_chart.set_data(
            title,
            profile.get("chart_labels", []),
            profile.get("chart_values", []),
        )

        statistics = profile.get("statistics", {})

        if statistics:
            self.column_info.setText(
                f"Type: {profile.get('dtype')}  •  "
                f"Missing: {profile.get('missing_count')}  •  "
                f"Unique: {profile.get('unique_count')}  •  "
                f"Minimum: {statistics.get('minimum')}  •  "
                f"Maximum: {statistics.get('maximum')}  •  "
                f"Mean: {statistics.get('mean')}  •  "
                f"Median: {statistics.get('median')}"
            )
        else:
            self.column_info.setText(
                f"Type: {profile.get('dtype')}  •  "
                f"Missing: {profile.get('missing_count')}  •  "
                f"Unique: {profile.get('unique_count')}"
            )

    def _update_ml_results(self):
        report = self.current_report

        if report.get("task") == "classification":
            self._show_classification_results(report)
        else:
            self._show_anomaly_results(report)

        self._update_correlation(report)

    def _update_correlation(self, report):
        correlation = report.get("correlation", {})

        if correlation.get("available"):
            self.correlation_chart.set_data(
                correlation.get("labels", []),
                correlation.get("values", []),
            )
        else:
            self.correlation_chart.set_data()

    def _show_classification_results(self, report):
        metrics = report.get("metrics", {})

        metric_names = [
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
        ]

        labels = []
        values = []

        for name in metric_names:
            value = metrics.get(name)

            if isinstance(value, (int, float)):
                labels.append(
                    name.replace("_", " ").title()
                )
                values.append(float(value) * 100)

        self.metrics_chart.set_data(
            "Model Performance (%)",
            labels,
            values,
            empty_message="Classification metrics unavailable",
        )

        distribution = report.get(
            "class_distribution",
            {},
        )

        self.distribution_chart.set_data(
            "Actual Dataset Class Distribution",
            distribution.get("labels", []),
            distribution.get("values", []),
        )

        importance = report.get(
            "feature_importance",
            {},
        )

        items = importance.get("items", [])

        self.feature_chart.set_data(
            "Feature Importance",
            [item["feature"] for item in items],
            [item["importance"] for item in items],
            empty_message=importance.get(
                "reason",
                "Feature importance unavailable",
            ),
        )

        self.matrix_chart.set_data(
            metrics.get("labels", []),
            metrics.get("confusion_matrix", []),
        )

        self.matrix_note.setText(
            "Classification metrics and confusion matrix "
            "are calculated from real test predictions."
        )

        self.score_chart.hide()
        
    def _show_anomaly_results(self, report):
        self.metrics_chart.set_data(
            "Model Performance",
            empty_message=(
                "Unavailable: ground-truth labels are not provided."
            ),
        )

        distribution = report.get(
            "anomaly_distribution",
            {},
        )

        self.distribution_chart.set_data(
            "Predicted Anomaly Distribution",
            distribution.get("labels", []),
            distribution.get("values", []),
        )

        importance = report.get(
            "feature_importance",
            {},
        )

        items = importance.get("items", [])

        self.feature_chart.set_data(
            "Feature Importance",
            [item["feature"] for item in items],
            [item["importance"] for item in items],
            empty_message=importance.get(
                "reason",
                "Feature importance unavailable",
            ),
        )

        self.matrix_chart.set_data()

        self.matrix_note.setText(
            report.get(
                "anomaly_note",
                "Anomaly predictions are not confirmed attacks. "
                "Classification metrics require ground-truth labels.",
            )
        )

        score_distribution = report.get(
            "anomaly_score_distribution",
            {},
        )

        self.score_chart.set_data(
            "Anomaly Score Distribution",
            score_distribution.get("labels", []),
            score_distribution.get("values", []),
        )

        self.score_chart.show()
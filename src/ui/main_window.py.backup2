"""Main window and live intelligence overview for AI Network Doctor."""

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from src.ui.dataset_page import DatasetPage
from src.ui.ml_page import MLPage
from src.ui.network_diagnostics_page import NetworkDiagnosticsPage
from src.ui.assistant_page import AssistantPage
from src.ui.analytics_page import AnalyticsPage


APP_STYLE = """
QMainWindow, QWidget {
    background: #081321;
    color: #e8f1fc;
    font-family: Segoe UI;
}
QFrame#Sidebar {
    background: #0d1b2c;
    border-right: 1px solid #1c3550;
}
QLabel#Brand {
    color: #55d9ee;
    font-size: 17pt;
    font-weight: 900;
}
QLabel#SubBrand, QLabel#Muted {
    color: #8ca5c1;
    font-size: 8pt;
}
QLabel#PageTitle {
    color: #f3f8ff;
    font-size: 23pt;
    font-weight: 850;
}
QPushButton {
    background: #142840;
    color: #dce9f7;
    border: 1px solid #25425f;
    border-radius: 9px;
    padding: 11px 13px;
    text-align: left;
    font-weight: 600;
}
QPushButton:hover {
    background: #1b3855;
    border-color: #42c7df;
}
QPushButton:checked {
    background: #12445b;
    border-color: #43d4e8;
    color: white;
}
QFrame#Hero {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 #102b49, stop:0.55 #123b58, stop:1 #17264b);
    border: 1px solid #286080;
    border-radius: 18px;
}
QFrame#MetricCard, QFrame#Panel {
    background: #101f32;
    border: 1px solid #203b57;
    border-radius: 14px;
}
QFrame#MetricCard:hover, QFrame#Panel:hover {
    border-color: #2c7894;
}
QLabel#HeroEyebrow {
    color: #65dff0;
    font-size: 9pt;
    font-weight: 800;
    letter-spacing: 1px;
}
QLabel#HeroTitle {
    color: #ffffff;
    font-size: 22pt;
    font-weight: 900;
}
QLabel#HeroText {
    color: #bfd4e9;
    font-size: 9pt;
}
QLabel#MetricTitle {
    color: #8ea9c5;
    font-size: 8pt;
    font-weight: 800;
}
QLabel#MetricValue {
    color: #f4f8ff;
    font-size: 19pt;
    font-weight: 850;
}
QLabel#PanelTitle {
    color: #eaf4ff;
    font-size: 11pt;
    font-weight: 800;
}
QLabel#PanelText {
    color: #a8bdd3;
    font-size: 9pt;
}
QLabel#Accent {
    color: #55d9ee;
    font-weight: 800;
}
QLabel#Good {
    color: #5be0b0;
    font-weight: 800;
}
QLabel#Warning {
    color: #ffc66d;
    font-weight: 800;
}
QScrollArea {
    border: none;
    background: transparent;
}
"""


def _as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _find_value(data: dict, names: tuple[str, ...], default=None):
    """Find a useful field at the top level or one nested level down."""
    for name in names:
        if name in data and data[name] is not None:
            return data[name]
    for value in data.values():
        if isinstance(value, dict):
            for name in names:
                if name in value and value[name] is not None:
                    return value[name]
    return default


def _format_number(value: Any) -> str:
    try:
        number = float(value)
        if number.is_integer():
            return f"{int(number):,}"
        return f"{number:,.3f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return "—"


class MetricCard(QFrame):
    def __init__(self, title: str, value: str, note: str, accent: str):
        super().__init__()
        self.setObjectName("MetricCard")
        self.setMinimumHeight(118)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(7)

        self.title_label = QLabel(title.upper())
        self.title_label.setObjectName("MetricTitle")
        self.value_label = QLabel(value)
        self.value_label.setObjectName("MetricValue")
        self.note_label = QLabel(note)
        self.note_label.setObjectName("PanelText")
        self.note_label.setWordWrap(True)

        self.value_label.setStyleSheet(f"color: {accent};")
        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)
        layout.addWidget(self.note_label)
        layout.addStretch()

    def set_value(self, value: str, note: str | None = None):
        self.value_label.setText(value)
        if note is not None:
            self.note_label.setText(note)


class OverviewPage(QWidget):
    """Overview populated only from the selected dataset and actual ML output."""

    def __init__(self):
        super().__init__()
        self.dataset_path: str | None = None
        self.dataset_label: Any = None
        self.analysis_result: dict = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        self.body_layout = QVBoxLayout(body)
        self.body_layout.setContentsMargins(4, 4, 8, 16)
        self.body_layout.setSpacing(15)
        scroll.setWidget(body)
        root.addWidget(scroll)

        hero = QFrame()
        hero.setObjectName("Hero")
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(24, 22, 24, 22)
        hero_layout.setSpacing(18)

        hero_text = QVBoxLayout()
        eyebrow = QLabel("INTELLIGENT NETWORK OPERATIONS CENTER")
        eyebrow.setObjectName("HeroEyebrow")
        title = QLabel("AI Network Doctor")
        title.setObjectName("HeroTitle")
        subtitle = QLabel(
            "A unified view of network diagnostics, dataset intelligence "
            "and machine-learning results."
        )
        subtitle.setObjectName("HeroText")
        subtitle.setWordWrap(True)
        hero_text.addWidget(eyebrow)
        hero_text.addWidget(title)
        hero_text.addWidget(subtitle)

        self.mode_badge = QLabel("●  LOCAL MODE  •  OFFLINE-READY")
        self.mode_badge.setObjectName("Good")
        self.mode_badge.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        hero_layout.addLayout(hero_text, 1)
        hero_layout.addWidget(self.mode_badge, 0, Qt.AlignTop)
        self.body_layout.addWidget(hero)

        self.cards_grid = QGridLayout()
        self.cards_grid.setHorizontalSpacing(12)
        self.cards_grid.setVerticalSpacing(12)
        self.dataset_card = MetricCard(
            "Selected dataset", "Not selected", "Choose a file in Dataset Center.", "#5bd8ee"
        )
        self.rows_card = MetricCard("Dataset rows", "—", "Waiting for dataset information.", "#75b8ff")
        self.columns_card = MetricCard("Dataset columns", "—", "Waiting for dataset information.", "#a99bff")
        self.analysis_card = MetricCard("Analysis mode", "Not run", "Run the ML Workbench.", "#5be0b0")
        for index, card in enumerate(
            (self.dataset_card, self.rows_card, self.columns_card, self.analysis_card)
        ):
            self.cards_grid.addWidget(card, index // 4, index % 4)
        self.body_layout.addLayout(self.cards_grid)

        middle = QGridLayout()
        middle.setHorizontalSpacing(12)
        middle.setVerticalSpacing(12)
        self.network_panel = self._make_panel(
            "NETWORK INTELLIGENCE",
            "Network diagnostics",
            "Use Network Diagnostics to run Ping, DNS Lookup, Traceroute and HTTP/HTTPS checks. "
            "Results are shown there; this panel does not invent live network measurements.",
        )
        self.network_status = QLabel("DIAGNOSTICS MODULE READY")
        self.network_status.setObjectName("Accent")
        self.network_panel.layout().addWidget(self.network_status)
        self.dataset_panel = self._make_panel(
            "DATASET INTELLIGENCE",
            "Dataset profile",
            "Select a dataset to populate its dimensions, label availability and calculated statistics.",
        )
        self.dataset_details = QLabel("No dataset selected.")
        self.dataset_details.setObjectName("PanelText")
        self.dataset_details.setWordWrap(True)
        self.dataset_panel.layout().addWidget(self.dataset_details)
        middle.addWidget(self.network_panel, 0, 0)
        middle.addWidget(self.dataset_panel, 0, 1)
        self.body_layout.addLayout(middle)

        lower = QGridLayout()
        lower.setHorizontalSpacing(12)
        lower.setVerticalSpacing(12)
        self.ml_panel = self._make_panel(
            "MACHINE LEARNING",
            "Latest analysis",
            "No ML analysis has been received yet. Run the selected dataset in ML Workbench.",
        )
        self.ml_details = QLabel("Waiting for analysis.")
        self.ml_details.setObjectName("PanelText")
        self.ml_details.setWordWrap(True)
        self.ml_panel.layout().addWidget(self.ml_details)

        self.conclusion_panel = self._make_panel(
            "DATASET CONCLUSION",
            "Evidence-based summary",
            "A conclusion will appear after ML analysis. It will use only values returned by the selected dataset's analysis.",
        )
        self.conclusion_text = QLabel(
            "No conclusion available yet. Select a dataset and complete an analysis."
        )
        self.conclusion_text.setObjectName("PanelText")
        self.conclusion_text.setWordWrap(True)
        self.conclusion_panel.layout().addWidget(self.conclusion_text)

        lower.addWidget(self.ml_panel, 0, 0)
        lower.addWidget(self.conclusion_panel, 0, 1)
        self.body_layout.addLayout(lower)

        footer = QLabel(
            "DATA INTEGRITY • Overview values are populated from the selected dataset "
            "and completed analysis only."
        )
        footer.setObjectName("Muted")
        footer.setWordWrap(True)
        self.body_layout.addWidget(footer)

    def _make_panel(self, eyebrow_text: str, title_text: str, description: str) -> QFrame:
        panel = QFrame()
        panel.setObjectName("Panel")
        panel.setMinimumHeight(175)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(17, 15, 17, 16)
        layout.setSpacing(8)

        eyebrow = QLabel(eyebrow_text)
        eyebrow.setObjectName("Accent")
        title = QLabel(title_text)
        title.setObjectName("PanelTitle")
        desc = QLabel(description)
        desc.setObjectName("PanelText")
        desc.setWordWrap(True)
        layout.addWidget(eyebrow)
        layout.addWidget(title)
        layout.addWidget(desc)
        return panel

    def set_dataset(self, path: str, label_column: Any = None):
        self.dataset_path = str(path)
        self.dataset_label = label_column
        name = Path(self.dataset_path).name
        self.dataset_card.set_value(name, "Currently selected in Dataset Center")
        label_text = str(label_column) if label_column else "No label detected"
        self.dataset_details.setText(
            f"File: {name}\nLabel column: {label_text}\n"
            "Detailed row/column counts and profiles will appear after analysis."
        )
        self.rows_card.set_value("—", "Dataset analysis not run yet.")
        self.columns_card.set_value("—", "Dataset analysis not run yet.")
        self.analysis_card.set_value("Not run", "Open ML Workbench to analyze this dataset.")
        self.ml_details.setText("Waiting for the selected dataset to be analyzed.")
        self.conclusion_text.setText(
            "The selected dataset has changed. Run ML Workbench to generate a fresh conclusion."
        )
        self.analysis_result = {}

    def set_analysis_result(self, result: Any):
        data = _as_dict(result)
        self.analysis_result = data
        summary = _as_dict(data.get("summary")) or data

        overview = _as_dict(
            _find_value(summary, ("dataset_overview", "overview", "dataset_statistics"), {})
        )
        rows = _find_value(overview, ("rows", "row_count", "total_rows", "n_rows"))
        columns = _find_value(overview, ("columns", "column_count", "total_columns", "n_columns"))
        if rows is None:
            rows = _find_value(summary, ("rows", "row_count", "total_rows", "n_rows"))
        if columns is None:
            columns = _find_value(summary, ("columns", "column_count", "total_columns", "n_columns"))

        dataset_name = _find_value(
            summary, ("dataset_name", "file_name", "filename", "source_name")
        )
        if dataset_name:
            self.dataset_card.set_value(str(dataset_name), "Dataset used for this analysis")
        if rows is not None:
            self.rows_card.set_value(_format_number(rows), "Rows in analyzed dataset")
        if columns is not None:
            self.columns_card.set_value(_format_number(columns), "Columns in analyzed dataset")

        mode = _find_value(
            summary, ("analysis_type", "task", "mode", "method", "problem_type"), "Analysis completed"
        )
        mode_text = str(mode).replace("_", " ").title()
        self.analysis_card.set_value(mode_text, "Latest ML Workbench result")

        label_column = _find_value(summary, ("label_column", "target_column"), self.dataset_label)
        if label_column:
            label_info = f"Label column: {label_column}"
        else:
            label_info = "No label column: anomaly-detection workflow"
        overview_lines = []
        for key, title in (
            ("numeric_columns", "Numeric columns"),
            ("categorical_columns", "Categorical columns"),
            ("missing_cells", "Missing cells"),
            ("duplicate_rows", "Duplicate rows"),
        ):
            value = _find_value(overview, (key,))
            if value is not None:
                overview_lines.append(f"{title}: {_format_number(value)}")
        details = [label_info]
        details.extend(overview_lines)
        if self.dataset_path:
            details.insert(0, f"File: {Path(self.dataset_path).name}")
        self.dataset_details.setText("\n".join(details))

        metrics = _as_dict(_find_value(summary, ("metrics", "classification_metrics"), {}))
        accuracy = _find_value(metrics, ("accuracy",))
        f1 = _find_value(metrics, ("f1_macro", "f1"))
        anomaly_count = _find_value(
            summary, ("anomaly_count", "total_anomalies", "detected_anomalies")
        )
        class_counts = _find_value(summary, ("class_counts", "label_distribution", "class_distribution"))
        ml_lines = [f"Analysis mode: {mode_text}"]
        if accuracy is not None:
            ml_lines.append(f"Accuracy: {_format_number(accuracy)}")
        if f1 is not None:
            ml_lines.append(f"F1 score: {_format_number(f1)}")
        if anomaly_count is not None:
            ml_lines.append(f"Detected anomalies: {_format_number(anomaly_count)}")
        if class_counts is not None:
            ml_lines.append(f"Class distribution: {class_counts}")
        if len(ml_lines) == 1:
            ml_lines.append("Analysis completed; detailed metrics are available in Analytics.")
        self.ml_details.setText("\n".join(ml_lines))

        conclusion = []
        if rows is not None and columns is not None:
            conclusion.append(
                f"The analyzed dataset contains {_format_number(rows)} rows "
                f"and {_format_number(columns)} columns."
            )
        if label_column:
            conclusion.append(
                f"Supervised analysis used '{label_column}' as its label column. "
                "Review the reported class metrics and confusion matrix in Analytics."
            )
        else:
            conclusion.append(
                "No label column was identified. Anomaly results indicate unusual records, "
                "not confirmed attack types."
            )
        if accuracy is not None:
            conclusion.append(f"Reported accuracy: {_format_number(accuracy)}.")
        if f1 is not None:
            conclusion.append(f"Reported macro F1: {_format_number(f1)}.")
        if anomaly_count is not None:
            conclusion.append(f"Reported anomaly count: {_format_number(anomaly_count)}.")
        if not conclusion:
            conclusion.append(
                "Analysis completed. Open Analytics for the detailed results returned by the workflow."
            )
        self.conclusion_text.setText(" ".join(conclusion))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("AI Network Doctor")
        self.resize(1440, 900)
        self.setMinimumSize(1050, 700)
        self.setStyleSheet(APP_STYLE)

        central = QWidget()
        outer = QHBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(245)

        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(18, 24, 18, 18)
        side_layout.setSpacing(10)

        brand = QLabel("◆ AI NETWORK")
        brand.setObjectName("Brand")
        sub = QLabel("DOCTOR / LOCAL INTELLIGENCE")
        sub.setObjectName("SubBrand")
        side_layout.addWidget(brand)
        side_layout.addWidget(sub)
        side_layout.addSpacing(22)

        self.stack = QStackedWidget()
        self.dataset_page = DatasetPage()
        self.ml_page = MLPage()
        self.overview_page = OverviewPage()
        self.network_page = NetworkDiagnosticsPage()
        self.assistant_page = AssistantPage()
        self.analytics_page = AnalyticsPage()

        navigation = [
            ("Overview", self.overview_page),
            ("Dataset Center", self.dataset_page),
            ("ML Workbench", self.ml_page),
            ("Analytics", self.analytics_page),
            ("Network Diagnostics", self.network_page),
            ("AI Assistant", self.assistant_page),
        ]
        self.nav_buttons = []
        for index, (label, page) in enumerate(navigation):
            self.stack.addWidget(page)
            button = QPushButton(label)
            button.setCheckable(True)
            button.clicked.connect(
                lambda checked=False, target=index: self.navigate(target)
            )
            side_layout.addWidget(button)
            self.nav_buttons.append(button)

        side_layout.addStretch()
        footer = QLabel("LOCAL MODE • OFFLINE-READY")
        footer.setObjectName("Muted")
        side_layout.addWidget(footer)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(22, 20, 22, 20)
        content_layout.addWidget(self.stack)

        outer.addWidget(sidebar)
        outer.addWidget(content, 1)
        self.setCentralWidget(central)

        # Dataset Center -> ML Workbench, Analytics and Overview.
        self.dataset_page.dataset_ready.connect(self.ml_page.set_dataset)
        self.dataset_page.dataset_ready.connect(self.analytics_page.set_dataset)
        self.dataset_page.dataset_ready.connect(self.overview_page.set_dataset)

        # ML Workbench -> Analytics and Overview.
        self.ml_page.analysis_completed.connect(self.analytics_page.set_analysis_result)
        self.ml_page.analysis_completed.connect(self.overview_page.set_analysis_result)

        self.navigate(0)

    def navigate(self, index: int):
        self.stack.setCurrentIndex(index)
        for i, button in enumerate(self.nav_buttons):
            button.setChecked(i == index)

        if self.stack.currentWidget() is self.analytics_page:
            self.analytics_page.refresh()

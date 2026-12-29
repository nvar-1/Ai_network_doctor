"""ML Workbench page; runs the dataset workflow off the UI thread."""
from datetime import datetime
from pathlib import Path
import traceback

from PySide6.QtCore import QObject, QThread, Signal, Slot
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QProgressBar,
    QPlainTextEdit,
    QMessageBox,
)

from src.ml.workflow import analyze_dataset_file


class AnalysisWorker(QObject):
    succeeded = Signal(object)
    failed = Signal(str)
    finished = Signal()

    def __init__(
        self,
        dataset_path: str,
        label_column: str | None,
        model_path: str,
        report_path: str,
    ):
        super().__init__()
        self.dataset_path = dataset_path
        self.label_column = label_column or None
        self.model_path = model_path
        self.report_path = report_path

    @Slot()
    def run(self):
        try:
            result = analyze_dataset_file(
                file_path=self.dataset_path,
                label_column=self.label_column,
                model_output=self.model_path,
                report_output=self.report_path,
            )
            self.succeeded.emit(result.get("summary", result))
        except Exception:
            self.failed.emit(traceback.format_exc())
        finally:
            self.finished.emit()


class MLPage(QWidget):
    # Sends the completed analysis summary to Analytics.
    analysis_completed = Signal(object)

    def __init__(self):
        super().__init__()

        self.dataset_path = None
        self.label_column = None
        self.thread = None
        self.worker = None

        layout = QVBoxLayout(self)

        title = QLabel("ML Workbench")
        title.setObjectName("PageTitle")
        layout.addWidget(title)

        self.dataset_label = QLabel(
            "No dataset selected. Choose one in Dataset Center."
        )
        self.dataset_label.setObjectName("Muted")
        self.dataset_label.setWordWrap(True)
        layout.addWidget(self.dataset_label)

        controls = QHBoxLayout()

        self.run_button = QPushButton("Run ML Analysis")
        self.run_button.setObjectName("Primary")
        self.run_button.clicked.connect(self.start_analysis)
        controls.addWidget(self.run_button)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        controls.addWidget(self.progress, 1)

        layout.addLayout(controls)

        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setPlaceholderText(
            "Analysis results will appear here."
        )
        layout.addWidget(self.output, 1)

    def set_dataset(self, path: str, label_column):
        self.dataset_path = path
        self.label_column = label_column or None

        mode = self.label_column or "No label / auto-detect"

        self.dataset_label.setText(
            f"Dataset: {Path(path).name}\n"
            f"Label setting: {mode}"
        )

        self.output.appendPlainText(
            "Dataset selected and ready for analysis."
        )

    def start_analysis(self):
        if not self.dataset_path:
            QMessageBox.information(
                self,
                "Select a dataset",
                "Open Dataset Center and choose a dataset first.",
            )
            return

        if self.thread and self.thread.isRunning():
            return

        project_root = Path.cwd()
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        model_path = str(
            project_root / "models" /
            f"network_model_{run_id}.joblib"
        )
        report_path = str(
            project_root / "reports" /
            f"analysis_{run_id}.json"
        )

        Path(model_path).parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        Path(report_path).parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.run_button.setEnabled(False)
        self.progress.show()
        self.output.setPlainText(
            "Analysis started...\n"
            "Labeled data: supervised classification.\n"
            "Unlabeled data: unsupervised anomaly detection.\n"
            "Large datasets may take some time."
        )

        self.thread = QThread(self)

        self.worker = AnalysisWorker(
            self.dataset_path,
            self.label_column,
            model_path,
            report_path,
        )

        self.worker.moveToThread(self.thread)

        self.thread.started.connect(self.worker.run)

        self.worker.succeeded.connect(self.show_result)
        self.worker.failed.connect(self.show_error)

        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)

        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.finished.connect(self.analysis_finished)

        self.thread.start()

    @Slot(object)
    def show_result(self, summary):
        lines = [
            "ANALYSIS COMPLETED",
            "",
            f"Task: {summary.get('task', 'N/A')}",
            f"Rows: {summary.get('rows', 'N/A')}",
            f"Columns: {summary.get('columns', 'N/A')}",
            f"Label column: {summary.get('label_column') or 'None'}",
            f"Test rows: {summary.get('test_rows', 'N/A')}",
            f"Model: {summary.get('model_path', 'Saved in models folder')}",
            f"Report: {summary.get('report_path', 'Saved in reports folder')}",
            "",
        ]

        if "metrics" in summary:
            lines.append("MODEL METRICS")

            for key, value in summary["metrics"].items():
                lines.append(f"{key}: {value}")

            lines.append("")
            lines.append("CLASS DISTRIBUTION")

            distribution = summary.get("class_distribution", {})
            for label, count in zip(
                distribution.get("labels", []),
                distribution.get("values", []),
            ):
                lines.append(f"{label}: {count}")

        elif "anomaly_counts" in summary:
            lines.append("ANOMALY COUNTS")

            for key, value in summary["anomaly_counts"].items():
                lines.append(f"{key}: {value}")

            lines.append("")
            lines.append(
                summary.get(
                    "anomaly_note",
                    "Anomaly predictions are not confirmed attacks.",
                )
            )

        self.output.setPlainText("\n".join(lines))

        # Notify Analytics only after a successful analysis.
        self.analysis_completed.emit(summary)

    @Slot(str)
    def show_error(self, error_text):
        self.output.setPlainText(
            "ANALYSIS FAILED\n\n" + error_text
        )

    def analysis_finished(self):
        self.progress.hide()
        self.run_button.setEnabled(True)

        self.thread = None
        self.worker = None
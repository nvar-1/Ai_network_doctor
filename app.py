"""Application entry point for AI Network Doctor."""
import sys
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFont

from src.ui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("AI Network Doctor")
    app.setFont(QFont("Segoe UI", 10))
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

"""Basic network diagnostics for AI Network Doctor."""
from __future__ import annotations

import ipaddress
import re
import socket
import subprocess
import urllib.error
import urllib.parse
import urllib.request

from PySide6.QtCore import QObject, QThread, Signal, Slot
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QLineEdit, QTextEdit, QFrame
)


def validate_host(value: str) -> str:
    """Validate and return an IP address or hostname."""
    value = value.strip()

    if not value or any(char.isspace() for char in value):
        raise ValueError("Enter a valid IP address or domain name.")

    if "://" in value:
        parsed = urllib.parse.urlsplit(value)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("Invalid URL.")
        value = parsed.hostname

    value = value.rstrip(".")

    try:
        return str(ipaddress.ip_address(value))
    except ValueError:
        pass

    try:
        value = value.encode("idna").decode("ascii")
    except UnicodeError:
        raise ValueError("Invalid domain name.")

    if len(value) > 253:
        raise ValueError("Domain name is too long.")

    labels = value.split(".")
    pattern = re.compile(r"^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?$")

    if not all(pattern.fullmatch(label) for label in labels):
        raise ValueError("Invalid domain name.")

    return value


class DiagnosticsWorker(QObject):
    result_ready = Signal(str, str)
    finished = Signal()

    def __init__(self, action: str, target: str):
        super().__init__()
        self.action = action
        self.target = target

    @Slot()
    def run(self):
        try:
            if self.action == "Ping":
                result = self.run_ping()
            elif self.action == "DNS Lookup":
                result = self.run_dns()
            elif self.action == "Traceroute":
                result = self.run_traceroute()
            elif self.action == "HTTP / HTTPS":
                result = self.run_http()
            else:
                raise ValueError("Unknown diagnostic operation.")

            self.result_ready.emit(self.action, result)

        except Exception as exc:
            self.result_ready.emit(
                self.action,
                f"Diagnostic failed:\n{exc}"
            )
        finally:
            self.finished.emit()

    def run_ping(self) -> str:
        host = validate_host(self.target)

        command = ["ping", "-n", "4", "-w", "1500", host]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=12,
            check=False,
        )

        return (
            f"Target: {host}\n"
            f"Return code: {result.returncode}\n\n"
            f"{result.stdout}\n{result.stderr}"
        ).strip()

    def run_dns(self) -> str:
        host = validate_host(self.target)

        results = socket.getaddrinfo(
            host, None, type=socket.SOCK_STREAM
        )

        addresses = sorted({
            item[4][0] for item in results
        })

        if not addresses:
            return f"No addresses found for {host}."

        return (
            f"DNS LOOKUP SUCCESSFUL\n"
            f"Hostname: {host}\n\n"
            + "\n".join(f"IP: {address}" for address in addresses)
        )

    def run_traceroute(self) -> str:
        host = validate_host(self.target)

        command = [
            "tracert", "-d", "-h", "12", "-w", "1000", host
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=25,
            check=False,
        )

        return (
            f"Target: {host}\n"
            f"Return code: {result.returncode}\n\n"
            f"{result.stdout}\n{result.stderr}"
        ).strip()

    def run_http(self) -> str:
        raw = self.target.strip()
        if not raw:
            raise ValueError("Enter a website URL or domain.")

        if "://" not in raw:
            raw = "https://" + raw

        parsed = urllib.parse.urlsplit(raw)

        if parsed.scheme not in ("http", "https"):
            raise ValueError("Only HTTP and HTTPS are supported.")

        if not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("Invalid website URL.")

        validate_host(parsed.hostname)

        request = urllib.request.Request(
            raw,
            headers={
                "User-Agent": "AI-Network-Doctor/1.0",
                "Range": "bytes=0-0",
            },
            method="GET",
        )

        try:
            with urllib.request.urlopen(request, timeout=8) as response:
                status = response.status
                final_url = response.geturl()
                server = response.headers.get("Server", "Not provided")

        except urllib.error.HTTPError as exc:
            status = exc.code
            final_url = exc.geturl()
            server = exc.headers.get("Server", "Not provided")

        return (
            "HTTP CHECK COMPLETED\n"
            f"Requested URL: {raw}\n"
            f"Final URL: {final_url}\n"
            f"HTTP Status: {status}\n"
            f"Server: {server}"
        )


class NetworkDiagnosticsPage(QWidget):
    def __init__(self):
        super().__init__()

        self._thread = None
        self._worker = None

        layout = QVBoxLayout(self)
        layout.setSpacing(14)

        title = QLabel("NETWORK DIAGNOSTICS")
        title.setObjectName("PageTitle")

        description = QLabel(
            "Basic connectivity, DNS, route and website checks. "
            "Use only targets you are authorized to test."
        )
        description.setObjectName("Muted")
        description.setWordWrap(True)

        layout.addWidget(title)
        layout.addWidget(description)

        target_label = QLabel("Target IP / Domain / Website URL")
        layout.addWidget(target_label)

        self.target_input = QLineEdit()
        self.target_input.setPlaceholderText(
            "Example: 8.8.8.8 or google.com"
        )
        layout.addWidget(self.target_input)

        buttons = QHBoxLayout()

        self.buttons = []

        for action in (
            "Ping",
            "DNS Lookup",
            "Traceroute",
            "HTTP / HTTPS",
        ):
            button = QPushButton(action)
            button.setCursor(__import__("PySide6.QtCore").QtCore.Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(
            lambda checked=False, name=action: self.start_check(name)
            )
            buttons.addWidget(button)
        self.buttons.append(button)

        layout.addLayout(buttons)

        result_frame = QFrame()
        result_frame.setObjectName("Sidebar")
        result_layout = QVBoxLayout(result_frame)

        result_title = QLabel("DIAGNOSTIC RESULTS")
        result_title.setObjectName("Brand")

        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("Muted")

        self.output = QTextEdit()
        self.output.setReadOnly(True)
        self.output.setPlaceholderText(
            "Diagnostic results will appear here..."
        )

        result_layout.addWidget(result_title)
        result_layout.addWidget(self.status_label)
        result_layout.addWidget(self.output)

        layout.addWidget(result_frame, 1)

    def start_check(self, action: str):
        if self._thread is not None:
            return

        target = self.target_input.text().strip()

        if not target:
            self.status_label.setText("Enter a target first.")
            return

        self.output.clear()
        self.status_label.setText(f"Running {action}...")

        for button in self.buttons:
            button.setEnabled(False)

        thread = QThread(self)
        worker = DiagnosticsWorker(action, target)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.result_ready.connect(self.display_result)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)

        thread.finished.connect(self.worker_finished)
        thread.finished.connect(thread.deleteLater)

        self._thread = thread
        self._worker = worker
        thread.start()

    @Slot(str, str)
    def display_result(self, action: str, result: str):
        self.status_label.setText(f"{action} completed.")
        self.output.setPlainText(result)

    @Slot()
    def worker_finished(self):
        self._thread = None
        self._worker = None

        for button in self.buttons:
            button.setEnabled(True)
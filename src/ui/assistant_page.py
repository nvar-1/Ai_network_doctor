"""Local AI Assistant powered by Ollama."""

import requests

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QPlainTextEdit,
)


OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "qwen2.5-coder:3b"


SYSTEM_PROMPT = """
You are AI Network Doctor, a local networking and cybersecurity
educational assistant.

You support Kurdish Sorani and English.
Reply in the same language used by the user.
Explain technical concepts clearly and step by step.
Focus on networking, network diagnostics, datasets,
machine learning, and defensive cybersecurity.
Only provide guidance for authorized and defensive activities.
If you are uncertain, say so clearly.
"""


class OllamaWorker(QThread):
    response_ready = Signal(str)
    error_occurred = Signal(str)

    def __init__(self, messages):
        super().__init__()
        self.messages = messages

    def run(self):
        try:
            payload = {
                "model": MODEL_NAME,
                "messages": self.messages,
                "stream": False,
            }

            response = requests.post(
                OLLAMA_URL,
                json=payload,
                timeout=180,
            )

            response.raise_for_status()

            data = response.json()
            answer = data["message"]["content"]

            self.response_ready.emit(answer)

        except requests.exceptions.ConnectionError:
            self.error_occurred.emit(
                "Cannot connect to Ollama. "
                "Please make sure Ollama is running."
            )

        except requests.exceptions.Timeout:
            self.error_occurred.emit(
                "The AI response timed out. Please try again."
            )

        except Exception as error:
            self.error_occurred.emit(str(error))


class AssistantPage(QWidget):

    def __init__(self):
        super().__init__()

        self.messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            }
        ]

        self.worker = None

        self.build_ui()

    def build_ui(self):
        layout = QVBoxLayout(self)

        title = QLabel("AI Assistant")
        title.setObjectName("PageTitle")

        subtitle = QLabel(
            "LOCAL INTELLIGENCE  |  OLLAMA  |  OFFLINE READY"
        )
        subtitle.setObjectName("Muted")

        self.chat_display = QTextEdit()
        self.chat_display.setReadOnly(True)
        self.chat_display.setPlaceholderText(
            "Your conversation will appear here..."
        )

        self.chat_display.append(
            "AI Network Doctor Assistant is ready.\n"
            "Model: qwen2.5-coder:3b\n"
            "You can ask questions in Kurdish Sorani or English."
        )

        self.message_input = QPlainTextEdit()
        self.message_input.setPlaceholderText(
            "Write your question here..."
        )
        self.message_input.setMaximumHeight(110)

        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("Muted")

        self.send_button = QPushButton("Send Message")
        self.send_button.setObjectName("Primary")
        self.send_button.clicked.connect(self.send_message)

        self.clear_button = QPushButton("Clear Chat")
        self.clear_button.clicked.connect(self.clear_chat)

        buttons = QHBoxLayout()
        buttons.addWidget(self.clear_button)
        buttons.addStretch()
        buttons.addWidget(self.send_button)

        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addWidget(self.chat_display, 1)
        layout.addWidget(self.message_input)
        layout.addWidget(self.status_label)
        layout.addLayout(buttons)

    def send_message(self):
        user_text = self.message_input.toPlainText().strip()

        if not user_text:
            self.status_label.setText("Please enter a message.")
            return
        if self.worker is not None and self.worker.isRunning():
            return

        self.messages.append({
            "role": "user",
            "content": user_text,
        })

        self.chat_display.append(
            f"\nYOU:\n{user_text}\n"
        )

        self.message_input.clear()
        self.status_label.setText("AI is thinking...")
        self.send_button.setEnabled(False)

        self.worker = OllamaWorker(self.messages.copy())

        self.worker.response_ready.connect(self.handle_response)
        self.worker.error_occurred.connect(self.handle_error)
        self.worker.finished.connect(self.worker_finished)

        self.worker.start()

    def handle_response(self, answer):
        self.messages.append({
            "role": "assistant",
            "content": answer,
        })

        self.chat_display.append(
            f"AI NETWORK DOCTOR:\n{answer}\n"
        )

        self.status_label.setText("Response received.")

    def handle_error(self, error):
        self.chat_display.append(
            f"\nERROR:\n{error}\n"
        )

        if self.messages and self.messages[-1]["role"] == "user":
            self.messages.pop()

        self.status_label.setText("AI request failed.")

    def worker_finished(self):
        self.send_button.setEnabled(True)
        self.message_input.setFocus()

    def clear_chat(self):
        self.messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            }
        ]

        self.chat_display.clear()
        self.chat_display.append("Conversation cleared. AI is ready.")
        self.status_label.setText("Ready")
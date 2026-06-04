"""Settings dialog for PPE requirements, confidence, and email."""

from __future__ import annotations

from typing import Any

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
)

from utils.config import DEFAULT_CONFIG, reset_to_defaults, save_config

PPE_OPTIONS = [
    ("helmet", "Каска (helmet)"),
    ("vest", "Жилет (vest)"),
    ("mask", "Маска (mask)"),
    ("gloves", "Перчатки (gloves)"),
    ("safety_shoes", "Обувь (safety_shoes)"),
]


class SettingsDialog(QDialog):
    """Configure required PPE, confidence threshold, and SMTP."""

    def __init__(self, config: dict[str, Any], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Настройки")
        self.resize(480, 520)
        self._config = config
        self._ppe_checks: dict[str, QCheckBox] = {}

        layout = QVBoxLayout(self)

        ppe_group = QGroupBox("Обязательные СИЗ")
        ppe_layout = QVBoxLayout(ppe_group)
        for key, label in PPE_OPTIONS:
            cb = QCheckBox(label)
            cb.setChecked(key in config.get("required_ppe", []))
            self._ppe_checks[key] = cb
            ppe_layout.addWidget(cb)
        layout.addWidget(ppe_group)

        conf_group = QGroupBox("Порог уверенности детекции")
        conf_layout = QHBoxLayout(conf_group)
        self._conf_slider = QSlider(Qt.Horizontal)
        self._conf_slider.setMinimum(30)
        self._conf_slider.setMaximum(90)
        val = int(config.get("confidence_threshold", 0.5) * 100)
        self._conf_slider.setValue(val)
        self._conf_label = QLabel(f"{val / 100:.2f}")
        self._conf_slider.valueChanged.connect(
            lambda v: self._conf_label.setText(f"{v / 100:.2f}")
        )
        conf_layout.addWidget(self._conf_slider)
        conf_layout.addWidget(self._conf_label)
        layout.addWidget(conf_group)

        email_group = QGroupBox("Email (SMTP)")
        form = QFormLayout(email_group)
        es = config.get("email_settings", {})
        self._smtp_server = QLineEdit(es.get("smtp_server", ""))
        self._smtp_port = QSpinBox()
        self._smtp_port.setRange(1, 65535)
        self._smtp_port.setValue(int(es.get("smtp_port", 587)))
        self._username = QLineEdit(es.get("username", ""))
        self._password = QLineEdit(es.get("password", ""))
        self._password.setEchoMode(QLineEdit.Password)
        self._receiver = QLineEdit(es.get("receiver", ""))
        form.addRow("SMTP сервер:", self._smtp_server)
        form.addRow("Порт:", self._smtp_port)
        form.addRow("Логин:", self._username)
        form.addRow("Пароль:", self._password)
        form.addRow("Получатель:", self._receiver)
        layout.addWidget(email_group)

        btn_row = QHBoxLayout()
        self._btn_defaults = QPushButton("По умолчанию")
        self._btn_defaults.clicked.connect(self._on_defaults)
        btn_row.addWidget(self._btn_defaults)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Save | QDialogButtonBox.Cancel
        )
        buttons.button(QDialogButtonBox.Save).setText("Сохранить")
        buttons.accepted.connect(self._on_save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _on_defaults(self) -> None:
        cfg = reset_to_defaults()
        self._apply_config_to_ui(cfg)

    def _apply_config_to_ui(self, config: dict) -> None:
        for key, cb in self._ppe_checks.items():
            cb.setChecked(key in config.get("required_ppe", []))
        val = int(config.get("confidence_threshold", 0.5) * 100)
        self._conf_slider.setValue(val)
        es = config.get("email_settings", {})
        self._smtp_server.setText(es.get("smtp_server", ""))
        self._smtp_port.setValue(int(es.get("smtp_port", 587)))
        self._username.setText(es.get("username", ""))
        self._password.setText(es.get("password", ""))
        self._receiver.setText(es.get("receiver", ""))

    def _on_save(self) -> None:
        self._config["required_ppe"] = [
            k for k, cb in self._ppe_checks.items() if cb.isChecked()
        ]
        self._config["confidence_threshold"] = self._conf_slider.value() / 100.0
        self._config["email_settings"] = {
            "smtp_server": self._smtp_server.text().strip(),
            "smtp_port": self._smtp_port.value(),
            "username": self._username.text().strip(),
            "password": self._password.text(),
            "receiver": self._receiver.text().strip(),
        }
        save_config(self._config)
        self.accept()

    def get_config(self) -> dict:
        return self._config

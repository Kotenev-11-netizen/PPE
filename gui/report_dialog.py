"""Report period selection dialog."""

from __future__ import annotations

from PyQt5.QtCore import QDate
from PyQt5.QtWidgets import (
    QDateEdit,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QVBoxLayout,
)


class ReportDialog(QDialog):
    """Select date range for violation report export."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Отчёт за период")
        layout = QVBoxLayout(self)
        form = QFormLayout()

        today = QDate.currentDate()
        self._start = QDateEdit(today.addMonths(-1))
        self._start.setCalendarPopup(True)
        self._start.setDisplayFormat("yyyy-MM-dd")
        self._end = QDateEdit(today)
        self._end.setCalendarPopup(True)
        self._end.setDisplayFormat("yyyy-MM-dd")

        form.addRow("Дата начала:", self._start)
        form.addRow("Дата окончания:", self._end)
        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_dates(self) -> tuple[str, str]:
        return (
            self._start.date().toString("yyyy-MM-dd"),
            self._end.date().toString("yyyy-MM-dd"),
        )

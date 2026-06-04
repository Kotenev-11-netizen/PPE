"""Main application window coordinating all modules."""

from __future__ import annotations

import json
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from core.decision_engine import DecisionEngine, Violation
from core.detector import PPEYOLODetector, PersonWithPPE
from core.notifier import EmailNotifier
from core.video_capture import VideoCaptureManager
from database.db_manager import DatabaseManager, EventRecord
from gui.report_dialog import ReportDialog
from gui.settings_dialog import SettingsDialog
from gui.video_widget import VideoWidget
from utils.config import load_config, save_config
from utils.logger import setup_logger
from utils.source_resolver import canonical_webcam_source, resolve_source
from utils.webcam_scanner import scan_webcams

logger = setup_logger(__name__)


class MainWindow(QMainWindow):
    """Main GUI: video, statistics, event log, and processing pipeline."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Система контроля СИЗ — PPE Detection")
        self.resize(1280, 800)

        self.config = load_config()
        self._ensure_dirs()

        self.db = DatabaseManager()
        self.detector = PPEYOLODetector(
            model_path=self.config.get("model_path", "models/best.pt"),
            fallback_model=self.config.get("fallback_model", "yolov8n.pt"),
            confidence_threshold=float(self.config.get("confidence_threshold", 0.5)),
            iou_assign_threshold=float(self.config.get("iou_threshold", 0.3)),
        )
        self.decision_engine = DecisionEngine(self.config.get("required_ppe", []))
        es = self.config.get("email_settings", {})
        self.notifier = EmailNotifier(
            smtp_server=es.get("smtp_server", ""),
            smtp_port=int(es.get("smtp_port", 587)),
            username=es.get("username", ""),
            password=es.get("password", ""),
            receiver=es.get("receiver", ""),
            on_result=self._on_email_result,
        )

        self._capture: VideoCaptureManager | None = None
        self._current_source: str | None = None
        self._running = False
        self._violation_cooldown: dict[tuple, float] = {}
        self._cooldown_sec = 3.0

        # Statistics
        self._total_people = 0
        self._total_violations = 0
        self._compliant_count = 0
        self._last_frame_ms = 0.0

        self._build_ui()
        self._load_sources_list()
        self._ensure_webcam_sources()
        self._populate_event_table()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._process_frame)

        sys.excepthook = self._global_exception_handler

    def _ensure_dirs(self) -> None:
        Path(self.config.get("screenshots_folder", "screenshots")).mkdir(
            parents=True, exist_ok=True
        )
        Path("models").mkdir(parents=True, exist_ok=True)

    def _build_ui(self) -> None:
        toolbar = QToolBar("Main")
        self.addToolBar(toolbar)

        self._btn_start = QPushButton("Старт")
        self._btn_stop = QPushButton("Стоп")
        self._btn_settings = QPushButton("Настройки")
        self._btn_report = QPushButton("Отчёт")
        self._btn_export = QPushButton("Экспорт")
        for btn in (
            self._btn_start,
            self._btn_stop,
            self._btn_settings,
            self._btn_report,
            self._btn_export,
        ):
            toolbar.addWidget(btn)

        self._btn_start.clicked.connect(self.start_processing)
        self._btn_stop.clicked.connect(self.stop_processing)
        self._btn_settings.clicked.connect(self.open_settings)
        self._btn_report.clicked.connect(self.generate_report)
        self._btn_export.clicked.connect(self.export_journal)
        self._btn_stop.setEnabled(False)

        central = QWidget()
        self.setCentralWidget(central)

        # Left panel — sources
        left = QVBoxLayout()
        left.addWidget(QLabel("Источники видео"))
        self._sources_list = QListWidget()
        self._sources_list.currentTextChanged.connect(self._on_source_selected)
        left.addWidget(self._sources_list)

        btn_webcam = QPushButton("Веб-камера (0)")
        btn_scan = QPushButton("Найти камеры")
        btn_add = QPushButton("Файл / RTSP...")
        btn_remove = QPushButton("Удалить")
        btn_webcam.clicked.connect(lambda: self.add_webcam(0))
        btn_scan.clicked.connect(self.scan_and_add_webcams)
        btn_add.clicked.connect(self.add_source)
        btn_remove.clicked.connect(self.remove_source)
        left.addWidget(btn_webcam)
        left.addWidget(btn_scan)
        left.addWidget(btn_add)
        left.addWidget(btn_remove)

        left_widget = QWidget()
        left_widget.setLayout(left)
        left_widget.setMaximumWidth(260)

        # Center — video
        self._video_widget = VideoWidget()
        self._video_widget.show_placeholder("Выберите источник и нажмите Старт")

        # Right panel — statistics
        right = QVBoxLayout()
        right.addWidget(QLabel("Статистика"))
        self._lbl_people = QLabel("Людей на кадре: 0")
        self._lbl_violations = QLabel("Нарушений (сессия): 0")
        self._lbl_compliance = QLabel("Соблюдение: —")
        self._lbl_fps = QLabel("Время кадра: — мс")
        self._lbl_status = QLabel("Статус: остановлено")
        for lbl in (
            self._lbl_people,
            self._lbl_violations,
            self._lbl_compliance,
            self._lbl_fps,
            self._lbl_status,
        ):
            lbl.setWordWrap(True)
            right.addWidget(lbl)
        right.addStretch()
        right_widget = QWidget()
        right_widget.setLayout(right)
        right_widget.setMaximumWidth(220)

        top_splitter = QSplitter(Qt.Horizontal)
        top_splitter.addWidget(left_widget)
        top_splitter.addWidget(self._video_widget)
        top_splitter.addWidget(right_widget)
        top_splitter.setStretchFactor(1, 1)

        # Bottom — event log
        self._event_table = QTableWidget(0, 4)
        self._event_table.setHorizontalHeaderLabels(
            ["Время", "Источник", "Нарушение", "Уведомление"]
        )
        self._event_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._event_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._event_table.horizontalHeader().setStretchLastSection(True)

        outer = QVBoxLayout()
        outer.addWidget(top_splitter, stretch=3)
        outer.addWidget(QLabel("Журнал событий"))
        outer.addWidget(self._event_table, stretch=1)
        central.setLayout(outer)

        self.setStatusBar(QStatusBar())

    def _load_sources_list(self) -> None:
        self._sources_list.clear()
        for src in self.config.get("camera_sources", []):
            try:
                label = resolve_source(src).display_name
            except ValueError:
                label = src
            self._sources_list.addItem(label)
            row = self._sources_list.count() - 1
            self._sources_list.item(row).setData(Qt.UserRole, src)

    def _ensure_webcam_sources(self) -> None:
        """If no sources configured, scan and add available webcams."""
        if self.config.get("camera_sources"):
            return
        found = scan_webcams(max_index=5)
        if not found:
            self._add_source_to_config(canonical_webcam_source(0), persist=True)
            return
        for _, src in found:
            self._add_source_to_config(src, persist=False)
        save_config(self.config)
        self._load_sources_list()

    def _on_source_selected(self, text: str) -> None:
        if text:
            self._current_source = text

    def add_webcam(self, index: int = 0) -> None:
        """Add built-in / USB webcam by index."""
        src = canonical_webcam_source(index)
        if self._add_source_to_config(src):
            QMessageBox.information(
                self,
                "Веб-камера",
                f"Добавлен источник: {resolve_source(src).display_name}",
            )

    def scan_and_add_webcams(self) -> None:
        """Detect cameras 0–4 and add all that respond."""
        found = scan_webcams(max_index=5)
        if not found:
            QMessageBox.warning(
                self,
                "Веб-камера",
                "Камеры не найдены. Проверьте подключение и разрешения Windows.",
            )
            return
        added = 0
        for _, src in found:
            if self._add_source_to_config(src, persist=False):
                added += 1
        save_config(self.config)
        self._load_sources_list()
        QMessageBox.information(
            self,
            "Веб-камера",
            f"Найдено камер: {len(found)}, добавлено: {added}",
        )

    def add_source(self) -> None:
        options = "Video (*.mp4 *.avi);;All (*.*)"
        path, _ = QFileDialog.getOpenFileName(self, "Добавить видеофайл", "", options)
        if path:
            self._add_source_to_config(path)
            return

        rtsp, ok = QInputDialog.getText(
            self,
            "RTSP / другое",
            "RTSP URL, webcam:1 или индекс камеры (0, 1, ...):",
        )
        if ok and rtsp.strip():
            self._add_source_to_config(rtsp.strip())

    def _add_source_to_config(self, source: str, persist: bool = True) -> bool:
        sources: list[str] = self.config.setdefault("camera_sources", [])
        if source in sources:
            return False
        sources.append(source)
        if persist:
            save_config(self.config)
        try:
            label = resolve_source(source).display_name
        except ValueError:
            label = source
        row = self._sources_list.count()
        self._sources_list.addItem(label)
        self._sources_list.item(row).setData(Qt.UserRole, source)
        return True

    def _selected_source(self) -> str | None:
        item = self._sources_list.currentItem()
        if item is None:
            return None
        stored = item.data(Qt.UserRole)
        return str(stored) if stored else item.text()

    def remove_source(self) -> None:
        row = self._sources_list.currentRow()
        if row < 0:
            return
        item = self._sources_list.takeItem(row)
        if item:
            src = str(item.data(Qt.UserRole) or item.text())
            sources = self.config.get("camera_sources", [])
            if src in sources:
                sources.remove(src)
                save_config(self.config)

    def open_settings(self) -> None:
        dlg = SettingsDialog(self.config, self)
        if dlg.exec_():
            self.config = dlg.get_config()
            self.detector_apply_config()

    def detector_apply_config(self) -> None:
        self.detector.set_confidence_threshold(
            float(self.config.get("confidence_threshold", 0.5))
        )
        self.decision_engine.set_required_ppe(self.config.get("required_ppe", []))
        es = self.config.get("email_settings", {})
        self.notifier.update_settings(
            es.get("smtp_server", ""),
            int(es.get("smtp_port", 587)),
            es.get("username", ""),
            es.get("password", ""),
            es.get("receiver", ""),
        )

    def start_processing(self) -> None:
        source = self._selected_source()
        if source is None:
            QMessageBox.warning(self, "Источник", "Выберите или добавьте источник видео.")
            return

        self._current_source = source
        self.stop_processing()

        try:
            resolved = resolve_source(source)
        except ValueError as exc:
            QMessageBox.critical(self, "Ошибка", str(exc))
            return

        self._capture = VideoCaptureManager(
            source,
            reconnect_interval_sec=float(
                self.config.get("reconnect_interval_sec", 5)
            ),
            on_connection_lost=self._on_connection_lost,
            webcam_width=int(self.config.get("webcam_width", 1280)),
            webcam_height=int(self.config.get("webcam_height", 720)),
        )
        if not self._capture.connect():
            hint = ""
            if self._capture.is_webcam:
                hint = (
                    "\n\nПодсказка: закройте другие приложения, использующие камеру "
                    "(Zoom, Teams), или нажмите «Найти камеры»."
                )
            QMessageBox.critical(
                self,
                "Ошибка",
                f"Не удалось открыть: {resolved.display_name}{hint}",
            )
            return

        self._running = True
        self._btn_start.setEnabled(False)
        self._btn_stop.setEnabled(True)
        self._lbl_status.setText("Статус: работает")
        self.statusBar().showMessage(f"Обработка: {resolved.display_name}")
        self._timer.start(33)  # ~30 FPS cap; inference limits actual rate

    def stop_processing(self) -> None:
        self._timer.stop()
        self._running = False
        if self._capture:
            self._capture.disconnect()
            self._capture = None
        self._btn_start.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._lbl_status.setText("Статус: остановлено")

    def _on_connection_lost(self, message: str) -> None:
        self.statusBar().showMessage(message)
        self._lbl_status.setText("Статус: переподключение...")

    def _process_frame(self) -> None:
        if not self._running or self._capture is None:
            return

        t0 = datetime.now()
        try:
            ok, frame = self._capture.read()
            if not ok or frame is None:
                return

            min_w = int(self.config.get("min_frame_width", 320))
            min_h = int(self.config.get("min_frame_height", 240))
            h, w = frame.shape[:2]
            if w < min_w or h < min_h:
                logger.warning("Low resolution frame %dx%d — skipped", w, h)
                self.statusBar().showMessage(f"Низкое разрешение {w}x{h}, кадр пропущен")
                return

            detections = self.detector.detect(frame)
            people_dets, ppe_dets = self.detector.split_people_and_ppe(detections)
            people = self.detector.assign_ppe_to_people(people_dets, ppe_dets)
            violations = self.decision_engine.evaluate(people)

            self._update_statistics(people, violations)
            self._handle_violations(frame, people, violations)

            compliant = [
                (p.bbox, p.ppe_found)
                for p in people
                if not any(v.person_bbox == p.bbox for v in violations)
            ]
            annotated = self._draw_for_screenshot(frame, people, violations)
            self._video_widget.update_frame(annotated, compliant, violations)

            elapsed_ms = (datetime.now() - t0).total_seconds() * 1000
            self._last_frame_ms = elapsed_ms
            self._lbl_fps.setText(f"Время кадра: {elapsed_ms:.1f} мс")

        except Exception as exc:
            logger.error("Frame processing error: %s", exc)
            logger.debug(traceback.format_exc())

    def _update_statistics(
        self, people: list[PersonWithPPE], violations: list[Violation]
    ) -> None:
        n_people = len(people)
        n_viol = len(violations)
        self._total_people = n_people
        self._total_violations += n_viol
        compliant = max(0, n_people - n_viol)
        self._compliant_count += compliant

        self._lbl_people.setText(f"Людей на кадре: {n_people}")
        self._lbl_violations.setText(f"Нарушений (сессия): {self._total_violations}")
        if n_people > 0:
            pct = (n_people - n_viol) / n_people * 100
            self._lbl_compliance.setText(f"Соблюдение (кадр): {pct:.0f}%")
        else:
            self._lbl_compliance.setText("Соблюдение: —")

    def _handle_violations(
        self,
        frame: np.ndarray,
        people: list[PersonWithPPE],
        violations: list[Violation],
    ) -> None:
        if not violations or not self._current_source:
            return

        now = datetime.now().timestamp()
        for v in violations:
            key = (v.person_bbox, tuple(v.missing_ppe))
            last = self._violation_cooldown.get(key, 0)
            if now - last < self._cooldown_sec:
                continue
            self._violation_cooldown[key] = now

            screenshot_path = self._save_screenshot(frame, people, [v])
            event_id = self.db.add_event(
                source=self._current_source,
                person_bbox=v.person_bbox,
                missing_ppe=v.missing_ppe,
                screenshot_path=screenshot_path,
                notified=False,
            )

            missing_text = DecisionEngine.format_missing_ru(v.missing_ppe)
            self.notifier.notify_async(
                missing_text,
                screenshot_path,
                event_id=event_id,
            )
            self._append_event_row(
                EventRecord(
                    id=event_id,
                    timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    source=self._current_source,
                    person_bbox=json.dumps(list(v.person_bbox)),
                    missing_ppe=json.dumps(v.missing_ppe),
                    screenshot_path=screenshot_path,
                    notified=False,
                ),
                missing_text,
            )

    def _save_screenshot(
        self,
        frame: np.ndarray,
        people: list[PersonWithPPE],
        violations: list[Violation],
    ) -> str:
        img = self._draw_for_screenshot(frame, people, violations)
        folder = Path(self.config.get("screenshots_folder", "screenshots"))
        name = f"violation_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
        path = folder / name
        cv2.imwrite(str(path), img)
        return str(path)

    @staticmethod
    def _draw_for_screenshot(
        frame: np.ndarray,
        people: list[PersonWithPPE],
        violations: list[Violation],
    ) -> np.ndarray:
        img = frame.copy()
        v_set = {v.person_bbox for v in violations}
        for p in people:
            color = (0, 0, 255) if p.bbox in v_set else (0, 200, 0)
            x1, y1, x2, y2 = p.bbox
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        for v in violations:
            label = ", ".join(v.missing_ppe)
            x1, y1, _, _ = v.person_bbox
            cv2.putText(
                img,
                f"Missing: {label}",
                (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
            )
        return img

    def _append_event_row(self, event: EventRecord, missing_text: str) -> None:
        row = self._event_table.rowCount()
        self._event_table.insertRow(0)
        self._event_table.setItem(0, 0, QTableWidgetItem(event.timestamp))
        self._event_table.setItem(0, 1, QTableWidgetItem(event.source))
        self._event_table.setItem(0, 2, QTableWidgetItem(missing_text))
        self._event_table.setItem(0, 3, QTableWidgetItem("Ожидание"))

    def _on_email_result(self, success: bool, message: str) -> None:
        # Update last row notification status (simplified)
        if self._event_table.rowCount() > 0:
            status = "Отправлено" if success else f"Ошибка: {message}"
            self._event_table.setItem(0, 3, QTableWidgetItem(status))
        if success and self._event_table.rowCount() > 0:
            # Mark latest event notified — event id not stored in table; use DB last id
            events = self.db.get_recent_events(1)
            if events:
                self.db.set_notified(events[0].id, True)

    def _populate_event_table(self) -> None:
        self._event_table.setRowCount(0)
        for e in self.db.get_recent_events(50):
            try:
                missing = json.loads(e.missing_ppe)
            except json.JSONDecodeError:
                missing = [e.missing_ppe]
            text = DecisionEngine.format_missing_ru(missing)
            notified = "Да" if e.notified else "Нет"
            row = self._event_table.rowCount()
            self._event_table.insertRow(row)
            self._event_table.setItem(row, 0, QTableWidgetItem(e.timestamp))
            self._event_table.setItem(row, 1, QTableWidgetItem(e.source))
            self._event_table.setItem(row, 2, QTableWidgetItem(text))
            self._event_table.setItem(row, 3, QTableWidgetItem(notified))

    def export_journal(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт журнала", "journal_export.csv", "CSV (*.csv)"
        )
        if path:
            self.db.export_journal_csv(Path(path))
            QMessageBox.information(self, "Экспорт", f"Журнал сохранён:\n{path}")

    def generate_report(self) -> None:
        dlg = ReportDialog(self)
        if not dlg.exec_():
            return
        start, end = dlg.get_dates()
        events = self.db.get_events_between(start, end)
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить отчёт",
            f"report_{start}_{end}.csv",
            "CSV (*.csv)",
        )
        if path:
            self.db.export_to_csv(events, Path(path))
            QMessageBox.information(
                self,
                "Отчёт",
                f"Записей: {len(events)}\nФайл: {path}",
            )

    def _global_exception_handler(
        self, exc_type, exc_value, exc_tb
    ) -> None:
        logger.error(
            "Unhandled exception: %s",
            "".join(traceback.format_exception(exc_type, exc_value, exc_tb)),
        )

    def closeEvent(self, event) -> None:
        self.stop_processing()
        super().closeEvent(event)

"""Asynchronous email notifications for violations."""

from __future__ import annotations

import smtplib
import threading
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Callable

from utils.logger import setup_logger

logger = setup_logger(__name__)


class EmailNotifier:
    """Sends violation alerts via SMTP in a background thread."""

    def __init__(
        self,
        smtp_server: str,
        smtp_port: int,
        username: str,
        password: str,
        receiver: str,
        on_result: Callable[[bool, str], None] | None = None,
    ) -> None:
        self.smtp_server = smtp_server
        self.smtp_port = smtp_port
        self.username = username
        self.password = password
        self.receiver = receiver
        self.on_result = on_result
        self._pending_failure: str | None = None

    def update_settings(
        self,
        smtp_server: str,
        smtp_port: int,
        username: str,
        password: str,
        receiver: str,
    ) -> None:
        self.smtp_server = smtp_server
        self.smtp_port = smtp_port
        self.username = username
        self.password = password
        self.receiver = receiver

    def is_configured(self) -> bool:
        return bool(
            self.smtp_server
            and self.receiver
            and self.username
            and self.password
        )

    def notify_async(
        self,
        missing_ppe_text: str,
        screenshot_path: str,
        event_id: int | None = None,
    ) -> None:
        """Queue email send without blocking the video loop."""
        thread = threading.Thread(
            target=self._send_email,
            args=(missing_ppe_text, screenshot_path, event_id),
            daemon=True,
        )
        thread.start()

    def _send_email(
        self,
        missing_ppe_text: str,
        screenshot_path: str,
        event_id: int | None,
    ) -> None:
        if not self.is_configured():
            msg = "Email not configured; skipping notification"
            logger.warning(msg)
            if self.on_result:
                self.on_result(False, msg)
            return

        subject = "PPE Violation Alert"
        body = f"Обнаружено нарушение: отсутствует {missing_ppe_text}"
        if event_id is not None:
            body += f"\nEvent ID: {event_id}"

        try:
            msg = MIMEMultipart()
            msg["From"] = self.username
            msg["To"] = self.receiver
            msg["Subject"] = subject
            msg.attach(MIMEText(body, "plain", "utf-8"))

            path = Path(screenshot_path)
            if path.exists():
                with path.open("rb") as f:
                    img = MIMEImage(f.read())
                    img.add_header(
                        "Content-Disposition",
                        "attachment",
                        filename=path.name,
                    )
                    msg.attach(img)

            with smtplib.SMTP(self.smtp_server, self.smtp_port, timeout=30) as server:
                server.starttls()
                server.login(self.username, self.password)
                server.sendmail(self.username, [self.receiver], msg.as_string())

            logger.info("Violation email sent to %s", self.receiver)
            self._pending_failure = None
            if self.on_result:
                self.on_result(True, "Sent")
        except Exception as exc:
            err = f"Email send failed: {exc}"
            logger.error(err)
            self._pending_failure = err
            if self.on_result:
                self.on_result(False, str(exc))

"""Email delivery adapter (SMTP in production, in-memory/console log adapter for dev & testing)."""

from __future__ import annotations

import logging
import smtplib
from email.message import EmailMessage

from backend.app.config import settings

logger = logging.getLogger("agrovision.mailer")
DEV_OUTBOX: list[dict[str, str]] = []


def send_auth_email(to_email: str, subject: str, body: str, token: str | None = None) -> None:
    """Send verification or password-reset emails via SMTP or record into DEV_OUTBOX (non-prod only)."""
    if settings.environment.lower() != "production":
        DEV_OUTBOX.append(
            {
                "to": to_email,
                "subject": subject,
                "body": body,
                "token": token or "",
            }
        )
        if len(DEV_OUTBOX) > 100:
            DEV_OUTBOX.pop(0)

    if settings.smtp_host:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = settings.smtp_from
        msg["To"] = to_email
        msg.set_content(body)
        try:
            with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=10) as smtp:
                if settings.smtp_user and settings.smtp_password:
                    smtp.starttls()
                    smtp.login(settings.smtp_user, settings.smtp_password)
                smtp.send_message(msg)
            return
        except (smtplib.SMTPException, OSError) as exc:
            logger.warning("SMTP send failed (%s); recorded in DEV_OUTBOX.", exc)

    logger.info("[mailer] To=%s | Subject=%s | Body=%s", to_email, subject, body)

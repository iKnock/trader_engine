import logging
import os
from typing import Optional

import requests

logger = logging.getLogger(__name__)


class AlertNotifier:
    """Optional webhook alerter (Slack/Discord generic webhook or Telegram Bot API)."""

    def __init__(
        self,
        webhook_url: Optional[str] = None,
        telegram_bot_token: Optional[str] = None,
        telegram_chat_id: Optional[str] = None,
        timeout: int = 10,
    ):
        self.webhook_url = webhook_url or os.getenv("ALERT_WEBHOOK_URL", "").strip()
        self.telegram_bot_token = telegram_bot_token or os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        self.telegram_chat_id = telegram_chat_id or os.getenv("TELEGRAM_CHAT_ID", "").strip()
        self.timeout = timeout

    def notify(self, message: str) -> bool:
        sent = False
        if self.webhook_url:
            try:
                resp = requests.post(
                    self.webhook_url,
                    json={"text": message, "content": message},
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                sent = True
            except Exception as exc:
                logger.warning("Webhook alert failed: %s", exc)

        if self.telegram_bot_token and self.telegram_chat_id:
            try:
                url = f"https://api.telegram.org/bot{self.telegram_bot_token}/sendMessage"
                resp = requests.post(
                    url,
                    json={"chat_id": self.telegram_chat_id, "text": message},
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                sent = True
            except Exception as exc:
                logger.warning("Telegram alert failed: %s", exc)

        if not sent:
            logger.info("[ALERT] %s", message)
        return sent

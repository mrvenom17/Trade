"""Minimal Telegram Bot API client (stdlib only): send messages, long-poll commands.

Only messages from the configured chat id are returned; anything else is dropped and counted.
The bot token is part of every URL, so errors are reported by type only, never with the URL.
"""
import json
import sys
import urllib.parse
import urllib.request

API = "https://api.telegram.org/bot{token}/{method}"


def _http(url: str, data: bytes, timeout: float) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=timeout) as r:
        return json.loads(r.read())


class Telegram:
    def __init__(self, token: str, chat_id: str | int, http=_http):
        if not token or not str(chat_id).strip():
            raise ValueError("TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are both required")
        self._token, self.chat_id, self._http = token, str(chat_id).strip(), http
        self.offset = 0
        self.ignored = 0                      # updates from other chats

    def _call(self, method: str, http_timeout: float = 15.0, **params) -> dict | None:
        try:
            res = self._http(API.format(token=self._token, method=method),
                             urllib.parse.urlencode(params).encode(), http_timeout)
        except Exception as e:                # network, HTTP, JSON: never let the token reach a log
            print(f"telegram {method} failed: {type(e).__name__}", file=sys.stderr)
            return None
        return res if res.get("ok") else None

    def send(self, text: str) -> bool:
        return self._call("sendMessage", chat_id=self.chat_id, text=text[:4000]) is not None

    def commands(self, wait_s: int = 25) -> list[str]:
        """Long-poll for new messages; returns the texts sent from our chat, in order."""
        res = self._call("getUpdates", http_timeout=wait_s + 10, offset=self.offset, timeout=wait_s)
        out = []
        for u in (res or {}).get("result", []):
            self.offset = max(self.offset, u["update_id"] + 1)
            msg = u.get("message") or {}
            if str(msg.get("chat", {}).get("id")) != self.chat_id:
                self.ignored += 1
                continue
            if isinstance(msg.get("text"), str):
                out.append(msg["text"].strip())
        return out

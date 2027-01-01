import sys
import threading
import urllib.parse
import urllib.request


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_WEBHOOK_OPENER = urllib.request.build_opener(_NoRedirect)


def _send_webhook(url: str, payload: bytes, errors: list, lock: threading.Lock) -> None:
    try:
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("invalid webhook url scheme")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with _WEBHOOK_OPENER.open(req, timeout=2.0):
            pass
    except Exception as exc:
        host = urllib.parse.urlsplit(url).netloc or "<webhook>"
        msg = f"webhook delivery to {host} failed: {type(exc).__name__}"
        with lock:
            if len(errors) < 50:
                errors.append(msg)
        print(f"warning: {msg}", file=sys.stderr)

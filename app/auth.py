"""
Acceso temporal con un único usuario (piloto).

Se activa al definir APP_PASSWORD; sin ella la API funciona como antes.
El token es un HMAC con vencimiento, sin estado en el servidor, así que
sirve aunque haya varias instancias. Se reemplazará por inicio de sesión
con Google y lista de correos autorizados.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import time
from typing import Dict, List

from app.config import settings

MAX_FAILURES = 5
FAILURE_WINDOW = 300  # segundos

_failures: Dict[str, List[float]] = {}


def enabled() -> bool:
    return bool(settings.APP_PASSWORD)


def _sign(payload: str) -> str:
    key = f"xai-session:{settings.APP_USER}:{settings.APP_PASSWORD}".encode()
    return base64.urlsafe_b64encode(hmac.new(key, payload.encode(), hashlib.sha256).digest()).decode()


def issue_token() -> str:
    expires = str(int(time.time()) + settings.SESSION_HOURS * 3600)
    return f"{expires}.{_sign(expires)}"


def valid_token(token: str) -> bool:
    expires, _, signature = token.partition(".")
    if not expires.isdigit() or int(expires) < time.time():
        return False
    return hmac.compare_digest(signature.encode(), _sign(expires).encode())


def too_many_failures(client: str) -> bool:
    now = time.time()
    recent = [t for t in _failures.get(client, []) if now - t < FAILURE_WINDOW]
    _failures[client] = recent
    return len(recent) >= MAX_FAILURES


def check_credentials(client: str, username: str, password: str) -> bool:
    ok_user = hmac.compare_digest(username.encode(), settings.APP_USER.encode())
    ok_pass = hmac.compare_digest(password.encode(), settings.APP_PASSWORD.encode())
    if ok_user and ok_pass:
        _failures.pop(client, None)
        return True
    _failures.setdefault(client, []).append(time.time())
    return False

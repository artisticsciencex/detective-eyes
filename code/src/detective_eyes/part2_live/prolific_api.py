"""Minimal, fail-closed Prolific API client for the Part II final
lane.

SCOPE: the account token has full permissions, so this client
deliberately implements ONLY the four endpoints the rolling-capacity
design needs — study read, submission read, study places update, and
the study-transition action for restarting the ONE configured paused
study. There is intentionally no code path that can approve, reject,
return, screen out, message, bonus, or pay a participant, or create,
delete, publish, stop, or duplicate a study.

Token handling: the API token is read from the configured environment
variable AT CALL TIME, is never stored on any object, never printed,
never logged, never hashed, and never persisted. Live operation
refuses to start when the variable is absent.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

DEFAULT_BASE_URL = "https://api.prolific.com/api/v1"
DEFAULT_TOKEN_ENV = "PROLIFIC_API_TOKEN"

#: submission states that permit ADMITTING a new backend session
ADMISSIBLE_SUBMISSION_STATUSES = frozenset({"ACTIVE", "RESERVED"})
#: submission states that permit STALE-capacity recovery
RECOVERABLE_SUBMISSION_STATUSES = frozenset({"RETURNED", "TIMED-OUT",
                                             "TIMED_OUT"})


class ProlificAuthMissing(RuntimeError):
    """The token environment variable is absent: refuse live work."""


class ProlificUnavailable(RuntimeError):
    """Transport failure / timeout / 5xx: fail TEMPORARILY, with no
    side effects and no mutation."""


class ProlificDenied(RuntimeError):
    """401/403: authentication/authorization failure — fail closed."""


class ProlificClient:
    """Four-endpoint client. ``base_url`` is overridable ONLY so the
    offline test suite can point at a local fake server."""

    def __init__(self, base_url: str = DEFAULT_BASE_URL,
                 token_env: str = DEFAULT_TOKEN_ENV,
                 timeout_s: float = 20.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.token_env = token_env
        self.timeout_s = timeout_s

    # ── plumbing ────────────────────────────────────────────────────
    def token_present(self) -> bool:
        return bool(os.environ.get(self.token_env))

    def _request(self, method: str, path: str,
                 body: dict[str, Any] | None = None,
                 ) -> tuple[int, dict[str, Any]]:
        token = os.environ.get(self.token_env)
        if not token:
            raise ProlificAuthMissing(
                f"{self.token_env} is not set; refusing any Prolific "
                "API call")
        data = (json.dumps(body).encode("utf-8")
                if body is not None else None)
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=data, method=method,
            headers={"Authorization": f"Token {token}",
                     "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(
                    req, timeout=self.timeout_s) as resp:
                return resp.status, json.loads(
                    resp.read() or b"{}")
        except urllib.error.HTTPError as exc:
            try:
                payload = json.loads(exc.read() or b"{}")
            except json.JSONDecodeError:
                payload = {}
            if exc.code in (401, 403):
                raise ProlificDenied(
                    f"Prolific API denied (HTTP {exc.code})"
                ) from exc
            if exc.code == 429 or exc.code >= 500:
                raise ProlificUnavailable(
                    f"Prolific API unavailable (HTTP {exc.code})"
                ) from exc
            return exc.code, payload
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ProlificUnavailable(
                f"Prolific API unreachable: {type(exc).__name__}"
            ) from exc

    # ── the four permitted operations ───────────────────────────────
    def get_study(self, study_id: str) -> dict[str, Any]:
        status, body = self._request("GET", f"/studies/{study_id}/")
        if status != 200:
            raise ProlificUnavailable(
                f"study read returned HTTP {status}")
        return body

    def get_submission(self, submission_id: str) -> dict[str, Any]:
        status, body = self._request(
            "GET", f"/submissions/{submission_id}/")
        if status != 200:
            raise ProlificUnavailable(
                f"submission read returned HTTP {status}")
        return body

    def set_total_places(self, study_id: str,
                         total: int) -> dict[str, Any]:
        """PATCH the study's ``total_available_places`` to an ABSOLUTE
        value (idempotent by construction — a crash between request
        and response cannot double-increment)."""
        status, body = self._request(
            "PATCH", f"/studies/{study_id}/",
            {"total_available_places": int(total)})
        if status != 200:
            raise ProlificUnavailable(
                f"places update returned HTTP {status}")
        return body

    def start_study(self, study_id: str) -> dict[str, Any]:
        """Transition the ONE configured study from PAUSED to ACTIVE.
        The only transition this client can express is START."""
        status, body = self._request(
            "POST", f"/studies/{study_id}/transition/",
            {"action": "START"})
        if status != 200:
            raise ProlificUnavailable(
                f"study transition returned HTTP {status}")
        return body


def verify_submission_for_admission(
        client: ProlificClient, expected_study_id: str,
        prolific_pid: str, submission_id: str,
        ) -> tuple[bool | None, str]:
    """Pre-admission verification, called BEFORE any identity binding,
    session directory, lease, event, frame, or paid call exists.

    Returns ``(True, status)`` when the submission belongs to the
    configured study, names this participant, and is in an admissible
    state; ``(False, reason)`` for a definitive refusal; and
    ``(None, reason)`` when Prolific cannot be consulted — the caller
    must fail TEMPORARILY with no side effects."""
    try:
        sub = client.get_submission(submission_id)
    except ProlificAuthMissing:
        return None, "api_token_missing"
    except ProlificDenied:
        return None, "api_denied"
    except ProlificUnavailable:
        return None, "api_unavailable"
    study = sub.get("study_id") or (sub.get("study") or {}).get("id")
    if str(study) != expected_study_id:
        return False, "study_mismatch"
    participant = str(sub.get("participant_id")
                      or sub.get("participant") or "")
    if participant != prolific_pid:
        return False, "participant_mismatch"
    status = str(sub.get("status") or "").upper()
    if status in ADMISSIBLE_SUBMISSION_STATUSES:
        return True, status
    return False, f"status_{status.lower() or 'unknown'}"

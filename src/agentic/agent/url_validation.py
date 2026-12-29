"""URL validation to prevent SSRF attacks.

Kept for compatibility: the checks live in ``agentic.outbound``. Use
``agentic.outbound.safe_request`` to call a user-supplied URL, or
``agentic.outbound.check_url`` to check one (``validate_url`` does not resolve
the host).
"""

from __future__ import annotations

from agentic.outbound import SSRFError, check_url, validate_url

__all__ = ["SSRFError", "check_url", "validate_url"]

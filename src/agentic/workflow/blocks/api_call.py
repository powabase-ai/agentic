"""API Call block — makes HTTP requests."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from agentic.outbound import REFUSED_URL_MESSAGE, SSRFError, safe_request
from agentic.workflow.block import BaseBlock, BlockInput, BlockOutput
from agentic.workflow.variable_resolver import resolve_value

logger = logging.getLogger(__name__)

# The block's timeout bounds the whole request (connect, redirects, body),
# and is capped: a workflow author sets it, so it must not hold a worker
# thread for long.
MAX_TIMEOUT_SECONDS = 300.0
# The response body is read into memory, so it is capped too.
MAX_RESPONSE_BYTES = 10 * 1024 * 1024


def _with_params(url: str, params: Any) -> str:
    """``url`` with its query replaced by ``params``, encoded as httpx does
    (``True`` -> ``true``, ``None`` -> an empty value, lists repeat the key)."""
    if not params:
        return url
    query = str(httpx.QueryParams(params))
    parts = urlsplit(url)
    return urlunsplit(parts._replace(query=query))


def _response_text(response: Any) -> str:
    """The body as text: the declared charset, else UTF-8."""
    content_type = response.headers.get("content-type", "")
    for param in content_type.split(";")[1:]:
        key, _, value = param.partition("=")
        if key.strip().lower() == "charset" and value.strip():
            return response.text
    return response.content.decode("utf-8", errors="replace")


def _table_to_dict(value):
    """Convert table format [{cells: {Key: "foo", Value: "bar"}}] to {"foo": "bar"}."""
    if isinstance(value, list):
        return {
            row["cells"]["Key"]: row["cells"]["Value"]
            for row in value
            if isinstance(row, dict) and row.get("cells", {}).get("Key")
        }
    return value


class APICallBlock(BaseBlock):
    block_type = "api_call"

    async def execute(self, block_input: BlockInput) -> BlockOutput:
        url = str(resolve_value(self.config.get("url", ""), block_input.block_outputs))
        method = self.config.get("method", "GET").upper()
        headers = resolve_value(
            self.config.get("headers", {}), block_input.block_outputs
        )
        body = resolve_value(self.config.get("body", ""), block_input.block_outputs)
        params = resolve_value(self.config.get("params", {}), block_input.block_outputs)
        timeout_val = self.config.get("timeout")

        # Field is labeled "Timeout (ms)" — always convert to seconds
        try:
            timeout_num = float(timeout_val) if timeout_val else 30000
            timeout_num = timeout_num / 1000
        except (ValueError, TypeError):
            timeout_num = 30
        if not timeout_num > 0:  # also catches NaN
            timeout_num = 30
        timeout_num = min(timeout_num, MAX_TIMEOUT_SECONDS)

        # Handle table format for headers and params
        headers = _table_to_dict(headers)
        params = _table_to_dict(params)

        if isinstance(headers, str):
            try:
                headers = json.loads(headers)
            except json.JSONDecodeError:
                headers = {}

        if isinstance(params, str):
            try:
                params = json.loads(params)
            except json.JSONDecodeError:
                params = {}

        if isinstance(body, str) and body.strip():
            try:
                body = json.loads(body)
            except json.JSONDecodeError:
                pass  # keep as string

        if isinstance(body, (dict, list)):
            # Encoded as httpx did: UTF-8, compact, non-ASCII kept as is.
            content = json.dumps(
                body, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
            request_headers = dict(headers) if isinstance(headers, dict) else {}
            if not any(k.lower() == "content-type" for k in request_headers):
                request_headers["Content-Type"] = "application/json"
        else:
            content = body.encode("utf-8") if isinstance(body, str) and body else None
            request_headers = headers if isinstance(headers, dict) else None

        try:
            # The URL is user-configured: safe_request refuses non-public
            # addresses and pins the connection to the checked one. Redirects
            # are returned to the workflow, not followed.
            response = await asyncio.to_thread(
                safe_request,
                method,
                _with_params(url, params),
                headers=request_headers,
                data=content,
                timeout=timeout_num,
                total_timeout=timeout_num,
                max_body_bytes=MAX_RESPONSE_BYTES,
                follow_redirects=False,
                log_label="workflow API call block",
            )

            try:
                # From the bytes, as httpx did: JSON is UTF-8 whatever the
                # Content-Type says (requests would use ISO-8859-1 for text/*).
                response_data = json.loads(response.content)
            except (json.JSONDecodeError, ValueError):
                response_data = _response_text(response)

            return BlockOutput(
                data={
                    "output": response_data,
                    "status_code": response.status_code,
                    # Lower-case names, so <api.headers.location>
                    # resolves whatever case the server used.
                    "headers": {k.lower(): v for k, v in response.headers.items()},
                }
            )
        except SSRFError:
            return BlockOutput(
                data={"output": None, "error": REFUSED_URL_MESSAGE},
                status="error",
                error=REFUSED_URL_MESSAGE,
            )
        except Exception as e:
            logger.error("API call failed: %s", e)
            return BlockOutput(
                data={"output": None, "error": str(e)},
                status="error",
                error=str(e),
            )

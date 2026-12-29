"""Outbound URL safety: user-configured HTTP calls reach public addresses only.

These calls go through this module: a custom HTTP tool, an HTTP hook, an MCP
server, a workflow API call block, and a reranker's custom ``api_base``
(``LiteLLMReranker`` sends it through ``pinned_httpx_client``). Other calls do
not: an embedder's ``api_base``, ``*_base_url`` endpoints read from
``provider_keys`` by the document extractors, and anything a host application
sends itself. A host must check those URLs on its own (``check_url``) or not
let users set them.

Public API (stable; a host application may import it):

- ``check_url(url)``: refuse a URL whose scheme is not http/https, that has no
  host, that other clients may read differently, or whose host resolves to
  any address that is not public.
- ``safe_request(method, url, ...)``: make the request the same way, connected
  only to an address that was checked, following redirects by hand and
  checking every hop.
- ``pinned_httpx_client(url, ...)``: an ``httpx.Client`` that sends only to
  ``url``'s checked endpoint, for a library that takes its own client.
- ``validate_url(url)``: a static check (scheme, host, a literal address in
  standard form), without a DNS lookup.
- ``is_public_address(address)``: the address rule.
- ``check_model_identifier(model)``: refuse a model name that is a URL.
- ``SSRFError`` (a ``ValueError``) and ``UnresolvableHostError`` (an
  ``SSRFError``); ``UnsafeModelIdentifierError`` (a ``ValueError``).
- ``REFUSED_URL_MESSAGE``: the one message shown when a URL is refused. Every
  ``SSRFError`` has it as its text, whatever the reason; the reason is in
  the error's ``reason`` and in the log (WARNING, once per refusal, with the
  host and the redirect hop but never the path or query).
- ``OUTBOUND_ALLOW_ENV``: the name of the allowlist environment variable.

An address is public when ``ipaddress`` calls it global and it is not
multicast, reserved, unspecified, site-local IPv6, in the shared address
space 100.64.0.0/10 or a cloud platform address (Azure's 168.63.129.16).
An IPv4-mapped (``::ffff:a.b.c.d``) or NAT64 (``64:ff9b::/96``) address is
judged by the IPv4 address it carries alone, since that is where it goes.
6to4 and Teredo addresses are always refused.

Self-hosted deployments that call their own internal services on purpose list
them in ``AGENTIC_OUTBOUND_ALLOW``: comma-separated CIDRs or addresses (an
address in one is admitted) and exact host names (the host is admitted
whatever it resolves to; no wildcards, a sub-domain is not included). Entries
take no scheme and no port. The list is deployment-wide (every user of the
process gets it) and applies to redirect targets too. It is read on every
call and is empty by default, so nothing private is allowed.

The checked calls never use a proxy: ``HTTP_PROXY``/``HTTPS_PROXY`` and
netrc are ignored, because a proxy would resolve the host itself.
"""

from __future__ import annotations

import functools
import ipaddress
import logging
import os
import re
import socket
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urljoin, urlsplit

import requests
from requests.adapters import HTTPAdapter
from requests.cookies import RequestsCookieJar, merge_cookies
from requests.sessions import SessionRedirectMixin
from requests.structures import CaseInsensitiveDict
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import ConnectTimeoutError, NewConnectionError

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_MAX_REDIRECTS",
    "OUTBOUND_ALLOW_ENV",
    "REFUSED_URL_MESSAGE",
    "ResponseTooLargeError",
    "SSRFError",
    "UnresolvableHostError",
    "UnsafeModelIdentifierError",
    "check_model_identifier",
    "check_url",
    "is_public_address",
    "pinned_httpx_client",
    "safe_request",
    "validate_url",
]

OUTBOUND_ALLOW_ENV = "AGENTIC_OUTBOUND_ALLOW"
DEFAULT_MAX_REDIRECTS = 5

# The one message a model, a tool result or an end user sees when a URL is
# refused, whatever the reason. The reason itself goes to the log only, so
# the message cannot be used to find out which internal names exist.
REFUSED_URL_MESSAGE = (
    "This URL can't be reached: its host does not resolve to a public address."
)

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network


class SSRFError(ValueError):
    """A URL may not be called.

    ``str(error)`` is always ``REFUSED_URL_MESSAGE``, so it is safe to show.
    ``reason`` says why (for logs only: it can name a resolved address).
    """

    def __init__(self, reason: str = "refused") -> None:
        super().__init__(REFUSED_URL_MESSAGE)
        self.reason = reason


class UnresolvableHostError(SSRFError):
    """A URL's host does not resolve, so it cannot be checked."""


class UnsafeModelIdentifierError(ValueError):
    """A model name is a URL (litellm would call that URL)."""


class ResponseTooLargeError(requests.RequestException):
    """A response body is larger than ``safe_request``'s ``max_body_bytes``."""


_ALLOWED_SCHEMES = {"http", "https"}
_DEFAULT_PORTS = {"http": 80, "https": 443}
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}

_SHARED_ADDRESS_SPACE = ipaddress.ip_network("100.64.0.0/10")
_NAT64_PREFIX = ipaddress.ip_network("64:ff9b::/96")
_SITE_LOCAL = ipaddress.ip_network("fec0::/10")
# Cloud platform addresses that ipaddress calls global but that only reach
# the platform's own services (Azure's wireserver / DNS / health address).
_PLATFORM_ADDRESSES = (ipaddress.ip_network("168.63.129.16/32"),)


# ---------------------------------------------------------------------------
# Address rule and allowlist
# ---------------------------------------------------------------------------


def _embedded_ipv4(address: ipaddress.IPv6Address) -> ipaddress.IPv4Address | None:
    if address.ipv4_mapped is not None:
        return address.ipv4_mapped
    if address in _NAT64_PREFIX:
        return ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
    if address.sixtofour is not None:
        return address.sixtofour
    if address.teredo is not None:
        return address.teredo[1]
    return None


def is_public_address(address: IPAddress) -> bool:
    """True when ``address`` is a public, unicast internet address."""
    if isinstance(address, ipaddress.IPv6Address):
        embedded = _embedded_ipv4(address)
        if embedded is not None:
            if not is_public_address(embedded):
                return False
            # IPv4-mapped and NAT64 addresses reach exactly the embedded
            # address, so it decides. 6to4 and Teredo fall through to the
            # IPv6 rule, which refuses them.
            if address.ipv4_mapped is not None or address in _NAT64_PREFIX:
                return True
        if address in _SITE_LOCAL:
            return False
    elif address in _SHARED_ADDRESS_SPACE:
        return False
    elif any(address in net for net in _PLATFORM_ADDRESSES):
        return False
    return (
        address.is_global
        and not address.is_multicast
        and not address.is_reserved
        and not address.is_unspecified
        and not address.is_loopback
        and not address.is_link_local
        and not address.is_private
    )


def _normalize_host(host: str) -> str:
    return host.strip().strip("[]").rstrip(".").lower()


def _parse_ip(text: str) -> IPAddress | None:
    try:
        return ipaddress.ip_address(text.strip("[]"))
    except ValueError:
        return None


@dataclass(frozen=True)
class _Allowlist:
    networks: tuple[IPNetwork, ...] = ()
    hosts: frozenset[str] = frozenset()

    def admits_address(self, address: IPAddress) -> bool:
        candidates: list[IPAddress] = [address]
        if isinstance(address, ipaddress.IPv6Address):
            if address.scope_id:
                candidates.append(
                    ipaddress.IPv6Address(address.compressed.split("%")[0])
                )
            if address.ipv4_mapped is not None:
                candidates.append(address.ipv4_mapped)
        return any(c in net for c in candidates for net in self.networks)


_HOST_LABEL = re.compile(r"^(?!-)[a-z0-9_-]{1,63}(?<!-)$")
# Values that look like a switch, not a host: someone meant to turn something on.
_NOT_HOSTS = frozenset({"true", "false", "yes", "no", "on", "off", "0", "1"})


def _valid_host_entry(host: str) -> bool:
    if not host or len(host) > 253 or host in _NOT_HOSTS:
        return False
    return all(_HOST_LABEL.match(label) for label in host.split("."))


@functools.lru_cache(maxsize=16)
def _parse_allowlist(raw: str) -> _Allowlist:
    """Parse the allowlist value. Cached, so each distinct value warns once."""
    networks: list[IPNetwork] = []
    hosts: set[str] = set()
    for entry in (e.strip() for e in raw.split(",")):
        if not entry:
            continue
        if "/" in entry or _parse_ip(entry) is not None:
            try:
                network = ipaddress.ip_network(entry.strip("[]"), strict=True)
            except ValueError:
                logger.warning(
                    "%s: ignoring %r: not a network (an address, or a CIDR with "
                    "no bits set after the prefix, such as 10.0.0.0/24)",
                    OUTBOUND_ALLOW_ENV,
                    entry,
                )
                continue
            if network.prefixlen == 0:
                logger.warning(
                    "%s: %r admits every address: outbound URL checks are off",
                    OUTBOUND_ALLOW_ENV,
                    entry,
                )
            networks.append(network)
            continue
        host = _normalize_host(entry)
        if not _valid_host_entry(host):
            logger.warning(
                "%s: ignoring %r: not an exact host name (no scheme, port, "
                "wildcard or other separator than a comma)",
                OUTBOUND_ALLOW_ENV,
                entry,
            )
            continue
        hosts.add(host)
    return _Allowlist(tuple(networks), frozenset(hosts))


def _load_allowlist() -> _Allowlist:
    raw = os.environ.get(OUTBOUND_ALLOW_ENV, "")
    if not raw.strip():
        return _Allowlist()
    return _parse_allowlist(raw)


# ---------------------------------------------------------------------------
# Refusal logging
# ---------------------------------------------------------------------------


def _log_host(url: Any) -> str | None:
    """The host of ``url`` for a log line (never the path or query)."""
    if not isinstance(url, str):
        return None
    try:
        host = urlsplit(url.strip()).hostname
    except ValueError:
        return None
    return host[:255] if host else None


def _log_refusal(
    error: SSRFError,
    url: Any,
    *,
    hop: int | None = None,
    label: str | None = None,
) -> None:
    where = []
    if label:
        where.append(label)
    if hop is not None:
        where.append("original URL" if hop == 0 else f"redirect {hop}")
    logger.warning(
        "Outbound URL refused%s: %s (host %r; see %s)",
        f" [{', '.join(where)}]" if where else "",
        error.reason,
        _log_host(url),
        OUTBOUND_ALLOW_ENV,
    )


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Target:
    """A URL's endpoint, and the checked addresses a connection may use."""

    scheme: str
    host: str
    port: int
    addresses: tuple[tuple[int, tuple], ...]


def _canonical_url(url: str) -> str:
    """``url`` as requests will send it (IDNA host, quoting), so the host
    that is checked is the host that is connected to."""
    if not url or not isinstance(url, str):
        raise SSRFError("empty URL")
    prepared = requests.PreparedRequest()
    try:
        prepared.prepare_url(url.strip(), None)
    except (requests.RequestException, ValueError) as e:
        raise SSRFError("malformed URL") from e
    return prepared.url or ""


def _has_unsafe_chars(url: str, *, allow_space: bool = False) -> bool:
    for c in url:
        if c == "\\" or ord(c) < 0x20 or ord(c) == 0x7F:
            return True
        if c.isspace() and not (allow_space and c == " "):
            return True
    return False


def _idna_host(host: str) -> str:
    host = _normalize_host(host)
    if host.isascii():
        return host
    try:
        return requests.PreparedRequest._get_idna_encoded_host(host)
    except Exception:  # noqa: BLE001 - any failure means "not the same host"
        return ""


def _strict_canonical_url(url: str, *, allow_space: bool = False) -> str:
    """``_canonical_url``, refusing a URL that other clients may read
    differently: one with a backslash, a control character or whitespace,
    or whose host as ``urlsplit`` reads it is not the host that is checked.

    ``allow_space`` admits a plain space (a redirect ``Location`` may carry
    one in its path; requests quotes it)."""
    if not url or not isinstance(url, str):
        raise SSRFError("empty URL")
    if _has_unsafe_chars(url, allow_space=allow_space):
        raise SSRFError("malformed URL: backslash, control character or whitespace")
    canonical = _canonical_url(url)
    try:
        raw_host = urlsplit(url).hostname or ""
        canonical_host = urlsplit(canonical).hostname or ""
    except ValueError as e:
        raise SSRFError("malformed URL") from e
    if _idna_host(raw_host) != _normalize_host(canonical_host):
        raise SSRFError("malformed URL: other clients would read another host")
    return canonical


def _parse_url(url: str) -> tuple[str, str, int]:
    if not url or not isinstance(url, str):
        raise SSRFError("empty URL")
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError as e:
        raise SSRFError("malformed URL") from e
    scheme = parts.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise SSRFError(f"scheme {scheme!r} is not http or https")
    host = parts.hostname
    if not host:
        raise SSRFError("no host in URL")
    return scheme, host, port or _DEFAULT_PORTS[scheme]


def _resolve(host: str, port: int) -> list[tuple[int, tuple]]:
    try:
        infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    except (OSError, UnicodeError) as e:
        raise UnresolvableHostError(f"host does not resolve ({e})") from e
    addresses: list[tuple[int, tuple]] = [
        (int(family), sockaddr)
        for family, _type, _proto, _canon, sockaddr in infos
        if family in (socket.AF_INET, socket.AF_INET6)
    ]
    if not addresses:
        raise UnresolvableHostError("host resolves to no IPv4 or IPv6 address")
    return addresses


def _checked_target(url: str) -> _Target:
    """Resolve ``url``'s host once and check every address it resolves to."""
    scheme, host, port = _parse_url(url)
    allowlist = _load_allowlist()
    host_allowed = _normalize_host(host) in allowlist.hosts
    addresses = _resolve(host, port)
    for _family, sockaddr in addresses:
        address = _parse_ip(str(sockaddr[0]))
        if address is None:
            raise SSRFError(f"resolver returned an unreadable address {sockaddr[0]!r}")
        if (
            host_allowed
            or is_public_address(address)
            or allowlist.admits_address(address)
        ):
            continue
        raise SSRFError(f"host resolves to non-public address {address}")
    return _Target(scheme, _normalize_host(host), port, tuple(addresses))


def _checked_url_target(url: str, *, label: str | None = None) -> tuple[str, _Target]:
    try:
        canonical = _strict_canonical_url(url)
        return canonical, _checked_target(canonical)
    except SSRFError as e:
        _log_refusal(e, url, label=label)
        raise


def check_url(url: str, *, log_label: str | None = None) -> None:
    """Check that ``url`` may be called.

    The scheme must be http or https and there must be a host. The host is
    resolved and every address it resolves to must be public (see
    ``is_public_address``) or admitted by ``AGENTIC_OUTBOUND_ALLOW``.

    The URL must also read the same to every HTTP client: a backslash, an
    ASCII control character or any whitespace is refused, and so is a URL
    whose host as ``urllib.parse.urlsplit`` reads it differs from the host
    that is checked. A caller that checks a URL here and then sends it with
    another client therefore checks the host that client connects to.

    This checks the URL as it resolves now. To make the request, use
    ``safe_request`` (or ``pinned_httpx_client``), which connects to the
    address it checked: a URL that passes here can still resolve
    differently a moment later or redirect elsewhere.

    A refusal is logged at WARNING with its reason; ``log_label`` (for
    example ``"custom tool 'x'"``) is added to that line.

    Raises:
        SSRFError: the URL may not be called.
        UnresolvableHostError: (an ``SSRFError``) the host does not resolve.
    """
    _checked_url_target(url, label=log_label)


def check_model_identifier(model: str) -> None:
    """Refuse a model name that is a URL.

    litellm uses some model names as the endpoint to call (for example
    ``huggingface/http://host/path``). A model name that contains ``://`` is
    therefore refused before it reaches litellm.

    Raises:
        UnsafeModelIdentifierError: (a ``ValueError``) the name is a URL.
    """
    if isinstance(model, str) and "://" in model:
        logger.warning("Model name refused: it contains '://' (a URL)")
        raise UnsafeModelIdentifierError(
            "Model name must be a model identifier, not a URL"
        )


def validate_url(url: str) -> None:
    """Static check of ``url``, without a DNS lookup.

    Refuses a scheme other than http/https, a missing host, ``localhost``
    and an address literal in standard form (``127.0.0.1``, ``[::1]``) that
    is not public, unless admitted by ``AGENTIC_OUTBOUND_ALLOW``. Other
    spellings of an address (``127.1``, ``0x7f.0.0.1``, ``2130706433``,
    ``0``) look like host names here and pass: the resolver may still read
    them as an address. This alone does not protect a request: use
    ``check_url`` or ``safe_request``.

    Raises:
        SSRFError: the URL may not be called.
    """
    try:
        _scheme, host, _port = _parse_url(url)
        allowlist = _load_allowlist()
        name = _normalize_host(host)
        if name in allowlist.hosts:
            return
        address = _parse_ip(host)
        if address is None:
            if name == "localhost" or name.endswith(".localhost"):
                raise SSRFError("host is localhost")
            return
        if not (is_public_address(address) or allowlist.admits_address(address)):
            raise SSRFError(f"non-public address literal {address}")
    except SSRFError as e:
        _log_refusal(e, url)
        raise


# ---------------------------------------------------------------------------
# Pinned transport (requests / urllib3)
# ---------------------------------------------------------------------------


@dataclass
class _Deadline:
    """Shuts down every socket of one request when its total time runs out."""

    sockets: list[socket.socket] = field(default_factory=list)
    expired: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    def register(self, sock: socket.socket) -> None:
        with self.lock:
            self.sockets.append(sock)
            if self.expired:
                _shutdown(sock)

    def expire(self) -> None:
        with self.lock:
            self.expired = True
            for sock in self.sockets:
                _shutdown(sock)


def _shutdown(sock: socket.socket) -> None:
    # shutdown(), not close(): it wakes a thread blocked in recv on it.
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


class _PinProbe(Exception):
    """Raised by the import-time probe target, never by a real request."""


def _open_socket(conn: HTTPConnection, family: int, sockaddr: tuple) -> socket.socket:
    """Connect to the checked ``sockaddr``. No name is resolved here."""
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        for option in conn.socket_options or ():
            sock.setsockopt(*option)
        timeout = conn.timeout
        # urllib3 passes a sentinel for "no timeout given": leave the socket
        # default then, as urllib3 itself does.
        if timeout is None or isinstance(timeout, int | float):
            sock.settimeout(timeout)
        if conn.source_address:
            sock.bind(conn.source_address)
        deadline: _Deadline | None = getattr(conn, "_agentic_deadline", None)
        if deadline is not None:
            deadline.register(sock)
        sock.connect(sockaddr)
    except BaseException:
        sock.close()
        raise
    return sock


def _pinned_new_conn(conn: Any) -> socket.socket:
    """Replaces urllib3's ``HTTPConnection._new_conn``: try the checked
    addresses in order, as urllib3 tries the addresses it resolves."""
    target: _Target = conn._agentic_target
    if target is _PROBE_TARGET:
        raise _PinProbe
    error: OSError | None = None
    for family, sockaddr in target.addresses:
        try:
            sock = _open_socket(conn, family, sockaddr)
        except OSError as e:
            error = e
            continue
        sys.audit("http.client.connect", conn, conn.host, conn.port)
        return sock
    if isinstance(error, TimeoutError):
        raise ConnectTimeoutError(
            conn,
            f"Connection to {conn.host} timed out. (connect timeout={conn.timeout})",
        ) from error
    # strerror, not str(error): the message must not name the address.
    detail = (error.strerror if error is not None else None) or "no address"
    raise NewConnectionError(
        conn, f"Failed to establish a new connection: {detail}"
    ) from error


def _pinned_pool_classes(
    target: _Target, deadline: _Deadline | None = None
) -> dict[str, type]:
    """Pool classes whose connections open a socket to ``target`` only.

    The connection keeps the URL's host name as its host, so the Host header,
    SNI and certificate verification all use the name; only the socket goes
    to the checked address.
    """

    class PinnedHTTPConnection(HTTPConnection):
        _agentic_target = target
        _agentic_deadline = deadline
        _new_conn = _pinned_new_conn

    class PinnedHTTPSConnection(HTTPSConnection):
        _agentic_target = target
        _agentic_deadline = deadline
        _new_conn = _pinned_new_conn

    class PinnedHTTPConnectionPool(HTTPConnectionPool):
        ConnectionCls = PinnedHTTPConnection

    class PinnedHTTPSConnectionPool(HTTPSConnectionPool):
        ConnectionCls = PinnedHTTPSConnection

    return {"http": PinnedHTTPConnectionPool, "https": PinnedHTTPSConnectionPool}


class _PinnedAdapter(HTTPAdapter):
    """Transport adapter that sends to one checked endpoint and nowhere else."""

    def __init__(self, target: _Target, deadline: _Deadline | None = None) -> None:
        self._target = target
        self._deadline = deadline
        super().__init__()

    def init_poolmanager(self, *args: Any, **kwargs: Any) -> None:
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = _pinned_pool_classes(
            self._target, self._deadline
        )

    def send(self, request: requests.PreparedRequest, *args: Any, **kwargs: Any):
        parts = urlsplit(request.url or "")
        scheme = parts.scheme.lower()
        endpoint = (
            scheme,
            _normalize_host(parts.hostname or ""),
            parts.port or _DEFAULT_PORTS.get(scheme),
        )
        t = self._target
        if endpoint != (t.scheme, t.host, t.port):
            raise SSRFError("request does not match the checked URL")
        return super().send(request, *args, **kwargs)

    def proxy_manager_for(self, *args: Any, **kwargs: Any):
        raise SSRFError("a proxy was asked for; checked requests use none")


# The probe target: a connection to it raises _PinProbe from _pinned_new_conn.
_PROBE_TARGET = _Target("http", "pin-probe.invalid", 80, ())


def _urllib3_pinning_works() -> bool:
    """Whether urllib3 still opens its sockets through ``_new_conn`` and
    picks its pool class from ``pool_classes_by_scheme``. Both are what the
    pin relies on; if a urllib3 release changes either, checked requests are
    refused rather than sent unpinned. Opens no socket and resolves nothing."""
    try:
        adapter = _PinnedAdapter(_PROBE_TARGET)
        for scheme in ("http", "https"):
            pool = adapter.poolmanager.connection_from_url(
                f"{scheme}://pin-probe.invalid/"
            )
            expected = _pinned_pool_classes(_PROBE_TARGET)[scheme]
            if pool.ConnectionCls.__name__ != expected.ConnectionCls.__name__:
                return False
            conn = pool._new_conn()
            if getattr(conn, "_agentic_target", None) is not _PROBE_TARGET:
                return False
            try:
                conn.connect()
            except _PinProbe:
                continue
            except Exception:  # noqa: BLE001
                return False
            return False
        adapter.close()
        return True
    except Exception:  # noqa: BLE001
        logger.exception("Outbound pinning self-check failed")
        return False


_PINNING_WORKS = _urllib3_pinning_works()
if not _PINNING_WORKS:
    logger.error(
        "Outbound pinning does not work with this urllib3 (%s): every checked "
        "outbound request will be refused",
        getattr(sys.modules.get("urllib3"), "__version__", "unknown version"),
    )


def _ca_bundle_from_env() -> str | bool:
    # The session below does not read the environment (that would also read
    # proxy settings), so honour the CA bundle variables requests would read.
    return (
        os.environ.get("REQUESTS_CA_BUNDLE") or os.environ.get("CURL_CA_BUNDLE") or True
    )


def _send_pinned(
    target: _Target,
    method: str,
    url: str,
    cookies: RequestsCookieJar,
    kwargs: dict[str, Any],
    deadline: _Deadline | None,
) -> tuple[requests.Response, requests.Session]:
    if not _PINNING_WORKS:
        raise SSRFError("pinning self-check failed for this urllib3 version")
    session = requests.Session()
    session.trust_env = False  # no proxy, no netrc: nothing else picks the host
    session.cookies = cookies
    adapter = _PinnedAdapter(target, deadline)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    send_kwargs = dict(kwargs)
    if send_kwargs.get("verify", True) in (True, None):
        send_kwargs["verify"] = _ca_bundle_from_env()
    try:
        resp = session.request(method, url, allow_redirects=False, **send_kwargs)
    except (SSRFError, requests.RequestException):
        session.close()
        raise
    except (ValueError, UnicodeError) as e:
        # Even with allow_redirects=False, requests parses a 3xx response's
        # Location (to set response.next) and raises a bare ValueError or
        # UnicodeDecodeError on a malformed one. Nothing more was sent.
        session.close()
        raise SSRFError("malformed redirect Location") from e
    except BaseException:
        session.close()
        raise
    return resp, session


def _redirect_method(method: str, status: int) -> str:
    # The same rules as requests' Session.rebuild_method.
    if status == 303 and method != "HEAD":
        return "GET"
    if status == 302 and method != "HEAD":
        return "GET"
    if status == 301 and method == "POST":
        return "GET"
    return method


# requests' redirect rules (get_redirect_target, should_strip_auth) need no
# session state: one stateless mixin instance serves every call.
_REDIRECT_RULES = SessionRedirectMixin()

# Headers never carried to the next hop. requests rebuilds Cookie from the
# jar on every redirect (the jar still applies here) and strips
# Proxy-Authorization; Authorization is dropped when the origin changes.
_DROP_ON_EVERY_REDIRECT = ("Cookie", "Proxy-Authorization")


def _read_capped(resp: requests.Response, limit: int) -> None:
    """Read a streamed ``resp`` into ``resp.content``, up to ``limit`` bytes."""
    chunks: list[bytes] = []
    total = 0
    try:
        for chunk in resp.iter_content(64 * 1024):
            total += len(chunk)
            if total > limit:
                raise ResponseTooLargeError(
                    f"Response body is larger than {limit} bytes", response=resp
                )
            chunks.append(chunk)
    finally:
        resp.close()
    resp._content = b"".join(chunks)
    resp._content_consumed = True


@dataclass
class _Clock:
    """The remaining time of a ``total_timeout``, and its timer."""

    deadline_at: float | None
    timer: threading.Timer | None = None
    current: _Deadline | None = None
    expired: bool = False

    def start_hop(self) -> _Deadline | None:
        if self.deadline_at is None:
            return None
        remaining = self.deadline_at - time.monotonic()
        if remaining <= 0:
            self.expired = True
            raise requests.Timeout("Total timeout exceeded")
        self.current = _Deadline()
        self.timer = threading.Timer(remaining, self._expire)
        self.timer.daemon = True
        self.timer.start()
        return self.current

    def _expire(self) -> None:
        self.expired = True
        if self.current is not None:
            self.current.expire()

    def stop_hop(self) -> None:
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None

    def clamp(self, timeout: Any) -> Any:
        """``timeout`` no longer than the remaining time."""
        if self.deadline_at is None:
            return timeout
        remaining = max(self.deadline_at - time.monotonic(), 0.001)
        if timeout is None:
            return remaining
        if isinstance(timeout, tuple):
            return tuple(remaining if t is None else min(t, remaining) for t in timeout)
        return min(timeout, remaining)


def safe_request(
    method: str,
    url: str,
    *,
    follow_redirects: bool = True,
    max_redirects: int = DEFAULT_MAX_REDIRECTS,
    total_timeout: float | None = None,
    max_body_bytes: int | None = None,
    log_label: str | None = None,
    **requests_kwargs: Any,
) -> requests.Response:
    """Make an HTTP request to a user-supplied URL, safely.

    Takes the arguments of ``requests.request(method, url, **requests_kwargs)``
    (``params``, ``data``, ``json``, ``headers``, ``cookies``, ``files``,
    ``auth``, ``timeout``, ``verify``, ``cert``, ``stream``), except:

    - The URL is checked as by ``check_url`` (the host is resolved once and
      every address checked); the connection goes only to those checked
      addresses (in the resolver's order, as requests would try them) and
      the host is never resolved again, so a second DNS answer cannot
      redirect it. For https the certificate is still verified against the
      host name, which is also sent as SNI.
    - Redirects are never followed by requests. With ``follow_redirects``
      (the default) up to ``max_redirects`` are followed here, each
      ``Location`` (relative ones resolved against the current URL) checked
      the same way before it is requested. More than ``max_redirects``
      raises ``requests.TooManyRedirects``; a malformed ``Location`` raises
      ``SSRFError``; an empty one returns the 3xx response. With
      ``follow_redirects=False`` a 3xx response is returned as it is.
    - On a redirect, as with requests: 307/308 keep the method and body
      (a body read from a file object is not rewound, so send bytes);
      301/302/303 change the method as requests does and drop the body.
      ``Cookie`` and ``Proxy-Authorization`` headers are dropped on every
      hop (cookies in ``cookies=`` and set by a response are still sent
      where the cookie jar allows). ``Authorization`` and ``auth`` are
      dropped when the redirect leaves the origin. Every other header, a
      ``cookies=`` dict cookie (it has no domain) and a 307/308 body ARE
      sent to the next host, even another one.
    - Environment proxy settings and netrc are not used (a proxy would
      resolve the host itself). ``REQUESTS_CA_BUNDLE``/``CURL_CA_BUNDLE`` are
      still honoured. ``allow_redirects`` and ``proxies`` are refused with
      ``TypeError``.
    - ``total_timeout`` (seconds) bounds the whole call, redirects and body
      included (``timeout`` only bounds each connect and each read). When
      it runs out the connection is shut down and ``requests.Timeout`` is
      raised. With ``stream=True`` it covers the call up to the response
      headers only.
    - ``max_body_bytes`` caps the response body (not with ``stream=True``):
      a larger body raises ``ResponseTooLargeError`` (a
      ``requests.RequestException``) without reading the rest.
    - A refusal is logged once at WARNING with its reason, the host, the
      hop and ``log_label``.

    The returned response's ``history`` lists the redirects followed.

    Raises:
        SSRFError: the URL, or a redirect, may not be called.
        UnresolvableHostError: (an ``SSRFError``) a host does not resolve.
        requests.RequestException: as requests would (timeouts, connection
            errors, ``TooManyRedirects``), and ``ResponseTooLargeError``.
    """
    for refused in ("allow_redirects", "proxies"):
        if refused in requests_kwargs:
            raise TypeError(f"safe_request() does not accept {refused!r}")
    if max_redirects < 0:
        raise ValueError("max_redirects must be 0 or more")

    kwargs = dict(requests_kwargs)
    stream = bool(kwargs.get("stream", False))
    cap = None if stream else max_body_bytes
    if cap is not None:
        kwargs["stream"] = True
    cookies = merge_cookies(RequestsCookieJar(), kwargs.pop("cookies", None) or {})
    current_method = method.upper()
    current_url = url
    history: list[requests.Response] = []
    clock = _Clock(None if total_timeout is None else time.monotonic() + total_timeout)

    while True:
        hop = len(history)
        try:
            current_url = _strict_canonical_url(current_url, allow_space=hop > 0)
            target = _checked_target(current_url)
        except SSRFError as e:
            _log_refusal(e, current_url, hop=hop, label=log_label)
            raise

        deadline = clock.start_hop()
        try:
            hop_kwargs = kwargs
            if total_timeout is not None:
                hop_kwargs = {**kwargs, "timeout": clock.clamp(kwargs.get("timeout"))}
            try:
                resp, session = _send_pinned(
                    target, current_method, current_url, cookies, hop_kwargs, deadline
                )
            except SSRFError as e:
                _log_refusal(e, current_url, hop=hop, label=log_label)
                raise
            try:
                next_url = _next_hop(resp, follow_redirects)
                if next_url is None:
                    resp.history = history
                    if cap is not None:
                        _read_capped(resp, cap)
                    if not stream:
                        session.close()
                    return resp
                if hop >= max_redirects:
                    raise requests.TooManyRedirects(
                        f"Exceeded {max_redirects} redirects.", response=resp
                    )
            except SSRFError as e:
                _log_refusal(e, current_url, hop=hop + 1, label=log_label)
                resp.close()
                session.close()
                raise
            except BaseException:
                resp.close()
                session.close()
                raise
        except requests.RequestException as e:
            if clock.expired and not isinstance(e, requests.Timeout):
                raise requests.Timeout("Total timeout exceeded") from e
            raise
        except OSError as e:
            if clock.expired:
                raise requests.Timeout("Total timeout exceeded") from e
            raise
        finally:
            clock.stop_hop()

        _prepare_next_hop(kwargs, resp, next_url)
        resp.close()
        session.close()
        history.append(resp)
        current_method = _redirect_method(current_method, resp.status_code)
        current_url = next_url


def _next_hop(resp: requests.Response, follow_redirects: bool) -> str | None:
    """The URL to follow ``resp`` to, or None to return it."""
    if not follow_redirects or resp.status_code not in _REDIRECT_STATUSES:
        return None
    try:
        location = _REDIRECT_RULES.get_redirect_target(resp)
        if not location or not location.strip():
            return None
        return urljoin(resp.url, location)
    except (ValueError, UnicodeError) as e:
        raise SSRFError("malformed redirect Location") from e


def _prepare_next_hop(
    kwargs: dict[str, Any], resp: requests.Response, next_url: str
) -> None:
    kwargs.pop("params", None)  # already part of the URL just requested
    headers = CaseInsensitiveDict(kwargs.get("headers") or {})
    for name in _DROP_ON_EVERY_REDIRECT:
        headers.pop(name, None)
    if resp.status_code not in (307, 308):
        for body_key in ("data", "json", "files"):
            kwargs.pop(body_key, None)
        for name in ("Content-Type", "Content-Length", "Transfer-Encoding"):
            headers.pop(name, None)
    if _REDIRECT_RULES.should_strip_auth(resp.url, next_url):
        headers.pop("Authorization", None)
        kwargs.pop("auth", None)
    kwargs["headers"] = headers


# ---------------------------------------------------------------------------
# Pinned transport (httpx), for libraries that take their own client
# ---------------------------------------------------------------------------


def _httpx_pinned_backend(target: _Target) -> Any:
    import httpcore

    class _PinnedBackend(httpcore.NetworkBackend):
        """Opens TCP connections to the checked addresses only."""

        def __init__(self) -> None:
            self._inner = httpcore.SyncBackend()

        def connect_tcp(
            self,
            host: str,
            port: int,
            timeout: float | None = None,
            local_address: str | None = None,
            socket_options: Any = None,
        ) -> Any:
            if (_normalize_host(host), port) != (target.host, target.port):
                raise SSRFError("connection does not match the checked URL")
            if target is _PROBE_TARGET:
                raise _PinProbe
            error: Exception | None = None
            for _family, sockaddr in target.addresses:
                try:
                    # An address literal: nothing is resolved.
                    return self._inner.connect_tcp(
                        str(sockaddr[0]),
                        port,
                        timeout=timeout,
                        local_address=local_address,
                        socket_options=socket_options,
                    )
                except (httpcore.ConnectError, httpcore.ConnectTimeout) as e:
                    error = e
            if error is not None:
                raise error
            raise httpcore.ConnectError("no address")

        def connect_unix_socket(self, *args: Any, **kwargs: Any) -> Any:
            raise SSRFError("unix sockets are not used for checked requests")

        def sleep(self, seconds: float) -> None:
            self._inner.sleep(seconds)

    return _PinnedBackend()


def _pinned_httpx_transport(target: _Target, verify: Any, cert: Any) -> Any:
    import httpcore
    import httpx

    class _PinnedTransport(httpx.HTTPTransport):
        """An ``httpx.HTTPTransport`` whose pool connects to ``target`` only,
        and that refuses a request for any other endpoint."""

        def __init__(self) -> None:
            super().__init__(verify=verify, cert=cert, trust_env=False)
            ssl_context = httpx.create_ssl_context(
                verify=verify, cert=cert, trust_env=False
            )
            # Replace the pool httpx built with one on the pinned backend;
            # handle_request (and its exception mapping) stays httpx's own.
            self._pool.close()
            self._pool = httpcore.ConnectionPool(
                ssl_context=ssl_context,
                http1=True,
                http2=False,
                retries=0,
                network_backend=_httpx_pinned_backend(target),
            )

        def handle_request(self, request: httpx.Request) -> httpx.Response:
            scheme = request.url.scheme.lower()
            endpoint = (
                scheme,
                _normalize_host(request.url.host),
                request.url.port or _DEFAULT_PORTS.get(scheme),
            )
            if endpoint != (target.scheme, target.host, target.port):
                raise SSRFError("request does not match the checked URL")
            return super().handle_request(request)

    return _PinnedTransport()


def pinned_httpx_client(
    url: str,
    *,
    timeout: Any = None,
    verify: Any = True,
    cert: Any = None,
    headers: Any = None,
    cookies: Any = None,
    log_label: str | None = None,
) -> Any:
    """An ``httpx.Client`` that sends only to ``url``'s checked endpoint.

    ``url`` is checked as by ``check_url``: its host is resolved once, here.
    The client then connects only to those checked addresses, for every
    request it sends (litellm retries included), and refuses a request for
    any other scheme, host or port. It never follows a redirect, never uses
    a proxy (``trust_env=False``) and speaks HTTP/1.1. For https the
    certificate is verified against the host name, also sent as SNI.

    Use it for a library that takes its own httpx client. Close it after use.

    Raises:
        SSRFError: ``url`` may not be called.
    """
    import httpx

    if isinstance(verify, str):
        # A CA bundle path (file or directory), as requests takes it; httpx
        # wants an SSL context.
        import ssl

        verify = (
            ssl.create_default_context(capath=verify)
            if os.path.isdir(verify)
            else ssl.create_default_context(cafile=verify)
        )
    _canonical, target = _checked_url_target(url, label=log_label)
    if not _httpx_pinning_works():
        error = SSRFError("pinning self-check failed for this httpx version")
        _log_refusal(error, url, label=log_label)
        raise error
    return httpx.Client(
        transport=_pinned_httpx_transport(target, verify, cert),
        timeout=timeout if timeout is not None else httpx.Timeout(5.0),
        headers=headers,
        cookies=cookies,
        follow_redirects=False,
        trust_env=False,
    )


@functools.lru_cache(maxsize=1)
def _httpx_pinning_works() -> bool:
    """Whether httpx's transport still sends through its ``_pool`` (which
    ``_PinnedTransport`` replaces). Opens no socket and resolves nothing."""
    try:
        import httpx

        transport = _pinned_httpx_transport(_PROBE_TARGET, True, None)
        try:
            transport.handle_request(httpx.Request("GET", "http://pin-probe.invalid/"))
        except _PinProbe:
            return True
        finally:
            transport.close()
    except Exception:  # noqa: BLE001
        logger.exception("Outbound httpx pinning self-check failed")
    logger.error("Outbound httpx pinning does not work with this httpx version")
    return False

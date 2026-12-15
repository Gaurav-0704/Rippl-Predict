# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""Fetch a user-supplied URL without letting it reach internal services (SSRF).

``POST /predict/url`` fetches whatever URL the caller sends. Without checks,
a caller could point it at ``http://169.254.169.254/`` (cloud metadata),
``http://localhost:...`` or an address on the host's private network and
use the server as a proxy. This module closes that hole:

* Only ``http`` and ``https`` on ports 80 and 443, with no ``user:pass@``.
* The hostname is resolved once and *every* resolved address must be a
  public (globally routable) IP. Loopback, private, link-local, reserved,
  multicast, CGNAT and IPv4-mapped private addresses are refused.
* The connection is pinned to the IP that passed the check (the hostname is
  kept for TLS SNI, certificate verification and the Host header), so a DNS
  answer that changes between check and connect (DNS rebinding) cannot
  redirect the request.
* Redirects are not followed automatically. Each hop is re-validated, up to
  a small limit.
* Connect and read timeouts, an overall deadline, a response size cap and a
  ``text/html`` content-type check bound the work an attacker can cause.

Environment proxies (``HTTP(S)_PROXY``) are deliberately ignored: a proxy
would make the IP check meaningless.
"""

from __future__ import annotations

import ipaddress
import socket
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import certifi
import urllib3

ALLOWED_SCHEMES = {"http": 80, "https": 443}
MAX_URL_LENGTH = 2048
MAX_REDIRECTS = 3
MAX_BYTES = 2 * 1024 * 1024  # 2 MiB of HTML is plenty for one article
CONNECT_TIMEOUT_S = 5.0
READ_TIMEOUT_S = 10.0
TOTAL_DEADLINE_S = 20.0
ALLOWED_CONTENT_TYPES = ("text/html", "application/xhtml+xml")
_REDIRECT_CODES = {301, 302, 303, 307, 308}


class UnsafeURLError(ValueError):
    """The URL points somewhere the server must not fetch."""


class FetchError(ValueError):
    """The URL was allowed but fetching it failed or broke a limit."""


@dataclass
class RawResponse:
    """Minimal response returned by an opener."""

    status: int
    headers: dict[str, str]
    chunks: Iterator[bytes]

    def close(self) -> None:  # pragma: no cover - overridden by real opener
        return None


Resolver = Callable[[str, int], list[str]]
Opener = Callable[[str, str, int, str, str, str], RawResponse]


def _default_resolver(host: str, port: int) -> list[str]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise FetchError(f"Could not resolve host {host!r}.") from e
    return sorted({info[4][0] for info in infos})


def is_public_ip(ip: str) -> bool:
    """True only for globally routable unicast addresses."""
    addr = ipaddress.ip_address(ip.split("%", 1)[0])  # drop IPv6 zone id
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return addr.is_global and not addr.is_multicast


@dataclass(frozen=True)
class Target:
    scheme: str
    host: str
    port: int
    path: str
    ip: str


def validate_url(url: str, resolver: Resolver = _default_resolver) -> Target:
    """Check ``url`` and return a target pinned to a vetted IP address.

    Raises:
        UnsafeURLError: scheme, port, credentials or resolved IPs not allowed.
        FetchError: the host could not be resolved.
    """
    if len(url) > MAX_URL_LENGTH:
        raise UnsafeURLError("URL is too long.")
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise UnsafeURLError("Only http and https URLs are allowed.")
    if parts.username is not None or parts.password is not None:
        raise UnsafeURLError("URLs with credentials are not allowed.")
    host = parts.hostname
    if not host:
        raise UnsafeURLError("URL has no host.")
    try:
        port = parts.port or ALLOWED_SCHEMES[scheme]
    except ValueError as e:
        raise UnsafeURLError("URL has an invalid port.") from e
    if port != ALLOWED_SCHEMES[scheme]:
        raise UnsafeURLError("Only the default port for http/https is allowed.")

    ips = resolver(host, port)
    if not ips:
        raise FetchError(f"Could not resolve host {host!r}.")
    if not all(is_public_ip(ip) for ip in ips):
        raise UnsafeURLError("URL resolves to a private or reserved address.")

    path = parts.path or "/"
    if parts.query:
        path = f"{path}?{parts.query}"
    return Target(scheme=scheme, host=host, port=port, path=path, ip=ips[0])


def _pinned_opener(
    scheme: str, host: str, port: int, path: str, ip: str, user_agent: str
) -> RawResponse:
    """Open ``path`` on ``ip`` while presenting ``host`` for TLS and Host."""
    timeout = urllib3.Timeout(connect=CONNECT_TIMEOUT_S, read=READ_TIMEOUT_S)
    if scheme == "https":
        pool: urllib3.HTTPConnectionPool = urllib3.HTTPSConnectionPool(
            ip,
            port,
            timeout=timeout,
            retries=False,
            cert_reqs="CERT_REQUIRED",
            ca_certs=certifi.where(),
            server_hostname=host,
            assert_hostname=host,
        )
    else:
        pool = urllib3.HTTPConnectionPool(ip, port, timeout=timeout, retries=False)
    host_header = host if port == ALLOWED_SCHEMES[scheme] else f"{host}:{port}"
    try:
        resp = pool.urlopen(
            "GET",
            path,
            headers={"Host": host_header, "User-Agent": user_agent, "Accept": "text/html"},
            redirect=False,
            preload_content=False,
            assert_same_host=False,
        )
    except urllib3.exceptions.HTTPError as e:
        pool.close()
        raise FetchError(f"Could not fetch the URL ({type(e).__name__}).") from e

    def chunks() -> Iterator[bytes]:
        try:
            yield from resp.stream(64 * 1024)
        except urllib3.exceptions.HTTPError as e:
            raise FetchError(f"Fetching the URL failed ({type(e).__name__}).") from e
        finally:
            resp.release_conn()
            pool.close()

    raw = RawResponse(status=resp.status, headers=dict(resp.headers.items()), chunks=chunks())
    raw.close = lambda: (resp.release_conn(), pool.close())  # type: ignore[method-assign]
    return raw


def _header(headers: dict[str, str], name: str) -> str:
    for k, v in headers.items():
        if k.lower() == name:
            return v
    return ""


def safe_get(
    url: str,
    *,
    user_agent: str,
    resolver: Resolver = _default_resolver,
    opener: Opener = _pinned_opener,
    max_bytes: int = MAX_BYTES,
    max_redirects: int = MAX_REDIRECTS,
    deadline_s: float = TOTAL_DEADLINE_S,
) -> tuple[str, bytes, str]:
    """Fetch an HTML page safely.

    Returns ``(final_url, body_bytes, content_type)``.

    Raises:
        UnsafeURLError: the URL, or any redirect target, is not allowed.
        FetchError: network failure, bad status, wrong type, or a limit hit.
    """
    start = time.monotonic()
    current = url
    for _hop in range(max_redirects + 1):
        target = validate_url(current, resolver)
        resp = opener(target.scheme, target.host, target.port, target.path, target.ip, user_agent)
        if resp.status in _REDIRECT_CODES:
            resp.close()
            location = _header(resp.headers, "location")
            if not location:
                raise FetchError("Redirect without a Location header.")
            current = urljoin(current, location)
            continue
        if not 200 <= resp.status < 300:
            resp.close()
            raise FetchError(f"The page returned HTTP {resp.status}.")

        ctype = _header(resp.headers, "content-type")
        if not ctype.lower().startswith(ALLOWED_CONTENT_TYPES):
            resp.close()
            raise FetchError("The URL is not an HTML page.")
        declared = _header(resp.headers, "content-length")
        if declared.isdigit() and int(declared) > max_bytes:
            resp.close()
            raise FetchError("The page is too large.")

        body = bytearray()
        try:
            for chunk in resp.chunks:
                body.extend(chunk)
                if len(body) > max_bytes:
                    raise FetchError("The page is too large.")
                if time.monotonic() - start > deadline_s:
                    raise FetchError("Fetching the page took too long.")
        finally:
            resp.close()
        return current, bytes(body), ctype
    raise FetchError("Too many redirects.")

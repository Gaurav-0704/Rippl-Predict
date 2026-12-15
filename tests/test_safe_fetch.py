# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""SSRF protection for URL scoring. No test touches the network."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app
from ripplpredict.safe_fetch import (
    FetchError,
    RawResponse,
    UnsafeURLError,
    is_public_ip,
    safe_get,
    validate_url,
)

PUBLIC_IP = "93.184.216.34"
HTML = {"Content-Type": "text/html; charset=utf-8"}
PAGE = b"<html><head><title>Hi</title></head><body><article>hello world</article></body></html>"


def resolver_for(mapping: dict[str, list[str]]):
    def resolve(host: str, port: int) -> list[str]:
        return mapping.get(host, [PUBLIC_IP])

    return resolve


class FakeOpener:
    """Serves canned responses keyed by host and records each request."""

    def __init__(self, responses: dict[str, RawResponse]):
        self.responses = responses
        self.calls: list[tuple[str, str, str]] = []

    def __call__(self, scheme, host, port, path, ip, user_agent):
        self.calls.append((host, path, ip))
        return self.responses[host]


def ok(body: bytes = PAGE, headers: dict[str, str] | None = None) -> RawResponse:
    return RawResponse(status=200, headers=headers or HTML, chunks=iter([body]))


# ---------------------------------------------------------------------------
# IP classification
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1",
        "10.0.0.5",
        "172.16.3.4",
        "192.168.1.1",
        "169.254.169.254",  # cloud metadata
        "100.64.0.1",  # CGNAT
        "0.0.0.0",
        "224.0.0.1",
        "::1",
        "fe80::1",
        "fc00::1",
        "::ffff:127.0.0.1",  # IPv4-mapped loopback
        "::ffff:169.254.169.254",
    ],
)
def test_non_public_ips_rejected(ip):
    assert not is_public_ip(ip)


@pytest.mark.parametrize("ip", [PUBLIC_IP, "8.8.8.8", "2606:4700:4700::1111"])
def test_public_ips_allowed(ip):
    assert is_public_ip(ip)


# ---------------------------------------------------------------------------
# URL validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/x",
        "gopher://example.com/",
        "http://user:pass@example.com/",
        "http://example.com:8080/",
        "https://example.com:22/",
        "http:///nohost",
        "http://example.com/" + "a" * 3000,
    ],
)
def test_bad_urls_rejected(url):
    with pytest.raises(UnsafeURLError):
        validate_url(url, resolver_for({}))


@pytest.mark.parametrize(
    "url", ["http://127.0.0.1/", "http://[::1]/", "http://169.254.169.254/latest/meta-data/"]
)
def test_ip_literal_private_rejected(url):
    with pytest.raises(UnsafeURLError):
        validate_url(
            url,
            resolver_for(
                {"127.0.0.1": ["127.0.0.1"], "::1": ["::1"], "169.254.169.254": ["169.254.169.254"]}
            ),
        )


def test_hostname_resolving_to_private_ip_rejected():
    with pytest.raises(UnsafeURLError):
        validate_url("https://internal.example/", resolver_for({"internal.example": ["10.1.2.3"]}))


def test_mixed_public_and_private_answers_rejected():
    resolver = resolver_for({"split.example": [PUBLIC_IP, "127.0.0.1"]})
    with pytest.raises(UnsafeURLError):
        validate_url("https://split.example/", resolver)


def test_valid_url_is_pinned_to_vetted_ip():
    t = validate_url("https://news.example/a?b=1", resolver_for({}))
    assert (t.host, t.port, t.path, t.ip) == ("news.example", 443, "/a?b=1", PUBLIC_IP)


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------
def test_fetch_ok_connects_to_vetted_ip():
    opener = FakeOpener({"news.example": ok()})
    final, body, ctype = safe_get(
        "https://news.example/story", user_agent="t", resolver=resolver_for({}), opener=opener
    )
    assert body == PAGE and final == "https://news.example/story"
    assert opener.calls == [("news.example", "/story", PUBLIC_IP)]


def test_redirect_to_private_host_blocked():
    redirect = RawResponse(
        status=302, headers={"Location": "http://metadata.internal/"}, chunks=iter([])
    )
    opener = FakeOpener({"news.example": redirect})
    resolver = resolver_for({"metadata.internal": ["169.254.169.254"]})
    with pytest.raises(UnsafeURLError):
        safe_get("https://news.example/", user_agent="t", resolver=resolver, opener=opener)
    assert len(opener.calls) == 1  # never connected to the redirect target


def test_redirect_to_public_host_followed():
    redirect = RawResponse(status=301, headers={"location": "/moved"}, chunks=iter([]))
    responses = iter([redirect, ok()])

    def opener(scheme, host, port, path, ip, ua):
        return next(responses)

    final, body, _ = safe_get(
        "https://news.example/old", user_agent="t", resolver=resolver_for({}), opener=opener
    )
    assert final == "https://news.example/moved" and body == PAGE


def test_redirect_loop_capped():
    def opener(scheme, host, port, path, ip, ua):
        return RawResponse(status=302, headers={"Location": "/again"}, chunks=iter([]))

    with pytest.raises(FetchError, match="Too many redirects"):
        safe_get("https://news.example/", user_agent="t", resolver=resolver_for({}), opener=opener)


def test_oversized_body_rejected_while_streaming():
    big = RawResponse(status=200, headers=HTML, chunks=iter([b"x" * 600, b"x" * 600]))
    with pytest.raises(FetchError, match="too large"):
        safe_get(
            "https://news.example/",
            user_agent="t",
            resolver=resolver_for({}),
            opener=FakeOpener({"news.example": big}),
            max_bytes=1000,
        )


def test_oversized_content_length_rejected_before_reading():
    headers = {**HTML, "Content-Length": "999999999"}
    with pytest.raises(FetchError, match="too large"):
        safe_get(
            "https://news.example/",
            user_agent="t",
            resolver=resolver_for({}),
            opener=FakeOpener({"news.example": ok(headers=headers)}),
        )


def test_non_html_rejected():
    resp = ok(body=b"{}", headers={"Content-Type": "application/json"})
    with pytest.raises(FetchError, match="not an HTML"):
        safe_get(
            "https://news.example/",
            user_agent="t",
            resolver=resolver_for({}),
            opener=FakeOpener({"news.example": resp}),
        )


def test_error_status_rejected():
    resp = RawResponse(status=500, headers=HTML, chunks=iter([]))
    with pytest.raises(FetchError, match="HTTP 500"):
        safe_get(
            "https://news.example/",
            user_agent="t",
            resolver=resolver_for({}),
            opener=FakeOpener({"news.example": resp}),
        )


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize(
    "url",
    ["http://127.0.0.1:8000/health", "http://169.254.169.254/latest/meta-data/", "http://[::1]/"],
)
def test_predict_url_blocks_internal_targets(client, url):
    res = client.post("/predict/url", json={"url": url})
    assert res.status_code == 400
    assert "not allowed" in res.json()["detail"]


def test_predict_url_rejects_non_http_scheme(client):
    res = client.post("/predict/url", json={"url": "file:///etc/passwd"})
    assert res.status_code == 422  # rejected by the HttpUrl schema


def test_predict_url_scores_public_page(client, monkeypatch):
    body = (
        b"<html><head><title>Tech news today</title></head><body><article>"
        + (b"Great new phone launches with amazing features. " * 40)
        + b"</article></body></html>"
    )
    # Swap the real DNS resolver and socket opener for fakes at the call site.
    from ripplpredict import scrape

    monkeypatch.setattr(
        scrape,
        "safe_get",
        lambda url, user_agent: safe_get(
            url,
            user_agent=user_agent,
            resolver=lambda h, p: [PUBLIC_IP],
            opener=lambda *a: ok(body=body),
        ),
    )
    res = client.post("/predict/url", json={"url": "https://news.example/tech/story"})
    assert res.status_code == 200, res.text
    assert 0.0 <= res.json()["classification"]["popular_probability"] <= 1.0

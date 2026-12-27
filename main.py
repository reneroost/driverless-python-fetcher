"""
zendriver sidecar — FastAPI service for CDP-native Chrome fetching.

VERSION: 2.0.0

WHY THIS EXISTS
---------------
news-scraper's Chrome engine, beside the camoufox (Firefox) sidecar, and one of
the two browser fallbacks for curl_cffi. zendriver (the maintained fork of
nodriver) drives a real Google Chrome directly over CDP: no Playwright layer,
no init scripts, no patched getters, and no Runtime.enable broadcast — Chrome
manages its own execution contexts.

AS CURL_CFFI'S FALLBACK
-----------------------
On 2026-10-11 every strategy prod routes to curl_cffi was run through it
(news-scraper's bench/: its own strategies via /trend/test and /content/test,
3 attempts, DataImpulse): 43 of 43 trend lists and 48 of 49 article pages,
against 43/43 and 49/49 for curl_cffi on the same pages. The miss is wsj.com
(DataDome). It also passed Sky News's Akamai on 7 of 10 single attempts, which
neither curl_cffi nor camoufox has. Costs: median 7 s a fetch against 2.5 s,
~0.9-1.0 MB of proxy traffic against ~77 KB, ~0.66 GB of memory (0.76 GB
peak). news-scraper's FETCHERS.md is the runbook for switching to it.

VERSIONS
--------
zendriver 0.17.1 (requirements.txt). The browser is the host's Google Chrome
(NODRIVER_CHROME_EXECUTABLE=/usr/bin/google-chrome), which updates with the
OS packages — a real, current Chrome is the point.

HEADED, NOT HEADLESS
--------------------
Run it headed on a virtual display (the systemd unit wraps it in xvfb-run).
Measured 2026-10-11, headless Chrome under zendriver presents a Chrome user
agent with NO Client Hints (no Sec-CH-UA headers, empty
navigator.userAgentData) and an 800x600 screen. zendriver strips "Headless"
from the UA with an override that carries no UA metadata, and real Chrome never
looks like that. Headed Chrome reports its own complete, consistent identity,
with nothing overridden. NODRIVER_HEADLESS=1 still works for quick local runs.

Checked on the VPS itself (2026-10-11; Chrome 154 under xwfb-run, no GPU, 2
cores): full Client Hints, a 1920x1080 screen, and 27 of 42 single-attempt
fetches of the hard sources passed (Sky News 5 of 6) — in line with the laptop.
WebGL is unavailable there; enabling SwiftShader (NODRIVER_EXTRA_ARGS=
--enable-unsafe-swiftshader) made no difference (14/21 vs 13/21), so Chrome's
default stands. NODRIVER_EXTRA_ARGS takes any extra Chrome flags, space-separated.

PER FETCH
---------
1. Timezone from the exit IP: one lookup at ip-api.com through the same proxy
   session the page will use. Production exits are random, so the region
   timezone Java sends would contradict the IP; it is used only without a
   proxy. If the lookup fails, the fetch fails and Java retries on a fresh exit.
2. A new browser context with its own proxy (PROXY HANDLING) and cookie jar.
3. Network events: the main document's real status, headers and body come from
   CDP, not from the page.
4. Page.navigate with the referrer, so Chrome itself sets Referer and a
   consistent Sec-Fetch-Site. Accept-Language is Chrome's own, consistent with
   navigator.languages.
5. A Cloudflare interstitial (403/503 with cf-mitigated: challenge, or a
   challenge marker in the page) is given time to solve itself and reload; the
   status returned is the reloaded page's.
6. A non-HTML document (a JSON API) is returned as served — Chrome wraps JSON
   in an HTML viewer page otherwise.
7. Dwell or selector wait.
8. The HTML, once the page has settled: some pages reload themselves right
   after loading (globalnews.ca), and read mid-reload the document stops
   inside <head>.
Images, media, fonts and ad/tracking requests are failed inside the browser
throughout, which halved the proxy traffic per fetch (1.6-1.8 MB to ~1 MB).
Everything spends from one deadline (timeout_seconds), because Java's read
timeout counts as the sidecar being down; a page that is not parsed or settled
by then fails the fetch, so Java retries on a fresh exit rather than receiving a
half-built page.

BROWSER LIFECYCLE
-----------------
One Chrome process, relaunched by the next fetch if it dies and recycled every
BROWSER_RECYCLE_AFTER_FETCHES fetches.

PROXY HANDLING
--------------
Chrome cannot log in to a proxy by itself, so zendriver gives each context a small
local proxy that adds the login and passes everything on. Chrome closes its
connections with the context; the local listener stays, idle, until the browser is
recycled.

The proxy is also what keeps a page away from this host, where news-scraper and
news-backend listen on loopback without a login. By default Chrome skips the
proxy for loopback and link-local addresses, so a publisher's redirect or script
reached them, and a redirect's internal answer came back as the page.
PROXY_BYPASS_LIST takes that exception away. A fetch without a proxy_url has no
such protection; news-scraper always sends one. After a zendriver or Chrome
upgrade, check with news-scraper's bench/loopback.py.

ENDPOINTS
---------
  POST /api/v1/fetch            — fetch a URL
  GET  /api/v1/browser-version  — {"version": "155.0.8059.39", "major": "155"}
  GET  /health                  — 200 while Chrome runs, else 503
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import random
import shutil
import signal
import urllib.request
from contextlib import asynccontextmanager, suppress
from enum import Enum
from pathlib import Path

import uvicorn
import zendriver as nodriver
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

MAX_CONCURRENT_FETCHES  = 1
DEFAULT_TIMEOUT_SECONDS = 30

# The largest page read, in unpacked bytes: what Java accepts (scraper.outbound.max-document-bytes),
# and light-python-fetcher's limit too. Without it a 300 MB page, or a 2 MB one that unpacks to
# 1.5 GB, filled the unit's MemoryMax and Java fetched it again.
MAX_PAGE_BYTES = 16 * 1024 * 1024

# Must match SidecarClient.ERROR_TOO_LARGE in the Java codebase, which does not retry it.
ERROR_TOO_LARGE = "too_large"

# Recycle Chrome after this many fetches, so per-process growth stays bounded.
BROWSER_RECYCLE_AFTER_FETCHES = 50

# Chrome's own token for "no exception for loopback and link-local" (PROXY HANDLING).
PROXY_BYPASS_LIST = ["<-loopback>"]

# The proxy's exit IP and its timezone, asked through the proxy itself.
EXIT_GEO_URL             = "http://ip-api.com/json?fields=status,message,query,timezone"
EXIT_GEO_TIMEOUT_SECONDS = 10

# Cloudflare's managed challenge answers with HTTP 403 (or 503) and an
# interstitial a real browser solves on its own, then reloads into the page.
# Recognised by Cloudflare's own `cf-mitigated: challenge` header, else by a
# marker in the page: the inline `window._cf_chl_opt = {...}` of a managed
# challenge, or the Turnstile script a site's own wall loads. Only a 403/503 is
# checked, so a real page that embeds Turnstile is never mistaken for a wall.
CHALLENGE_STATUSES = frozenset({403, 503})
CHALLENGE_MARKERS  = ("_cf_chl_opt", "challenges.cloudflare.com/turnstile")
CHALLENGE_WAIT_MS  = 15_000
POLL_SECONDS       = 0.1

# ── ReferrerHint ──────────────────────────────────────────────────────────────


class ReferrerHint(str, Enum):
    """
    Mirror of the Java ReferrerHint enum.
    Values must stay in sync with ReferrerHint.sidecarValue() in Java.
    """
    GOOGLE_SEARCH = "google_search"
    GOOGLE_NEWS   = "google_news"
    TWITTER       = "twitter"
    DIRECT        = "direct"


_REFERRER_URL: dict[ReferrerHint, str] = {
    ReferrerHint.GOOGLE_SEARCH: "https://www.google.com/",
    ReferrerHint.GOOGLE_NEWS:   "https://news.google.com/",
    ReferrerHint.TWITTER:       "https://t.co/",
    ReferrerHint.DIRECT:        "",
}

# ── DTOs ──────────────────────────────────────────────────────────────────────


class NoDriverFetchRequest(BaseModel):
    """
    Wire-format request: news-scraper's NativeBrowserFetchRequest, sent by
    BrowserSidecarFetcher.

    timezone_id is used only when there is no proxy_url (see PER FETCH);
    locale_tag and accept_language are accepted and ignored, because Chrome's
    own Accept-Language stays consistent with navigator.languages and a header
    override would not.
    """
    url:                 str
    proxy_url:           str | None = Field(default=None)
    locale_tag:          str        = Field(default="en-US")
    timezone_id:         str        = Field(default="America/New_York")
    accept_language:     str        = Field(default="en-US,en;q=0.9")
    referrer_hint:       str        = Field(default="direct")
    default_wait_millis: int        = Field(default=1500, ge=0)
    timeout_seconds:     int        = Field(default=DEFAULT_TIMEOUT_SECONDS, ge=1, le=120)
    wait_for_selector:   str | None = Field(default=None)


class NoDriverFetchResponse(BaseModel):
    html:        str | None = None
    final_url:   str | None = None
    # The site's status; 0 when no answer of it arrived, and then error says why.
    status_code: int
    error:       str | None = None


# ── Application state ─────────────────────────────────────────────────────────

_state: dict[str, object] = {}
_fetch_semaphore: asyncio.Semaphore | None = None


# ── Browser lifecycle ─────────────────────────────────────────────────────────

def _browser_config() -> nodriver.Config:
    headless: bool  = os.environ.get("NODRIVER_HEADLESS", "1").strip() != "0"
    executable: str = os.environ.get("NODRIVER_CHROME_EXECUTABLE", "").strip()

    browser_args: list[str] = [
        # Required on VPS: prevents Chrome crashing when /dev/shm is too small.
        "--disable-dev-shm-usage",
        "--no-first-run",
        "--no-default-browser-check",
        "--mute-audio",
    ]
    if not headless:
        browser_args += ["--window-size=1920,1080", "--window-position=0,0"]
    # Extra Chrome flags for one deployment, space-separated (the systemd unit sets them).
    browser_args += os.environ.get("NODRIVER_EXTRA_ARGS", "").split()

    # --no-sandbox is required when running as root (uid 0). The service file
    # specifies a non-root user; this guard is for container environments.
    if os.getuid() == 0:
        browser_args.append("--no-sandbox")
        log.warning("Running as root — appending --no-sandbox. Prefer a non-root User=.")

    config_kwargs: dict = {"headless": headless, "browser_args": browser_args}
    if executable:
        config_kwargs["browser_executable_path"] = executable
    else:
        log.warning("NODRIVER_CHROME_EXECUTABLE not set — using zendriver's auto-detected Chrome.")
    return nodriver.Config(**config_kwargs)


async def _launch_browser() -> None:
    config  = _browser_config()
    browser = await nodriver.Browser.create(config)
    _state["browser"] = browser
    _state["fetches"] = 0
    log.info("zendriver / Chrome launched. headless=%s | executable=%s",
             config.headless, config.browser_executable_path)


def _kill_tree(pid: int) -> None:
    """Kills a process and all it has started. A stuck one outlives its parent, with its memory and connections."""
    children: list[str] = []
    for listing in Path(f"/proc/{pid}/task").glob("*/children"):
        with suppress(FileNotFoundError, ProcessLookupError):  # that thread has just ended
            children += listing.read_text().split()
    with suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)
    for child in children:
        _kill_tree(int(child))


async def _close_browser() -> None:
    """
    Kills Chrome, so that whatever still waits for it fails, and clears up after it.
    Asking it to close would wait for ever on a Chrome that is stuck, and there is
    nothing to save: every fetch has its own context, thrown away at its end.
    """
    browser = _state.pop("browser", None)
    if browser is None:
        return
    _kill_tree(browser._process.pid)
    await asyncio.to_thread(browser._process.wait)
    try:
        # Bounded, as it writes to a connection that has just been cut.
        await asyncio.wait_for(browser.stop(), timeout=2)
    except Exception as exc:
        log.warning("browser.stop() failed: %s", _first_line(exc))
    # stop() removes the temporary profile as its last step, so not when it fails.
    await asyncio.to_thread(shutil.rmtree, browser.config.user_data_dir, ignore_errors=True)


def _browser_alive(browser) -> bool:
    connection = getattr(browser, "connection", None)
    return (browser is not None and not browser.stopped
            and connection is not None and not connection.closed)


async def _ensure_browser():
    """
    The live browser, relaunched first if the previous one has gone or has
    served BROWSER_RECYCLE_AFTER_FETCHES fetches. Chrome can die under the
    sidecar (a crash, or the unit's MemoryMax killing it) while this process
    stays up; without this every later fetch would fail until a manual
    restart. Called under the fetch semaphore, so a relaunch never races a fetch.
    """
    browser = _state.get("browser")
    if _browser_alive(browser):
        if _state["fetches"] < BROWSER_RECYCLE_AFTER_FETCHES:
            _state["fetches"] += 1
            return browser
        log.info("Recycling the browser after %d fetches.", _state["fetches"])
    else:
        log.error("Browser is not connected — relaunching it.")
    await _close_browser()
    await _launch_browser()
    _state["fetches"] = 1
    return _state["browser"]


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _fetch_semaphore
    _fetch_semaphore = asyncio.Semaphore(MAX_CONCURRENT_FETCHES)
    await _launch_browser()
    try:
        yield
    finally:
        log.info("Shutting down zendriver sidecar...")
        await _close_browser()
        log.info("zendriver sidecar shutdown complete.")


app = FastAPI(title="zendriver-sidecar", version="2.0.0", lifespan=lifespan)


# ── Core fetch logic ──────────────────────────────────────────────────────────

def _resolve_referrer_hint(raw: str) -> ReferrerHint:
    try:
        return ReferrerHint(raw)
    except ValueError:
        log.warning("Unknown referrer_hint %r — defaulting to DIRECT.", raw)
        return ReferrerHint.DIRECT


def _remaining(deadline: float) -> float:
    return deadline - asyncio.get_running_loop().time()


def _exit_timezone(proxy_url: str) -> str:
    """The proxy exit's timezone, asked through the proxy. Blocking: run in a thread."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy_url}))
    with opener.open(EXIT_GEO_URL, timeout=EXIT_GEO_TIMEOUT_SECONDS) as response:
        data = json.loads(response.read())
    if data.get("status") != "success" or not data.get("timezone"):
        raise RuntimeError(f"exit geo lookup failed: {data.get('message') or data}")
    return data["timezone"]


async def _dwell(tab: nodriver.Tab, base_wait_ms: int) -> None:
    """
    Scripted dwell with a randomised split around one natural scroll, so the
    timing histogram does not cluster into a recognisable machine pattern.
    """
    try:
        jitter      = random.randint(0, base_wait_ms // 3)
        total_wait  = base_wait_ms + jitter
        split_ratio = random.uniform(0.45, 0.65)
        pre_scroll  = int(total_wait * split_ratio)
        post_scroll = total_wait - pre_scroll

        await asyncio.sleep(pre_scroll / 1000)
        await tab.evaluate(f"window.scrollBy(0, {random.randint(100, 350)})")
        await asyncio.sleep(post_scroll / 1000)
    except Exception as exc:
        log.debug("Dwell interrupted — proceeding with content extraction: %s", exc)


async def _wait_for_document(documents: list, count: int, deadline: float) -> None:
    """Waits until at least `count` main-frame document responses have arrived."""
    while len(documents) < count:
        if _remaining(deadline) <= 0:
            raise asyncio.TimeoutError("no document response before the deadline")
        await asyncio.sleep(POLL_SECONDS)


async def _wait_until_parsed(tab: nodriver.Tab, deadline: float, leaving: str) -> None:
    """
    Waits until the new document has replaced the page at `leaving` and been
    parsed. A document's response arrives before it commits, so readyState read
    too early is the previous page's — which is how a referred fetch once
    returned the blank referrer page instead of the target.
    """
    while _remaining(deadline) > 0:
        try:
            href, state = await tab.evaluate("[location.href, document.readyState]")
            if href != leaving and state in ("interactive", "complete"):
                return
        except Exception:
            pass
        await asyncio.sleep(POLL_SECONDS)
    raise asyncio.TimeoutError("page not parsed before the deadline")


async def _wait_until_settled(tab: nodriver.Tab, documents: list, deadline: float) -> None:
    """
    Waits until the page is parsed and no newer main-frame document has arrived
    meanwhile. Some pages reload themselves right after their first load
    (globalnews.ca does, setting a cookie): read during the reload, the HTML
    stopped inside <head> and the trend list came back empty.
    """
    while _remaining(deadline) > 0:
        seen = len(documents)
        try:
            state = await tab.evaluate("document.readyState")
        except Exception:
            state = None
        if state in ("interactive", "complete") and len(documents) == seen:
            return
        await asyncio.sleep(POLL_SECONDS)
    raise asyncio.TimeoutError("page did not settle before the deadline")


async def _is_challenge(tab: nodriver.Tab, document) -> bool:
    headers = {k.lower(): v for k, v in (document.response.headers or {}).items()}
    if str(headers.get("cf-mitigated", "")).lower() == "challenge":
        return True
    try:
        content = await tab.get_content()
    except Exception:
        return False
    return any(marker in content for marker in CHALLENGE_MARKERS)


async def _await_challenge(tab: nodriver.Tab, url: str, documents: list, deadline: float):
    """
    Waits for a Cloudflare interstitial to clear: the challenge script reloads
    the main frame, which shows up as a newer main-frame document response.
    Returns that document, or the challenge's own if it never clears, so Java
    treats the fetch as blocked and retries it on a fresh exit.
    """
    seen   = len(documents)
    budget = min(CHALLENGE_WAIT_MS / 1000, _remaining(deadline) - 1)
    log.info("Cloudflare interstitial on %s — waiting up to %d ms for it to clear", url, max(budget, 0) * 1000)
    give_up_at = asyncio.get_running_loop().time() + max(budget, 0)
    while asyncio.get_running_loop().time() < give_up_at:
        await asyncio.sleep(0.5)
        newer = documents[seen:]
        if newer and newer[-1].response.status < 400:
            # The reload usually keeps the URL, so wait for the challenge markup to go instead.
            while _remaining(deadline) > 0:
                try:
                    content = await tab.get_content()
                    if not any(marker in content for marker in CHALLENGE_MARKERS):
                        break
                except Exception:
                    pass
                await asyncio.sleep(POLL_SECONDS)
            log.info("Cloudflare interstitial cleared for %s  status=%d", url, newer[-1].response.status)
            return newer[-1]
    log.info("Cloudflare interstitial did not clear for %s", url)
    return documents[-1]


# Not worth the proxy traffic: no anti-bot sensor is delivered as an image, a
# video or a font, and the ad/tracking networks below are not sensors either
# ("analytics" alone is deliberately absent — vendor sensors may carry it).
BLOCKED_RESOURCE_TYPES = ("Image", "Media", "Font")
BLOCKED_URL_KEYWORDS = ("google-analytics", "doubleclick", "scorecardresearch", "taboola",
                        "outbrain", "adnxs", "facebook.net", "adsystem")


async def _intercept(tab: nodriver.Tab, referrer: str) -> None:
    """
    One Fetch-domain handler for the whole fetch: it answers the referrer URL
    with an empty page (see _navigate_from) and fails images, media, fonts and
    ad/tracking requests. The patterns limit what pauses; anything else that
    pauses is continued untouched. The handler stays registered while Fetch is
    enabled — zendriver re-enables, with no URL pattern, any domain that has a
    handler but was not enabled by hand, which would pause every request.
    """
    cdp = nodriver.cdp

    async def _on_paused(event: cdp.fetch.RequestPaused) -> None:
        url = event.request.url
        try:
            if referrer and url == referrer:
                await tab.send(cdp.fetch.fulfill_request(
                    request_id=event.request_id,
                    response_code=200,
                    response_headers=[cdp.fetch.HeaderEntry(name="Content-Type", value="text/html; charset=utf-8")],
                    body=base64.b64encode(b"<!doctype html><title></title>").decode(),
                ))
            elif (event.resource_type.value in BLOCKED_RESOURCE_TYPES
                  or any(keyword in url for keyword in BLOCKED_URL_KEYWORDS)):
                await tab.send(cdp.fetch.fail_request(
                    request_id=event.request_id, error_reason=cdp.network.ErrorReason.BLOCKED_BY_CLIENT))
            else:
                await tab.send(cdp.fetch.continue_request(request_id=event.request_id))
        except Exception as exc:
            log.debug("Fetch interception for %s failed: %s", url, exc)

    patterns = [cdp.fetch.RequestPattern(resource_type=cdp.network.ResourceType(t)) for t in BLOCKED_RESOURCE_TYPES]
    patterns += [cdp.fetch.RequestPattern(url_pattern=f"*{keyword}*") for keyword in BLOCKED_URL_KEYWORDS]
    if referrer:
        patterns.append(cdp.fetch.RequestPattern(url_pattern=referrer))
    tab.add_handler(cdp.fetch.RequestPaused, _on_paused)
    await tab.send(cdp.fetch.enable(patterns=patterns))


async def _navigate_from(tab: nodriver.Tab, referrer: str, url: str, deadline: float) -> None:
    """
    Navigates to `url` the way a click on the referrer's page does.

    Page.navigate is browser-initiated: given a referrer, Chrome sends the
    Referer header but Sec-Fetch-Site: none and no Sec-Fetch-User, a pairing
    no real click produces. So the referrer URL is answered inside the browser
    with an empty page (by _intercept — nothing reaches the network), and the
    target is opened from that page under a user gesture. Chrome then sets
    Referer, Sec-Fetch-Site: cross-site and Sec-Fetch-User: ?1 itself.
    """
    await tab.send(nodriver.cdp.page.navigate(url=referrer))
    while _remaining(deadline) > 0:
        try:
            if await tab.evaluate("location.href") == referrer:
                break
        except Exception:
            pass
        await asyncio.sleep(POLL_SECONDS)
    await tab.send(nodriver.cdp.runtime.evaluate(
        expression=f"location.href = {json.dumps(url)}", user_gesture=True))


async def _execute_fetch(browser, req: NoDriverFetchRequest) -> NoDriverFetchResponse:
    loop     = asyncio.get_running_loop()
    deadline = loop.time() + req.timeout_seconds
    referrer = _REFERRER_URL[_resolve_referrer_hint(req.referrer_hint)]

    tab: nodriver.Tab | None = None
    try:
        # ── 1. Exit timezone ─────────────────────────────────────────────────
        timezone = req.timezone_id
        if req.proxy_url:
            timezone = await asyncio.wait_for(
                asyncio.to_thread(_exit_timezone, req.proxy_url),
                timeout=min(EXIT_GEO_TIMEOUT_SECONDS, max(_remaining(deadline), 1)))

        # ── 2. Isolated context with its own proxy and cookie jar ────────────
        tab = await browser.create_context(proxy_server=req.proxy_url, proxy_bypass_list=PROXY_BYPASS_LIST)

        # ── 3. Main-frame document responses, in arrival order ───────────────
        main_frame = str(tab.target.target_id)  # a top-level target's main frame id is its target id
        documents: list = []

        def _on_response(event: nodriver.cdp.network.ResponseReceived) -> None:
            if (event.type_ == nodriver.cdp.network.ResourceType.DOCUMENT
                    and str(event.frame_id) == main_frame
                    and not (referrer and event.response.url.startswith(referrer))):
                documents.append(event)

        fetch    = asyncio.current_task()
        received = 0

        def _on_data(event: nodriver.cdp.network.DataReceived) -> None:
            nonlocal received
            if any(event.request_id == document.request_id for document in documents):
                before, received = received, received + event.data_length
                if before <= MAX_PAGE_BYTES < received:  # once: the clean-up must not be cancelled too
                    fetch.cancel()

        tab.add_handler(nodriver.cdp.network.ResponseReceived, _on_response)
        tab.add_handler(nodriver.cdp.network.DataReceived, _on_data)
        await tab.send(nodriver.cdp.network.enable())
        await _intercept(tab, referrer)
        await tab.send(nodriver.cdp.emulation.set_timezone_override(timezone_id=timezone))

        # ── 4. Navigate — from the referrer's own page when there is one ─────
        if referrer:
            await _navigate_from(tab, referrer, req.url, deadline)
        else:
            await tab.send(nodriver.cdp.page.navigate(url=req.url))
        await _wait_for_document(documents, 1, deadline)
        await _wait_until_parsed(tab, deadline, leaving=referrer or "about:blank")

        document = documents[-1]
        if document.response.status in CHALLENGE_STATUSES and await _is_challenge(tab, document):
            document = await _await_challenge(tab, req.url, documents, deadline)

        status_code = document.response.status
        final_url   = document.response.url or tab.url
        log.info("navigation complete  status=%d  url=%s", status_code, req.url)

        # ── 5. A non-HTML document is the payload itself ─────────────────────
        mime = (document.response.mime_type or "").lower()
        if mime and "html" not in mime:
            body, is_base64 = await tab.send(
                nodriver.cdp.network.get_response_body(request_id=document.request_id))
            if is_base64:
                body = base64.b64decode(body).decode("utf-8", "replace")
            return NoDriverFetchResponse(html=body, final_url=final_url, status_code=status_code)

        # ── 6. Dwell / selector wait ─────────────────────────────────────────
        if req.wait_for_selector:
            try:
                await asyncio.wait_for(tab.select(req.wait_for_selector),
                                       timeout=min(5.0, max(_remaining(deadline), 1)))
            except Exception:
                log.debug("wait_for_selector '%s' timed out for %s — proceeding",
                          req.wait_for_selector, req.url)
        elif req.default_wait_millis > 0:
            await _dwell(tab, req.default_wait_millis)

        # ── 7. Extract HTML, once the page has stopped changing documents ────
        await _wait_until_settled(tab, documents, deadline)
        if documents[-1] is not document:
            document    = documents[-1]
            status_code = document.response.status
            final_url   = document.response.url or final_url
            log.info("page reloaded itself  status=%d  url=%s", status_code, req.url)
        content: str = await tab.get_content()
        if not content or not content.strip():
            log.error("get_content() returned empty DOM for %s", req.url)
            return NoDriverFetchResponse(html=None, final_url=final_url, status_code=status_code)
        return NoDriverFetchResponse(html=content, final_url=final_url, status_code=status_code)

    finally:
        if tab is not None:
            context_id = tab.target.browser_context_id
            try:
                await tab.close()
            except Exception as exc:
                log.warning("Error closing tab: %s", exc)
            if context_id is not None:
                try:
                    await browser.connection.send(
                        nodriver.cdp.target.dispose_browser_context(browser_context_id=context_id))
                except Exception as exc:
                    log.debug("Context %s already disposed: %s", context_id, exc)


# ── Endpoints ─────────────────────────────────────────────────────────────────

def _first_line(exc: BaseException) -> str:
    """The exception's type and first line, for the Java log; a driver's message goes on with its own call log."""
    return f"{type(exc).__name__}: {(str(exc).splitlines() or [''])[0]}"


@app.post("/api/v1/fetch", response_model=NoDriverFetchResponse)
async def execute_fetch(req: NoDriverFetchRequest) -> NoDriverFetchResponse:
    """
    Fetches a URL in a fresh Chrome context. The semaphore mirrors the Java
    BrowserSidecarFetcher's Semaphore(1). Execution failures return
    status_code=0 and the error in the body, so Java's retry path handles them; a browser
    that cannot be relaunched is a 503, which Java counts against the sidecar.
    """
    async with _fetch_semaphore:
        try:
            browser = await _ensure_browser()
        except Exception as exc:
            log.exception("Could not relaunch the browser: %s", exc)
            raise HTTPException(status_code=503, detail="Browser not available") from exc
        # The deadline inside bounds every wait; this bounds a CDP call that never answers. Java gives up
        # at +5 s.
        limit = req.timeout_seconds + 2
        fetch = asyncio.create_task(_execute_fetch(browser, req))
        done, _ = await asyncio.wait({fetch}, timeout=limit)
        if not done:
            log.error("Not done after %d s, killing the browser: %s", limit, req.url)
            fetch.cancel()
            await _close_browser()
            await asyncio.gather(fetch, return_exceptions=True)
            return NoDriverFetchResponse(status_code=0, error=f"not done after {limit} s")
        if fetch.cancelled():  # by its own size check
            log.warning("Page over %d MB, not read: %s", MAX_PAGE_BYTES >> 20, req.url)
            return NoDriverFetchResponse(status_code=0, error=ERROR_TOO_LARGE)
        try:
            return fetch.result()
        except Exception as exc:
            log.exception("zendriver fetch failed for %s: %s", req.url, exc)
            return NoDriverFetchResponse(status_code=0, error=_first_line(exc))


@app.get("/api/v1/browser-version")
async def get_browser_version() -> dict[str, str]:
    """The running Chrome's version; BrowserSidecarValidator logs it at Java startup."""
    browser = _state.get("browser")
    if not _browser_alive(browser):
        raise HTTPException(status_code=503, detail="Browser not available")
    try:
        version_info = await browser.connection.send(nodriver.cdp.browser.get_version())
        # (protocolVersion, product, revision, userAgent, jsVersion); product is "Chrome/155.0.8059.39"
        product: str = version_info[1] if len(version_info) > 1 else ""
        version: str = product.split("/")[1] if "/" in product else product
        return {"version": version, "major": version.split(".")[0]}
    except Exception as exc:
        log.warning("Could not retrieve browser version: %s", exc)
        raise HTTPException(status_code=503, detail="Browser version unavailable") from exc


@app.get("/health")
async def health() -> dict[str, str]:
    """200 while Chrome runs, 503 while it does not. The next fetch starts it again."""
    if not _browser_alive(_state.get("browser")):
        raise HTTPException(status_code=503, detail="Browser not available")
    return {"status": "ok"}


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    host = os.getenv("NODRIVER_HOST", "127.0.0.1")
    port = int(os.getenv("NODRIVER_PORT", "8084"))
    uvicorn.run(app, host=host, port=port, log_level="info")

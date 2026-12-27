"""Capture real screenshots of the running dashboard with Playwright + Microsoft Edge.

Usage (with the Streamlit server already running)::

    python scripts/capture_screenshots.py --url http://localhost:8502 --out docs/images

Requires ``playwright`` (``pip install playwright``). It drives the system-installed
Microsoft Edge (``channel="msedge"``) or Google Chrome, so no browser download is needed.
Every image is a genuine capture of the live app at 1600x1000; nothing is mocked.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

NAV = [
    "Market Overview",
    "Market Analysis",
    "AI Prediction Center",
    "AI Model Laboratory",
    "Backtesting Laboratory",
    "Data Center",
    "Prediction vs Reality",
]


def _settle(page: Page, extra_ms: int = 2500) -> None:
    """Wait for Streamlit to finish its script run and for Plotly to paint."""
    try:
        page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=90000)
    except Exception:
        pass
    try:
        page.wait_for_selector(".page-title", timeout=60000)
    except Exception:
        pass
    page.wait_for_timeout(extra_ms)


def _goto(page: Page, nav_name: str, base_url: str, first: bool = False) -> None:
    if first:
        page.goto(base_url, wait_until="domcontentloaded", timeout=120000)
        _settle(page, 5000)
        return
    label = page.locator('section[data-testid="stSidebar"] div[role="radiogroup"] label').filter(has_text=nav_name).first
    label.click()
    try:
        page.wait_for_function(
            "(name) => { const el = document.querySelector('.page-title'); return el && el.textContent.trim().startsWith(name); }",
            arg=nav_name,
            timeout=90000,
        )
    except Exception:
        pass
    _settle(page, 3500)


def _scroll_top(page: Page) -> None:
    page.evaluate("() => { window.scrollTo(0, 0); const m = document.querySelector('section.main') || document.querySelector('[data-testid=\"stMain\"]'); if (m) m.scrollTop = 0; }")
    page.wait_for_timeout(600)


def _shot(page: Page, out_dir: Path, name: str, full_page: bool = False) -> None:
    _scroll_top(page)
    path = out_dir / name
    page.screenshot(path=str(path), full_page=full_page, type="png")
    print(f"  saved {path}  ({path.stat().st_size / 1024:.0f} KB)")


def capture(url: str, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = None
        last_err = None
        for channel in ("msedge", "chrome", None):
            try:
                kwargs = {"headless": True, "args": ["--force-device-scale-factor=1", "--hide-scrollbars"]}
                if channel:
                    kwargs["channel"] = channel
                browser = pw.chromium.launch(**kwargs)
                print(f"Launched browser (channel={channel or 'bundled'})")
                break
            except Exception as exc:  # try the next available browser
                last_err = exc
        if browser is None:
            print(f"Could not launch any Chromium-based browser: {last_err}")
            return 1
        try:
            ctx = browser.new_context(viewport={"width": 1600, "height": 1000}, device_scale_factor=1, color_scheme="dark")
            page = ctx.new_page()
            page.set_default_timeout(60000)

            # 1. Market Overview (first load may download market data)
            print("Market Overview ...")
            _goto(page, "Market Overview", url, first=True)
            page.wait_for_timeout(4000)
            _shot(page, out_dir, "dashboard-overview.png")
            # Hero: same page in a taller 1600x1250 viewport so the structure and forecast panels are visible.
            page.set_viewport_size({"width": 1600, "height": 1250})
            page.wait_for_timeout(2500)
            _shot(page, out_dir, "hero.png")
            page.set_viewport_size({"width": 1600, "height": 1000})
            page.wait_for_timeout(1200)

            # 2. Market Analysis
            print("Market Analysis ...")
            _goto(page, "Market Analysis", url)
            _shot(page, out_dir, "market-analysis.png")
            tab = page.get_by_role("tab", name="Technical Dashboard")
            if tab.count():
                tab.first.click()
                _settle(page, 4500)
                _shot(page, out_dir, "technical-indicators.png")

            # 3. AI Prediction Center
            print("AI Prediction Center ...")
            _goto(page, "AI Prediction Center", url)
            page.wait_for_timeout(1500)
            _shot(page, out_dir, "prediction-center.png")

            # 4. AI Model Laboratory
            print("AI Model Laboratory ...")
            _goto(page, "AI Model Laboratory", url)
            page.wait_for_timeout(1500)
            _shot(page, out_dir, "model-comparison.png")

            # 5. Backtesting Laboratory
            print("Backtesting Laboratory ...")
            _goto(page, "Backtesting Laboratory", url)
            page.wait_for_timeout(2000)
            _shot(page, out_dir, "backtesting.png")

            # 6. Data Center
            print("Data Center ...")
            _goto(page, "Data Center", url)
            _shot(page, out_dir, "data-center.png")

            # 7. Prediction vs Reality
            print("Prediction vs Reality ...")
            _goto(page, "Prediction vs Reality", url)
            page.wait_for_timeout(1500)
            _shot(page, out_dir, "prediction-tracker.png")
        finally:
            browser.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Capture dashboard screenshots from a running Streamlit server.")
    parser.add_argument("--url", default="http://localhost:8501")
    parser.add_argument("--out", default="docs/images")
    args = parser.parse_args(argv)
    t0 = time.time()
    rc = capture(args.url, Path(args.out))
    print(f"Done in {time.time() - t0:.1f}s")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

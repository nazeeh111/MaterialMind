"""Keyboard journey over a real local session. Hosted Chrome, no external data."""
import socket
from threading import Thread
from time import monotonic, sleep

from playwright.sync_api import expect, sync_playwright
import uvicorn

from materialmind.server import create_app


def inspect(browser, url, width):
    page = browser.new_page(viewport={"width": width, "height": 850}, reduced_motion="reduce")
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(url)
    reveal = page.locator("#reveal")
    expect(reveal).to_be_enabled(timeout=60000)
    reveal.focus()
    with page.expect_response("**/api/reveal") as response:
        page.keyboard.press("Enter")
    original = response.value.json()["history"][0]
    expect(page.locator("#log-evaluations")).to_have_text("1", timeout=30000)
    summary = page.locator(".history-entry summary")
    expect(summary).to_contain_text(original["id"])
    summary.focus()
    page.keyboard.press("Enter")
    expect(summary).to_be_focused()
    expect(page.locator(".history-entry p")).to_contain_text("90% interval at selection")
    assert summary.evaluate("el => getComputedStyle(el).outlineStyle !== 'none'")
    page.keyboard.press("Space")
    expect(page.locator(".history-entry p")).to_be_hidden()

    page.locator("#batch-open").press("Enter")
    page.locator("#batch-count").select_option("3")
    with page.expect_response("**/api/recommendations?count=3") as response:
        page.locator("#batch-preview").press("Enter")
    projected = response.value.json()["proxy_cost"]["projected"]
    expect(page.locator("#batch-status")).to_contain_text(f"{projected:.3f}")
    expect(page.locator("#log-evaluations")).to_have_text("1")
    page.locator("#batch-reveal").press("Enter")
    expect(page.locator("#log-evaluations")).to_have_text("4", timeout=60000)
    expect(page.locator("#log-cost")).to_have_text(f"{projected:.3f}")
    expect(page.locator("#log-intervals")).to_contain_text("of 4 references")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors
    page.close()
    print(f"Inspected one reference and committed a previewed three-row batch at {width}px")


def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(create_app(), log_level="warning"))
        worker = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        worker.start()
        try:
            deadline = monotonic() + 15
            while not server.started:
                if not worker.is_alive() or monotonic() >= deadline:
                    raise RuntimeError("Laboratory did not start on loopback")
                sleep(.05)
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(channel="chrome")
                try:
                    for width in (390, 1280):
                        inspect(browser, f"http://127.0.0.1:{port}", width)
                finally:
                    browser.close()
        finally:
            server.should_exit = True
            worker.join(timeout=5)


if __name__ == "__main__":
    main()

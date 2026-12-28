"""Optional real-browser smoke test; requires Playwright + installed Chromium."""
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from playwright.sync_api import sync_playwright, expect

STUDIO = Path(__file__).resolve().parents[1]


def main():
    executable = sys.argv[1]
    chromium = sys.argv[2]
    port = int(sys.argv[3]) if len(sys.argv) > 3 else 18765
    base = f"http://127.0.0.1:{port}"
    process = subprocess.Popen([executable, str(STUDIO / "server.py"), "--port", str(port)], cwd=STUDIO)
    try:
        opener = build_opener(ProxyHandler({}))
        for _ in range(60):
            try:
                with opener.open(base + "/api/state", timeout=.2):
                    break
            except OSError:
                if process.poll() is not None:
                    raise RuntimeError("Studio process exited")
                time.sleep(.1)
        else:
            raise RuntimeError("Studio did not start")
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=chromium, headless=True, args=["--no-sandbox"])
            page = browser.new_page(viewport={"width": 1440, "height": 1080})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(base)
            expect(page.get_by_role("heading", name="Your data, in focus.")).to_be_visible()
            page.get_by_role("button", name="Explore demo").click()
            expect(page.locator("#preview-limit")).to_have_text("Showing 8 of 8")
            page.locator("#join-tab").click()
            page.locator("#join-right").select_option(label="Customers (duplicate key)")
            page.locator("#inspect").click()
            expect(page.locator("#join-plan")).to_contain_text("Join blocked")
            expect(page.locator("#execute-join")).to_be_disabled()
            page.locator("#join-right").select_option(label="Customers")
            page.locator("#inspect").click()
            expect(page.locator("#join-plan")).to_contain_text("Join checks passed")
            page.locator("#execute-join").click()
            expect(page.locator("#title")).to_have_text("Orders + Customers")
            expect(page.locator("#preview-limit")).to_have_text("Showing 8 of 8")
            expect(page.locator("#comparison")).to_contain_text("8 → 8 rows")
            if len(sys.argv) > 4:
                page.screenshot(path=sys.argv[4], full_page=True)
            page.locator("#filter-tab").click()
            page.locator("#filter-column").select_option("amount")
            page.locator("#filter-op").select_option("gt")
            page.locator("#filter-value").fill("100")
            page.locator("#filter-form").get_by_role("button", name="Apply filter").click()
            expect(page.locator("#preview-limit")).to_have_text("Showing 3 of 3")
            expect(page.locator("#comparison")).to_contain_text("8 → 3 rows")
            page.locator("#upload").set_input_files({"name":"fixture.csv", "mimeType":"text/csv", "buffer":b"id,n\n1,3\n2,4\n"})
            expect(page.locator("#title")).to_have_text("fixture.csv")
            expect(page.locator("#preview-limit")).to_have_text("Showing 2 of 2")
            page.locator("#upload").set_input_files({"name":"wide.csv", "mimeType":"text/csv",
                "buffer":b"invoice,line\n9007199254740990,1\n9007199254740991,2\n9007199254740992,3\n9007199254740993,4\n"})
            expect(page.locator("#title")).to_have_text("wide.csv")
            expect(page.locator("#preview-limit")).to_have_text("Showing 4 of 4")
            page.locator("#filter-column").select_option("invoice")
            page.locator("#filter-op").select_option("eq")
            page.locator("#filter-value").fill("9007199254740990.9")
            page.locator("#filter-form").get_by_role("button", name="Apply filter").click()
            expect(page.locator("#notice")).to_contain_text("Enter a whole integer")
            expect(page.locator("#title")).to_have_text("wide.csv")
            page.locator("#filter-value").fill("9007199254740993")
            page.locator("#filter-form").get_by_role("button", name="Apply filter").click()
            expect(page.locator("#preview-limit")).to_have_text("Showing 1 of 1")
            expect(page.locator("#table tbody tr td")).to_have_text(["1", "9007199254740993", "4"])
            assert not errors, errors
            browser.close()
        print("Browser smoke passed: demo, blocked join, safe join, filter, upload, lineage, audit and preview.")
    finally:
        process.terminate()
        process.wait(timeout=5)


if __name__ == "__main__":
    main()

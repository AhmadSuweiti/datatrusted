"""Real-browser smoke test using Playwright and installed Chrome or Chromium."""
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
    screenshot = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    width = int(sys.argv[5]) if len(sys.argv) > 5 else 1440
    height = int(sys.argv[6]) if len(sys.argv) > 6 else 1080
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
            browser = p.chromium.launch(channel="chrome", headless=True) if chromium == "chrome" else p.chromium.launch(executable_path=chromium, headless=True)
            print(f"Browser {browser.version}; viewport {width}x{height}", flush=True)
            page = browser.new_page(viewport={"width": width, "height": height})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(base+"/workbench")
            expect(page.get_by_role("heading", name="Your data, in focus.")).to_be_visible()
            if screenshot:
                page.screenshot(path=screenshot.with_name(screenshot.stem + "-empty.png"), full_page=True)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), "Empty workspace overflows viewport"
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
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), "Checked join overflows viewport"
            if screenshot:
                page.screenshot(path=screenshot, full_page=True)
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
            # First-use imports: no automatic separator guessing. The observed
            # one-column import remains valid and its data is unchanged.
            def upload(name, content):
                page.locator("#upload").set_input_files({"name":name, "mimeType":"text/csv", "buffer":content.encode("utf-8")})
                expect(page.locator("#title")).to_have_text(name)
                expect(page.locator("#upload-button")).to_be_enabled()

            expect(page.locator("#csv-delimiter")).to_have_value(",")
            upload("semicolon-as-comma.csv", "رمز;المدينة\r\n001;عمّان\r\n1;إربد")
            expect(page.locator("#notice")).to_contain_text("1 column")
            expect(page.locator("#notice")).to_contain_text("check the CSV separator")
            expect(page.locator("#table tbody tr td")).to_have_text(["1", "001;عمّان", "2", "1;إربد"])
            for separator, label in ((";", "semicolon"), (",", "comma")):
                page.locator("#csv-delimiter").select_option(separator)
                for bom, suffix in (("", "plain"), ("\ufeff", "bom")):
                    contents = bom + separator.join(["رمز","المدينة"]) + "\r\n" + separator.join(["001","عمّان"]) + "\r\n" + separator.join(["1","إربد"])
                    upload(label + "-" + suffix + ".csv", contents)
                    expect(page.locator("#notice")).to_contain_text("using " + label + " (2 columns)")
                    expect(page.locator("#table tbody tr td")).to_have_text(["1", "001", "عمّان", "2", "1", "إربد"])
                    expect(page.locator("#filter-column")).to_have_value("رمز")
                    if separator == ";":
                        expect(page.locator("#lineage")).to_contain_text("CSV import · semicolon")
            upload("notes.csv", 'notes\r\n"عمّان; إربد, NA"\r\n')
            expect(page.locator("#notice")).to_contain_text("A single-column file is valid")
            expect(page.locator("#table tbody tr td")).to_have_text(["1", "عمّان; إربد, NA"])
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), "Localized import overflows viewport"
            assert not errors, errors
            browser.close()
        print("Browser smoke passed: demo, blocked join, safe join, filter, upload, lineage, audit and preview.")
    finally:
        process.terminate()
        process.wait(timeout=5)


if __name__ == "__main__":
    main()

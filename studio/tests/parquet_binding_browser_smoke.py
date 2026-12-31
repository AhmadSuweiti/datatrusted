"""Fresh browser session: portable recipes must not silently bind to default sources."""
import json
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import ProxyHandler, build_opener

import duckdb

STUDIO = Path(__file__).resolve().parents[1]


def make_catalog(root):
    # Same schemas and same join counts, but different business results.
    queries = {
        "fact": ("Orders", "SELECT * FROM (VALUES (1::BIGINT,'All',10::BIGINT),(2,'All',20),(3,'All',30)) t(id,bucket,amount)"),
        "decoy": ("Monthly lookup", "SELECT * FROM (VALUES (1::BIGINT),(3)) t(id)"),
        "intended": ("Monthly lookup", "SELECT * FROM (VALUES (1::BIGINT),(2)) t(id)"),
    }
    sources = []
    with duckdb.connect() as c:
        for ident, (label, sql) in queries.items():
            filename = ident + ".parquet"
            c.execute(f"COPY ({sql}) TO ? (FORMAT PARQUET)", [str(root / filename)])
            sources.append({"id": ident, "name": label, "files": [filename]})
    catalog = root / "catalog.json"
    catalog.write_text(json.dumps({"sources": sources}), encoding="utf-8")
    return catalog


def main():
    from playwright.sync_api import sync_playwright, expect

    python, chromium = sys.argv[1:3]
    port = int(sys.argv[3]) if len(sys.argv) > 3 else 18773
    width = int(sys.argv[4]) if len(sys.argv) > 4 else 1440
    base = f"http://127.0.0.1:{port}"
    with TemporaryDirectory(prefix="dt-binding-test-") as path:
        root = Path(path).resolve()
        catalog = make_catalog(root)
        process = subprocess.Popen([python, str(STUDIO / "server.py"), "--port", str(port),
                                    "--parquet-catalog", str(catalog)], cwd=STUDIO)
        try:
            opener = build_opener(ProxyHandler({}))
            for _ in range(100):
                try:
                    with opener.open(base + "/api/parquet", timeout=.3) as response:
                        assert json.load(response)["enabled"]
                        break
                except OSError:
                    if process.poll() is not None:
                        raise RuntimeError("Studio exited")
                    time.sleep(.1)
            else:
                raise RuntimeError("Studio did not start")

            with sync_playwright() as p:
                browser = p.chromium.launch(channel="chrome", headless=True) if chromium == "chrome" else p.chromium.launch(executable_path=chromium, headless=True)
                context = browser.new_context(viewport={"width": width, "height": 844}, accept_downloads=True)
                page = context.new_page()
                page.goto(base + "/parquet")
                expect(page.locator("#right-source")).to_have_value("decoy")
                expect(page.locator("#right-source")).to_be_enabled()
                page.locator("#right-source").select_option("intended")
                expect(page.locator("#right-source")).to_be_enabled()

                def choose(ident, name):
                    page.locator(f"#{ident}-search").fill(name)
                    page.locator(f"#{ident}-choices button[data-column='{name}']").click()

                for name in ("id", "bucket", "amount"):
                    choose("left-columns", name)
                choose("right-columns", "id")
                choose("keys", "id")
                choose("group-by", "bucket")
                choose("sum-column", "amount")
                page.locator("#how").select_option("inner")
                page.locator("#cardinality").select_option("one_to_one")
                expect(page.locator("#run")).to_be_disabled()
                with page.expect_download() as downloaded:
                    page.locator("#download").click()
                template = root / "saved-template.json"
                downloaded.value.save_as(template)
                saved = json.loads(template.read_text())
                assert "fact" not in json.dumps(saved) and "intended" not in json.dumps(saved)
                # Load the actual downloaded file in a clean browser context.
                context.close()
                context = browser.new_context(viewport={"width": width, "height": 844}, accept_downloads=True)
                page = context.new_page()
                posts = []
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.on("request", lambda r: posts.append(r.post_data_json) if r.method == "POST" and r.url == base + "/api/parquet/runs" else None)
                page.goto(base + "/parquet")
                expect(page.locator("#right-source")).to_have_value("decoy")
                expect(page.locator("#right-source")).to_be_enabled()
                page.locator("#load-file").set_input_files(template)
                expect(page.locator("#notice")).to_contain_text("Recipe loaded")
                expect(page.locator("#source-pair")).to_contain_text("Monthly lookup [decoy]")
                expect(page.locator("#run")).to_be_disabled()
                page.locator("#large-form").evaluate("(f) => f.dispatchEvent(new Event('submit',{bubbles:true,cancelable:true}))")
                assert not posts

                # Even the default pair is allowed if deliberately confirmed;
                # the control must then yield the divergent exact value.
                page.locator("#confirm-sources").click()
                expect(page.locator("#run")).to_be_enabled()
                page.locator("#run").click()
                expect(page.locator("#run-status strong")).to_have_text("Succeeded", timeout=15000)
                expect(page.locator("#run")).to_be_enabled()
                assert page.locator("#aggregate-table tbody td").all_text_contents() == ["All", "2", "40"]
                assert len(posts) == 1 and posts[0]["left"] == "fact" and posts[0]["right"] == "decoy"
                with page.expect_download() as downloaded:
                    page.locator("#displayed-summary").click()
                decoy_summary = json.loads(downloaded.value.path().read_text())

                page.locator("#right-source").select_option("intended")
                expect(page.locator("#right-source")).to_be_enabled()
                expect(page.locator("#source-pair")).to_contain_text("Monthly lookup [intended]")
                expect(page.locator("#run")).to_be_disabled()
                page.locator("#large-form").evaluate("(f) => f.dispatchEvent(new Event('submit',{bubbles:true,cancelable:true}))")
                assert len(posts) == 1
                page.locator("#confirm-sources").click()
                expect(page.locator("#run")).to_be_enabled()
                # Changing either side invalidates, even if the user returns.
                page.locator("#left-source").select_option("decoy")
                expect(page.locator("#left-source")).to_be_enabled()
                page.locator("#left-source").select_option("fact")
                expect(page.locator("#left-source")).to_be_enabled()
                expect(page.locator("#run")).to_be_disabled()
                page.locator("#confirm-sources").click()
                expect(page.locator("#run")).to_be_enabled()
                # Importing again invalidates confirmation, even on same pair.
                page.locator("#load-file").set_input_files(template)
                expect(page.locator("#notice")).to_contain_text("Recipe loaded")
                expect(page.locator("#run")).to_be_disabled()
                assert len(posts) == 1
                page.locator("#confirm-sources").click()
                expect(page.locator("#run")).to_be_enabled()
                # Invalid imports leave the existing form and confirmation intact.
                page.locator("#load-file").set_input_files({"name": "bad.json", "mimeType": "application/json", "buffer": b"{}"})
                expect(page.locator("#notice")).to_contain_text("Unsupported recipe")
                expect(page.locator("#run")).to_be_enabled()
                page.locator("#run").click()
                expect(page.locator("#run-status strong")).to_have_text("Succeeded", timeout=15000)
                expect(page.locator("#run")).to_be_enabled()
                assert len(posts) == 2 and posts[1] == {"left": "fact", "right": "intended", "recipe": saved}
                assert page.locator("#aggregate-table tbody td").all_text_contents() == ["All", "2", "30"]
                expect(page.locator("#run-evidence")).to_contain_text("Unmatched rows: 1 left / 0 right. Duplicate key rows: 0 left / 0 right.")
                expect(page.locator("#result-note")).to_contain_text("Monthly lookup [intended]")
                with page.expect_download() as downloaded:
                    page.locator("#displayed-summary").click()
                summary = json.loads(downloaded.value.path().read_text())
                assert summary["evidence"]["joined_rows"] == 2
                assert summary["evidence"] == decoy_summary["evidence"]
                assert not any(s in json.dumps(summary) for s in ("Monthly lookup", "intended", "decoy", "fact.parquet", "amount"))
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
                assert not errors, errors
                context.close()
                browser.close()
            print(f"Portable binding browser smoke ({width}px): 40 vs 30, deliberate confirmation, no premature POST, redacted summary.", flush=True)
        finally:
            process.terminate()
            process.wait(timeout=5)


if __name__ == "__main__":
    main()

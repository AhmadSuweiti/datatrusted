"""Native Chrome drag-and-drop and real checked pipeline execution."""
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from playwright.sync_api import sync_playwright, expect

STUDIO = Path(__file__).resolve().parents[1]


def main():
    python, chromium = sys.argv[1:3]
    port = int(sys.argv[3]) if len(sys.argv) > 3 else 18786
    image = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    base = f"http://127.0.0.1:{port}"
    server = subprocess.Popen([python, str(STUDIO / "server.py"), "--port", str(port)], cwd=STUDIO)
    try:
        opener = build_opener(ProxyHandler({}))
        for _ in range(100):
            try:
                with opener.open(base + "/api/state", timeout=.3):
                    break
            except OSError:
                if server.poll() is not None:
                    raise RuntimeError("Studio exited")
                time.sleep(.1)
        else:
            raise RuntimeError("Studio did not start")
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True) if chromium == "chrome" else p.chromium.launch(executable_path=chromium, headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 960})
            errors = []
            posts = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("request", lambda r: posts.append(r.url) if r.method == "POST" else None)
            page.goto(base)
            expect(page.get_by_role("heading", name="Build your first flow")).to_be_visible()
            page.locator("#demo").click()
            expect(page.locator("#node-count")).to_have_text("6 nodes")
            expect(page.locator(".wire")).to_have_count(5)
            # An actual pointer drag changes the node and its attached path.
            node = page.locator('[data-node-id="node-1"]')
            box = node.bounding_box()
            path = page.locator(".wire").first.get_attribute("d")
            page.mouse.move(box["x"]+40,box["y"]+20)
            page.mouse.down()
            page.mouse.move(box["x"]+55,box["y"]+38,steps=8)
            page.mouse.up()
            assert node.bounding_box()["x"] > box["x"] + 5
            assert page.locator(".wire").first.get_attribute("d") != path
            page.locator("#run").click()
            expect(page.locator("#flow-status")).to_contain_text("Flow completed",timeout=15000)
            expect(page.locator(".node-status.done")).to_have_count(4)
            expect(page.locator("#details")).to_contain_text("High-value orders")
            expect(page.locator("#details tbody tr")).to_have_count(3)
            assert sorted(page.locator("#details tbody tr td:first-child").all_text_contents()) == ["O-101","O-105","O-108"]
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
            if image:
                page.screenshot(path=image,full_page=True)
            page.locator("#run").click()
            expect(page.locator("#flow-status")).to_contain_text("Flow is current")
            assert sum(x.endswith(("/api/join","/api/filter")) for x in posts) == 2
            # Native drag-and-drop of a palette recipe onto grid.
            page.locator('[data-recipe="join"]').drag_to(page.locator("#viewport"),target_position={"x":290,"y":420})
            expect(page.locator("#node-count")).to_have_text("8 nodes")
            # Actual drag a duplicate-key source onto canvas.
            page.locator(".asset-list .tile").filter(has_text="Customers (duplicate key)").drag_to(page.locator("#viewport"),target_position={"x":30,"y":420})
            expect(page.locator("#node-count")).to_have_text("9 nodes")
            # Configure ordered inputs using clickable output/input ports.
            page.locator('[data-node-id="node-1"] .port.out').click()
            page.locator('[data-node-id="node-7"] .port.in').first.click()
            page.locator('[data-node-id="node-9"] .port.out').click()
            page.locator('[data-node-id="node-7"] .port.in').nth(1).click()
            page.locator("#details").get_by_label("Shared key").select_option("customer_id")
            page.locator("#run").click()
            expect(page.locator("#flow-status")).to_contain_text("Flow blocked")
            expect(page.locator("#details")).to_contain_text("Right join keys violate")
            assert sum(x.endswith(("/api/join","/api/filter")) for x in posts)==2
            assert not errors,errors
            browser.close()
        print("Flow Chrome smoke: real node movement, palette drag, checked join/filter, exact rows, duplicate blocked.",flush=True)
    finally:
        server.terminate()
        server.wait(timeout=5)


if __name__=="__main__":
    main()

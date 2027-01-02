"""Exercise the actual canvas against the local optional DuckDB worker."""
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener
from playwright.sync_api import sync_playwright, expect
STUDIO=Path(__file__).resolve().parents[1]


def main():
    python, chromium=sys.argv[1:3]
    port=int(sys.argv[3]) if len(sys.argv)>3 else 18788
    image=Path(sys.argv[4]) if len(sys.argv)>4 else None
    base=f"http://127.0.0.1:{port}"
    server=subprocess.Popen([python,str(STUDIO/"server.py"),"--port",str(port),"--parquet-demo"],cwd=STUDIO)
    try:
        opener=build_opener(ProxyHandler({}))
        for _ in range(150):
            try:
                with opener.open(base+"/api/parquet",timeout=.4) as r:
                    assert json.load(r)["enabled"]
                break
            except OSError:
                if server.poll() is not None: raise RuntimeError("Studio exited")
                time.sleep(.1)
        else: raise RuntimeError("Studio did not start")
        with sync_playwright() as p:
            browser=p.chromium.launch(channel="chrome",headless=True) if chromium=="chrome" else p.chromium.launch(executable_path=chromium,headless=True)
            page=browser.new_page(viewport={"width":1440,"height":960})
            errors=[];posts=[];runids=[]
            page.on("pageerror",lambda e: errors.append(str(e)))
            page.on("request",lambda r: posts.append(r.url) if r.method=="POST" else None)
            def capture(res):
                if res.url.endswith("/api/parquet/runs") and res.status==202: runids.append(res.json()["id"])
            page.on("response",capture)
            page.goto(base)
            expect(page.locator("#parquet-recipe")).to_be_visible()
            canvas=page.locator("#viewport")
            page.locator('[data-catalog-id="formula_revenue"]').drag_to(canvas,target_position={"x":48,"y":80})
            page.locator('[data-catalog-id="formula_cost"]').drag_to(canvas,target_position={"x":48,"y":230})
            page.locator("#parquet-recipe").drag_to(canvas,target_position={"x":300,"y":150})
            expect(page.locator("#node-count")).to_have_text("4 nodes")
            page.locator('[data-node-id="node-1"] .port.out').click()
            page.locator('[data-node-id="node-3"] .port.in').first.click()
            page.locator('[data-node-id="node-2"] .port.out').click()
            page.locator('[data-node-id="node-3"] .port.in').nth(1).click()
            expect(page.locator('[data-node-id="node-4"] .port.out')).to_have_count(0)
            page.get_by_role("button",name="Inspect selected source schemas").click()
            page.get_by_label("Shared key").select_option("id")
            page.get_by_label("Group by").select_option(json.dumps([1,"cost_cents"],separators=(",",":")))
            page.locator("#run").click()
            expect(page.locator("#flow-status")).to_contain_text("Flow completed",timeout=20000)
            expect(page.locator("#details")).to_contain_text("Exact grouped result")
            expect(page.locator("#details tbody tr")).to_have_count(4)
            assert sorted(":".join(row.locator("td").all_text_contents()) for row in page.locator("#details tbody tr").all())==["0:1","20:2","3:1","NULL:2"]
            assert len(runids)==1
            expect(page.locator("#details")).to_contain_text(runids[0])
            with opener.open(base+"/api/parquet/runs/"+runids[0]+"/summary") as r:
                summary=json.load(r)
            assert summary["evidence"]["joined_rows"]==6 and summary["evidence"]["join_check"]["unmatched_left"]==1
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
            if image: page.screenshot(path=image,full_page=True)
            page.locator("#run").click()
            expect(page.locator("#flow-status")).to_contain_text("Flow is current")
            assert len(runids)==1
            page.locator('[data-recipe="filter"]').click()
            assert not page.locator("#details select").first.locator('option[value="node-4"]').count()
            assert not page.locator("#details select").first.locator('option[value="node-1"]').count()
            # New attempt with duplicate lookup must never relabel the first result.
            page.on("dialog",lambda d:d.accept())
            page.locator("#clear").click()
            page.locator('[data-catalog-id="orders"]').click()
            page.locator('[data-catalog-id="duplicates"]').click()
            page.locator("#parquet-recipe").click()
            page.get_by_label("Left dataset").select_option("node-7")
            page.get_by_label("Right dataset").select_option("node-8")
            page.get_by_role("button",name="Inspect selected source schemas").click()
            page.get_by_label("Shared key").select_option("campaign_id")
            page.locator("#run").click()
            expect(page.locator("#flow-status")).to_contain_text("Flow blocked",timeout=20000)
            assert len(runids)==2 and runids[1]!=runids[0]
            with opener.open(base+"/api/parquet/runs/"+runids[1]) as r: run=json.load(r)
            assert run["status"]=="blocked" and run["result"] is None
            expect(page.locator("#details")).not_to_contain_text(runids[0])
            assert not any(url.endswith(("/api/join","/api/filter")) for url in posts)
            assert not errors,errors
            browser.close()
        print("Parquet Flow Chrome: drag/connect, exact terminal groups, run ID and summary, no mixed chaining, duplicate blocked.",flush=True)
    finally:
        server.terminate();server.wait(timeout=5)


if __name__=="__main__": main()

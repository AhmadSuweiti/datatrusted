"""Actual Chrome: optional local recipe UI over the real engine and HTTP."""
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from playwright.sync_api import sync_playwright, expect

STUDIO=Path(__file__).resolve().parents[1]


def main():
    python,chromium=sys.argv[1:3]
    port=int(sys.argv[3]) if len(sys.argv)>3 else 18771
    screenshot=Path(sys.argv[4]) if len(sys.argv)>4 else None
    width=int(sys.argv[5]) if len(sys.argv)>5 else 1440
    height=int(sys.argv[6]) if len(sys.argv)>6 else 1080
    base=f"http://127.0.0.1:{port}"
    process=subprocess.Popen([python,str(STUDIO/"server.py"),"--port",str(port),"--parquet-demo"],cwd=STUDIO)
    try:
        opener=build_opener(ProxyHandler({}))
        for _ in range(100):
            try:
                with opener.open(base+"/api/parquet",timeout=.3) as response:
                    assert json.load(response)["enabled"];break
            except OSError:
                if process.poll() is not None:raise RuntimeError("Studio exited")
                time.sleep(.1)
        else:raise RuntimeError("Studio did not start")
        with sync_playwright() as p:
            browser=p.chromium.launch(channel="chrome",headless=True) if chromium=="chrome" else p.chromium.launch(executable_path=chromium,headless=True)
            print(f"Browser {browser.version}; viewport {width}x{height}",flush=True)
            page=browser.new_page(viewport={"width":width,"height":height},accept_downloads=True)
            errors=[];page.on("pageerror",lambda e:errors.append(str(e)))
            def confirm_sources():
                expect(page.locator("#run")).to_be_disabled()
                expect(page.locator("#confirm-sources")).to_be_enabled()
                page.locator("#confirm-sources").click()
                expect(page.locator("#run")).to_be_enabled()
            page.goto(base)
            page.get_by_role("link",name="Large-data recipes").click()
            expect(page.get_by_role("heading",name="Run with confidence.")).to_be_visible()
            expect(page.locator("#left-source")).to_have_value("orders")
            expect(page.locator("#right-source")).to_have_value("campaigns")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
            expect(page.locator("#run")).to_be_enabled()
            page.locator("#run").click()
            expect(page.locator("#run-status strong")).to_have_text("Succeeded",timeout=15000)
            expect(page.locator("#result-badge")).to_have_text("Checked · 2 groups")
            rows=page.locator("#aggregate-table tbody tr").all()
            assert {tuple(row.locator("td").all_text_contents()) for row in rows}=={
                ("101","North","2","19500"),("102","South","2","7500")}
            expect(page.locator("#run")).to_be_enabled()
            if screenshot:page.screenshot(path=screenshot,full_page=True)
            with page.expect_download() as download:
                page.locator("#displayed-recipe").click()
            recipe_a=json.loads(download.value.path().read_text())
            with page.expect_download() as download:
                page.locator("#displayed-summary").click()
            summary_a=json.loads(download.value.path().read_text())
            assert summary_a["outcome"]=="succeeded" and summary_a["evidence"]["joined_rows"]==4
            assert summary_a["evidence"]["aggregate"]=={"groups":2,"exact":True,"contributing_rows":None}
            run_a=summary_a["run_id"]
            page.locator("#group-by-selected button").filter(has_text='"campaign_id"').click()
            page.locator("#right-source").select_option("duplicates")
            expect(page.locator("#run")).to_be_enabled()
            page.locator("#run").click()
            expect(page.locator("#run-status strong")).to_have_text("Blocked",timeout=15000)
            expect(page.locator("#run-evidence")).to_contain_text("No result from this attempt")
            assert {tuple(row.locator("td").all_text_contents()) for row in page.locator("#aggregate-table tbody tr").all()}=={
                ("101","North","2","19500"),("102","South","2","7500")}
            expect(page.locator("#run")).to_be_enabled()
            # B is the selected blocked attempt; A is still displayed.
            with page.expect_download() as download:
                page.locator("#selected-summary").click()
            summary_b=json.loads(download.value.path().read_text())
            assert summary_b["outcome"]=="blocked" and summary_b["evidence"] is None and summary_b["result_published"] is False
            run_b=summary_b["run_id"]
            assert run_b!=run_a
            with page.expect_download() as download:
                page.locator("#displayed-summary").click()
            assert json.loads(download.value.path().read_text())==summary_a
            with page.expect_download() as download:
                page.locator("#selected-recipe").click()
            recipe_b=json.loads(download.value.path().read_text())
            assert recipe_b["group_by"]==["region"] and recipe_a["group_by"]==["campaign_id","region"]
            with page.expect_download() as download:
                page.locator("#download").click()
            assert json.loads(download.value.path().read_text())==recipe_b
            with page.expect_download() as download:
                page.locator("#displayed-recipe").click()
            assert json.loads(download.value.path().read_text())==recipe_a
            for summary in (summary_a,summary_b):
                encoded=json.dumps(summary)
                assert all(k not in encoded for k in ("Orders","Campaign mapping","campaign_id","amount_cents","North","South","Join blocked"))
            page.locator(f'#history button[data-run-id="{run_a}"]').click()
            expect(page.locator("#run-status strong")).to_have_text("Succeeded")
            with page.expect_download() as download:
                page.locator("#selected-summary").click()
            assert json.loads(download.value.path().read_text())==summary_a
            page.locator(f'#history button[data-run-id="{run_b}"]').click()
            expect(page.locator("#run-status strong")).to_have_text("Blocked")
            page.locator("#load-file").set_input_files({"name":"a.json","mimeType":"application/json","buffer":json.dumps(recipe_a).encode()})
            expect(page.locator("#group-by-selected")).to_contain_text("campaign_id")
            page.locator("#left-source").select_option("precision_orders")
            expect(page.locator("#right-source")).to_be_enabled()
            page.locator("#right-source").select_option("precision_campaigns")
            confirm_sources()
            page.locator("#run").click()
            expect(page.locator("#run-status strong")).to_have_text("Succeeded",timeout=15000)
            expect(page.locator("#result-note")).to_contain_text("Precision fixture")
            rows=page.locator("#aggregate-table tbody tr").all()
            assert {tuple(row.locator("td").all_text_contents()) for row in rows}=={
                ("9007199254740992","A","2","9223372036854775809"),("9007199254740993","B","2","3")}
            texts=page.locator("#preview-table tbody td").all_text_contents()
            assert {"NaN","Infinity","-Infinity","NULL"}<=set(texts)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
            expect(page.locator("#run")).to_be_enabled()
            with page.expect_download() as download:
                page.locator("#download").click()
            saved=json.loads(download.value.path().read_text())
            assert saved["version"]==1 and saved["kind"]=="join_aggregate" and saved["sum_column"]=="amount_cents"
            page.locator("#sum-column-selected button").click()
            page.locator("#load-file").set_input_files({"name":"saved.json","mimeType":"application/json","buffer":json.dumps(saved).encode()})
            expect(page.locator("#sum-column-selected")).to_contain_text("amount_cents")
            expect(page.locator("#notice")).to_contain_text("Recipe loaded")
            if screenshot:page.screenshot(path=screenshot.with_name(screenshot.stem+"-precision.png"),full_page=True)
            # Exact pre-match predicate is saved as decimal text and survives reload.
            page.locator("#left-filter-column").select_option("campaign_id")
            page.locator("#left-filter-value").fill("9007199254740993")
            confirm_sources()
            with page.expect_download() as download:
                page.locator("#download").click()
            filtered=json.loads(download.value.path().read_text())
            assert filtered=={"version":3,"kind":"filter_inputs_then_join","recipe":saved,
                              "filters":[{"side":"left","column":"campaign_id","dtype":"BIGINT","operator":"eq","value":"9007199254740993"}]}
            page.locator("#left-filter-column").select_option("")
            page.locator("#load-file").set_input_files({"name":"filtered.json","mimeType":"application/json","buffer":json.dumps(filtered).encode()})
            expect(page.locator("#left-filter-value")).to_have_value("9007199254740993")
            confirm_sources()
            page.locator("#run").click()
            expect(page.locator("#run-evidence")).to_contain_text("ELIGIBLE LEFT / RIGHT ROWS",timeout=15000)
            expect(page.locator("#run")).to_be_enabled()
            assert {tuple(row.locator("td").all_text_contents()) for row in page.locator("#aggregate-table tbody tr").all()}=={
                ("9007199254740993","B","2","3")}
            with page.expect_download() as download:
                page.locator("#displayed-summary").click()
            filter_summary=json.loads(download.value.path().read_text())
            assert filter_summary["evidence"]["input_rows"]==[4,2] and filter_summary["evidence"]["eligible_rows"]==[2,2]
            assert "9007199254740993" not in json.dumps(filter_summary)
            page.locator("#left-source").select_option("header_orders")
            expect(page.locator("#left-source")).to_be_enabled()
            expect(page.locator("#schema-status")).to_contain_text("pre-match filter")
            expect(page.locator("#run")).to_be_disabled()
            page.locator("#load-file").set_input_files({"name":"v1.json","mimeType":"application/json","buffer":json.dumps(saved).encode()})
            expect(page.locator("#left-filter-column")).to_have_value("")

            page.locator("#left-source").select_option("header_orders")
            expect(page.locator("#right-source")).to_be_enabled()
            page.locator("#right-source").select_option("header_mapping")
            expect(page.locator("#right-source")).to_be_enabled()
            expect(page.locator("#run")).to_be_disabled()
            for ident in ("left-columns","right-columns","keys","group-by","sum-column"):
                buttons=page.locator(f"#{ident}-selected button")
                while buttons.count():buttons.first.click()
            def choose(ident,name):
                page.locator(f"#{ident}-search").fill(name)
                page.locator(f"#{ident}-choices button").filter(has_text=json.dumps(name,ensure_ascii=False)).click()
            choose("left-columns"," Campaign ID ")
            choose("left-columns","Ad, spend")
            choose("right-columns"," Campaign ID ")
            choose("right-columns","مدينة")
            choose("keys"," Campaign ID ")
            choose("group-by","مدينة")
            choose("sum-column","Ad, spend")
            confirm_sources()
            with page.expect_download() as download:
                page.locator("#download").click()
            exact=json.loads(download.value.path().read_text())
            assert exact["left_columns"]==[" Campaign ID ","Ad, spend"]
            assert exact["right_columns"]==[" Campaign ID ","مدينة"]
            assert exact["keys"]==[" Campaign ID "] and exact["sum_column"]=="Ad, spend"
            page.locator("#sum-column-selected button").click()
            page.locator("#load-file").set_input_files({"name":"exact.json","mimeType":"application/json","buffer":json.dumps(exact).encode()})
            expect(page.locator("#sum-column-selected")).to_contain_text("Ad, spend")
            confirm_sources()
            with page.expect_download() as download:
                page.locator("#download").click()
            assert json.loads(download.value.path().read_text())==exact
            page.locator("#run").click()
            expect(page.locator("#run-status strong")).to_have_text("Succeeded",timeout=15000)
            expect(page.locator("#result-note")).to_contain_text("Exact headers")
            assert {tuple(row.locator("td").all_text_contents()) for row in page.locator("#aggregate-table tbody tr").all()}=={("Amman","1","12"),("Irbid","1","7")}
            expect(page.locator("#right-source")).to_be_enabled()
            page.locator("#right-source").select_option("header_wrong_type")
            expect(page.locator("#right-source")).to_be_enabled()
            expect(page.locator("#run")).to_be_disabled()
            expect(page.locator("#schema-status")).to_contain_text("incompatible")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
            page.locator("#left-source").select_option("wide_schema")
            expect(page.locator("#left-source")).to_be_enabled()
            expect(page.locator("#left-columns-choices")).to_contain_text("of 1,000")
            choose("left-columns","feature_0998")
            expect(page.locator("#left-columns-selected")).to_contain_text("feature_0998")
            expect(page.locator("#run")).to_be_disabled()
            page.locator("#formula-demo").click()
            expect(page.locator("#run")).to_be_enabled()
            expect(page.locator("#calculation")).to_have_value("difference")
            expect(page.locator("#minuend-selected")).to_contain_text("revenue_cents")
            expect(page.locator("#subtrahend-selected")).to_contain_text("cost_cents")
            with page.expect_download() as download:
                page.locator("#download").click()
            formula=json.loads(download.value.path().read_text())
            assert formula["version"]==2 and formula["difference"]=={"left_column":"revenue_cents","right_column":"cost_cents","name":"profit_cents"}
            page.locator("#difference-name").fill("CAMPAIGN")
            expect(page.locator("#run")).to_be_disabled()
            page.locator("#load-file").set_input_files({"name":"formula.json","mimeType":"application/json","buffer":json.dumps(formula).encode()})
            expect(page.locator("#difference-name")).to_have_value("profit_cents")
            confirm_sources()
            with page.expect_download() as download:
                page.locator("#download").click()
            assert json.loads(download.value.path().read_text())==formula
            page.locator("#run").click()
            expect(page.locator("#result-note")).to_contain_text("3 of 6 rows contributed",timeout=15000)
            expect(page.locator("#result-badge")).to_contain_text("partial formula")
            assert {tuple(row.locator("td").all_text_contents()) for row in page.locator("#aggregate-table tbody tr").all()}=={
                ("A","3","2 of 3","18446744073709551610"),("B","1","0 of 1","NULL"),
                ("C","1","1 of 1","0"),("D","1","0 of 1","NULL")}
            expect(page.locator("#run-evidence")).to_contain_text("Unmatched rows: 1 left")
            expect(page.locator("#run")).to_be_enabled()
            if screenshot:page.screenshot(path=screenshot.with_name(screenshot.stem+"-formula.png"),full_page=True)
            # A saved v1 remains loadable after a v2 run.
            page.locator("#load-file").set_input_files({"name":"v1.json","mimeType":"application/json","buffer":json.dumps(saved).encode()})
            expect(page.locator("#calculation")).to_have_value("sum")
            with page.expect_download() as download:
                page.locator("#download").click()
            assert json.loads(download.value.path().read_text())==saved
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
            assert not errors,errors
            browser.close()
        print("Parquet browser smoke passed: actual checked aggregate, blocked rerun preserves result, exact wide IDs/sum, nonfinite/null, save/load recipe.")
    finally:
        process.terminate();process.wait(timeout=5)


if __name__=="__main__":
    main()

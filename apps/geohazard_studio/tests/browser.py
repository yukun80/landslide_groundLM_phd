"""在独立目录启动一次真实浏览器验收。"""

import json
import os
import re
import socket
import subprocess
import time
import urllib.request
import uuid
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

profile = "ui" + uuid.uuid4().hex[:7]
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = str(sock.getsockname()[1])
base = "http://127.0.0.1:" + port
logs = Path("workspace/logs")
print(profile, base, flush=True)


def run():
    for _ in range(80):
        try:
            if urllib.request.urlopen(base + "/api/settings", timeout=1).status == 200:
                break
        except OSError:
            time.sleep(0.4)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(
            viewport={"width": 1440, "height": 960}, accept_downloads=True
        )
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "console",
            lambda m: print("console", m.text[:260]) if m.type == "error" else None,
        )
        page.on("dialog", lambda d: d.accept())
        page.set_default_timeout(22000)

        def shot(name):
            page.wait_for_timeout(350)
            page.screenshot(path=str(logs / (name + ".png")))

        def button(label):
            return page.get_by_role("button", name=label, exact=True).first

        def click(label):
            button(label).click()

        try:
            page.goto(base)
            click("导入数据")
            click("确认导入")
            expect(page.locator(".tile")).to_have_count(12, timeout=90000)
            page.wait_for_load_state("networkidle")
            page.locator(".toast").click()
            shot("library")
            page.locator(".tile").first.click()
            page.wait_for_load_state("networkidle")
            click("研判")
            expect(page.get_by_text("缺少地理坐标，跳过地图分析")).to_be_visible()
            click("生成 T1–T5 草稿")
            expect(page.locator("textarea").nth(3)).to_have_value(
                re.compile(".*缺少 InSAR.*缺少 DEM.*")
            )
            click("样本库")
            page.get_by_placeholder("查找区域或样本编号").fill("LanC")
            expect(page.locator(".tile")).to_have_count(1)
            page.locator(".tile").click()
            page.wait_for_load_state("networkidle")
            click("形变")
            click("卷帘")
            page.get_by_label("卷帘位置").fill("36")
            shot("workspace")
            click("卷帘")
            click("坡度")
            click("光学")
            click("预加载 SAM-2")
            expect(button("SAM-2 已就绪")).to_be_visible(timeout=90000)
            button("框选").click()
            el = page.locator("canvas")
            box = el.bounding_box()

            def at(x, y):
                return (box["x"] + box["width"] * x, box["y"] + box["height"] * y)

            page.mouse.move(*at(0.35, 0.34))
            page.mouse.down()
            page.mouse.move(*at(0.61, 0.68), steps=6)
            page.mouse.up()
            expect(button("保存掩码")).to_be_enabled(timeout=45000)
            page.locator("aside").get_by_role("button", name="撤销").click()
            expect(button("保存掩码")).to_be_disabled()
            page.locator("aside").get_by_text("多边形", exact=True).click()
            page.locator('[title="放大"]').click()
            for x, y in [(0.48, 0.35), (0.57, 0.41), (0.48, 0.49)]:
                page.mouse.click(*at(x, y))
            page.keyboard.press("Enter")
            click("保存掩码")
            expect(page.locator(".foot")).to_contain_text("版本 1")
            click("研判")
            local = {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [[97.80, 30.624], [97.80, 30.635]],
                        },
                        "properties": {"highway": "road"},
                    }
                ],
            }
            page.locator('input[type="file"]').set_input_files(
                {
                    "name": "fixture.geojson",
                    "mimeType": "application/json",
                    "buffer": json.dumps(local).encode(),
                }
            )
            expect(page.locator(".stat").first).to_contain_text("道路")
            shot("vectors")
            click("查看编号提示图")
            page.locator(".som").click()
            click("生成 T1–T5 草稿")
            expect(page.locator("textarea").first).not_to_have_value("")
            page.get_by_label("审核备注").fill("测试保存，未作人工核验")
            click("保存审核")
            expect(page.locator(".toast")).to_have_text("已保存审核记录")
            page.locator(".toast").click()
            shot("review")
            page.reload()
            page.get_by_placeholder("查找区域或样本编号").fill("LanC")
            page.locator(".tile").click()
            expect(page.locator(".foot")).to_contain_text("版本 1")
            expect(page.get_by_label("审核备注")).to_have_value(
                "测试保存，未作人工核验"
            )
            click("知识库与导出")
            expect(page.get_by_text("规则编辑")).to_be_visible()
            shot("knowledge")
            click("新增")
            page.get_by_label("编号", exact=True).fill("R-test")
            page.get_by_label("名称", exact=True).fill("测试规则")
            page.get_by_label("来源 PDF").fill("fixture.pdf")
            page.get_by_label("页码或条款").fill("1")
            page.get_by_label("规则内容").fill("仅用于工作台交互测试")
            click("核对并保存")
            expect(page.locator(".toast")).to_have_text("已保存")
            click("移除")
            expect(page.locator(".toast")).to_have_text("已移除")
            click("生成预览包")
            expect(page.locator(".download")).to_be_visible(timeout=90000)
            with page.expect_download() as d:
                page.locator(".download").click()
            assert d.value.failure() is None
            click("导出已核验样本")
            expect(page.locator(".toast")).to_contain_text("拦截")
            click("样本库")
            page.set_viewport_size({"width": 390, "height": 844})
            page.locator(".toast").click()
            shot("mobile")
            assert page.evaluate("document.body.scrollWidth<=window.innerWidth")
            assert not errors, errors
            print("PASS", profile, flush=True)
        except Exception:
            print("page errors", errors, flush=True)
            shot("browser-error")
            raise
        finally:
            browser.close()


with (logs / "browser-server.log").open("w") as log:
    process = subprocess.Popen(
        ["bash", "scripts/start_studio.sh"],
        env={**os.environ, "STUDIO_TEST_PROFILE": profile, "STUDIO_PORT": port},
        stdout=log,
        stderr=log,
    )
    try:
        run()
    finally:
        process.terminate()
        process.wait(timeout=20)

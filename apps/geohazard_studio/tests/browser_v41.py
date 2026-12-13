"""用合成原图验证登记、预检、试导、全量、复核和移除登记。"""

import json
import os
import socket
import subprocess
import time
import uuid
from pathlib import Path

import httpx
from browser_v4 import make_inputs, snapshot
from playwright.sync_api import expect, sync_playwright


def exercise(root, url):
    with (
        httpx.Client(base_url=url, trust_env=False, timeout=60) as client,
        sync_playwright() as driver,
    ):
        for _ in range(180):
            try:
                cfg = client.get("/api/settings").raise_for_status().json()
                assert cfg["test_profile"] and cfg["offline"]
                break
            except httpx.ConnectError:
                time.sleep(0.4)
        browser = driver.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        errors = []
        page.set_default_timeout(18000)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("response", lambda r: errors.append(r.url) if r.status >= 400 else None)
        page.on("dialog", lambda d: d.accept())

        def click(label):
            page.get_by_role("button", name=label, exact=True).click()

        def shot(name):
            page.wait_for_timeout(250)
            page.screenshot(path=root / "logs" / f"{name}.png")
            assert page.evaluate("document.body.scrollWidth<=window.innerWidth")

        def field(name):
            return page.get_by_label(name, exact=True)

        try:
            page.goto(url)
            click("导入数据")
            expect(field("数据来源")).to_have_value("GDCLD")
            click("登记任意本地目录")
            field("数据源名称").fill("河谷调查")
            field("本地根目录").fill(str(root / "data/0"))
            field("划分方式").select_option("ratio")
            field("划分用途").select_option("fresh")
            warning = page.get_by_text("从头划分可能把旧训练图")
            expect(warning).to_be_visible()
            for name, v in zip(
                ("训练", "验证", "测试"), ("50", "0", "50"), strict=True
            ):
                field(name + "比例（%）").fill(v)
            page.get_by_label("历史待复核清单").fill(str(root / "review_queue.jsonl"))
            click("保存登记")
            expect(page.locator(".sourceItem")).to_have_count(1)
            assert client.get("/api/samples").json()["total"] == 0
            key = client.get("/api/sources").json()[0]["id"]
            click("返回样本库")
            click("打开导入向导")
            selector = field("数据来源")
            expect(selector).to_have_value(key)
            expect(warning).to_be_visible()
            expect(
                selector.locator('optgroup[label="已登记数据源"] option')
            ).to_have_text("河谷调查")
            selector.select_option("COCO")
            expect(page.get_by_label("清单或标注文件")).to_be_visible()
            selector.select_option(key)
            click("编辑登记")
            expect(field("数据源名称")).to_have_value("河谷调查")
            field("数据源名称").fill("河谷新图")
            click("保存登记")
            expect(page.locator(".sourceItem")).to_contain_text("河谷新图")
            click("返回样本库")
            click("导入数据")
            expect(selector).to_have_value(key)
            expect(page.locator(".sourceSummary")).to_contain_text("河谷新图")
            click("预检预览")
            expect(page.locator(".sourcePreview")).to_contain_text("历史待复核 1")
            expect(field("本次张数")).to_have_value("20")
            field("本次张数").fill("1")
            shot("wizard")
            page.set_viewport_size({"width": 390, "height": 844})
            shot("wizard-mobile")
            page.set_viewport_size({"width": 1440, "height": 960})
            click("确认导入")
            expect(page.locator(".receipt")).to_contain_text("新增 1 张")
            click("查看本次样本")
            expect(page.locator(".tile")).to_have_count(1)
            click("清除任务筛选")
            click("导入数据")
            expect(selector).to_have_value(key)
            click("预检预览")
            expect(page.locator(".sourcePreview")).to_contain_text("已固定 2 张")
            field("导入范围").select_option("all")
            click("确认导入")
            expect(page.locator(".drawerBody")).to_contain_text("新增 1 张 · 重复 1 张")
            expect(page.locator(".drawerBody .stages")).to_have_count(0)
            shot("catalog")
            click("查看本次样本")
            expect(page.locator(".tile")).to_have_count(2)
            click("隔离审核区")
            expect(page.locator(".triageGrid section")).to_have_count(1)
            expect(page.locator(".triageGrid")).to_contain_text("历史待复核")
            field("仅历史待复核").check()
            expect(page.locator(".triageGrid section")).to_have_count(1)
            shot("history")
            click("批量任务")
            field("适配器").select_option(key)
            page.get_by_label("只入库质检").check()
            page.get_by_label("全部图像").check()
            click("启动批处理")
            expect(page.locator(".drawerBody")).to_contain_text("新增 0 张 · 重复 2 张")
            click("关闭批量任务")
            click("数据源管理")
            page.locator(".sourceItem").click()
            page.get_by_text("分散补样 · 只选未入库图像").click()
            click("预演补样（20 张）")
            expect(page.get_by_text("预计补入 0 张", exact=False)).to_be_visible()
            expect(page.get_by_role("button", name="按清单补入")).to_have_count(0)
            shot("intake")
            click("移除登记")
            expect(page.locator(".sourceItem")).to_have_count(0)
            click("返回样本库")
            click("导入数据")
            expect(selector).to_have_value("GDCLD")
            assert client.get("/api/samples").json()["total"] == 2
            assert not errors, errors
        except Exception:
            shot("error")
            print(errors, flush=True)
            raise
        finally:
            browser.close()


if __name__ == "__main__":
    profile = "studio41" + uuid.uuid4().hex[:8]
    print("profile", profile, flush=True)
    root = (Path("workspace/checks") / profile).resolve()
    make_inputs(root)
    (root / "review_queue.jsonl").write_text(
        json.dumps(
            {
                "id": "input-0-0",
                "original_split": "test",
                "screening_iou": 0.0,
                "defect_tags": ["zero_iou"],
            }
        )
    )
    before = snapshot(root)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    with (root / "logs/server.log").open("w") as log:
        proc = subprocess.Popen(
            ["bash", "scripts/start_studio.sh"],
            env={
                **os.environ,
                "STUDIO_PORT": port,
                "STUDIO_TEST_PROFILE": profile,
                "REFERENCE_ROOT": str(root),
                "STUDIO_OFFLINE": "1",
                "TRAIN_MANIFEST": "",
                "SUPPLEMENT_MANIFEST": "",
            },
            stdout=log,
            stderr=log,
        )
        try:
            exercise(root, "http://127.0.0.1:" + port)
        finally:
            proc.terminate()
            proc.wait(timeout=30)
            assert snapshot(root) == before
    print("PASS", profile)

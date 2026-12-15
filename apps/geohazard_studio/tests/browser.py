"""只在新测试目录操作，核验身份、模型返回和导出均为软件测试。"""

import hashlib
import json
import os
import re
import socket
import subprocess
import time
import uuid
import zipfile
from pathlib import Path

import httpx
from mask_helpers import confirm_browser
from playwright.sync_api import expect, sync_playwright

profile = "accept" + uuid.uuid4().hex[:8]
base = Path("workspace/checks") / profile
logs = base / "logs"
logs.mkdir(parents=True)
print("profile", profile, flush=True)


def hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sources() -> dict:
    from itertools import islice

    import yaml
    from dotenv import dotenv_values

    env = {**dotenv_values(".env"), **os.environ}
    paths = set()
    for d in yaml.safe_load(Path("recipes/acceptance_offline.yaml").read_text())[
        "datasets"
    ]:
        split = d["split"]
        if d["source"] == "GDCLD":
            root = Path(env["GDCLD_ROOT"])
            with (root / f"jsonl/sample_index_{split}.jsonl").open() as lines:
                for line in islice(lines, d["count"]):
                    row = json.loads(line)
                    paths.update(
                        root / row[k]
                        for k in ("cleaned_image", "cleaned_mask", "cleaned_valid_mask")
                    )
        elif d["source"] == "mm-dataset":
            root = Path(env["MULTI_ROOT"])
            with (root / f"list_06/{split}.txt").open() as lines:
                for line in islice(lines, d["count"]):
                    paths.update(
                        root / folder / (Path(line.strip()).stem + ".tif")
                        for folder in ("rgb", "dem", "insar_vel", "label")
                    )
        else:
            paths.update(
                Path(env["GVLM_ROOT"]) / scene / name
                for scene in d["windows"]
                for name in ("img1_HR.tif", "img2_HR.tif", "label.tif")
            )
    return {str(path): hash_file(path) for path in sorted(paths)}


def run(url: str) -> None:
    with (
        httpx.Client(base_url=url, trust_env=False, timeout=120) as client,
        sync_playwright() as driver,
    ):
        for _ in range(100):
            try:
                config = client.get("/api/settings").json()
                assert config["offline"] and config["test_profile"]
                break
            except httpx.ConnectError:
                time.sleep(0.3)
        browser = driver.chromium.launch(headless=True)
        page = browser.new_page(
            viewport={"width": 1440, "height": 960}, accept_downloads=True
        )
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("dialog", lambda dialog: dialog.accept())
        page.on(
            "response",
            lambda response: (
                print("HTTP", response.status, response.url, flush=True)
                if response.status >= 400
                else None
            ),
        )
        page.set_default_timeout(25000)

        def shot(name):
            page.wait_for_timeout(400)
            page.screenshot(path=logs / (name + ".png"))

        def button(name):
            return page.get_by_role("button", name=name, exact=True).first

        def click(name):
            button(name).click()

        def pack(mode):
            with page.expect_response(
                lambda r: "/api/export?mode=" + mode in r.url, timeout=180000
            ) as pending:
                click("导出 v1 银标池" if mode == "benchmark_v1" else "导出 v2 金标集")
            response = pending.value
            assert response.ok, response.text()
            result = response.json()
            assert result["test_only"] and not result["leaks"] and result["job"] == job
            print(mode, result["id"], result["samples"], result["views"], flush=True)
            with page.expect_download() as download:
                page.locator(".download").click()
            assert not download.value.failure()
            with zipfile.ZipFile(base / "exports" / (result["id"] + ".zip")) as archive:
                assert archive.testzip() is None
                for key, value in result["sha256"].items():
                    assert hashlib.sha256(archive.read(key)).hexdigest() == value
            return result

        def choose_sample(key):
            click("样本库")
            page.get_by_placeholder("查找区域或样本编号").fill(key)
            expect(page.locator(".tile")).to_have_count(1)
            expect(page.locator(".tile strong")).to_have_attribute(
                "title", re.compile(key)
            )
            page.locator(".tile").click()
            expect(page.locator("canvas")).to_be_visible()
            page.wait_for_load_state("networkidle")

        def submit(label, endpoint):
            with page.expect_response(
                lambda r: endpoint in r.url and r.request.method in ("POST", "PUT"),
                timeout=60000,
            ) as pending:
                click(label)
            assert pending.value.ok, pending.value.text()
            expect(page.locator(".loading")).to_have_count(0)

        def refresh_observations_and_draft():
            submit("刷新统计和编号图", "/observations")
            expect(page.locator(".stale")).to_contain_text("文字")
            expect(page.locator(".stale")).not_to_contain_text("统计、编号图")
            click("研判")
            submit("生成 T1–T5 草稿", "/draft")

        def review(abstain=False):
            page.get_by_label("审核选择").select_option(
                "Abstain" if abstain else "Approved"
            )
            if abstain:
                page.get_by_label("拒答原因").select_option("modality_overreach")
            expect(page.get_by_label("审核人", exact=True)).to_have_count(0)
            page.get_by_label("审核备注").fill("模拟核验，不用于科研")
            page.locator("aside textarea").last.fill("自动化验收，无人工签署")
            submit("保存审核", "/review")

        try:
            page.goto(url)
            click("批量任务")
            click("YAML / JSON 配方")
            page.get_by_label("批量配方").fill(
                Path("recipes/acceptance_offline.yaml").read_text()
            )
            start = time.perf_counter()
            with page.expect_response(
                lambda r: r.url.endswith("/jobs") and r.request.method == "POST"
            ) as pending:
                click("启动批处理")
            job = pending.value.json()["id"]
            print("job", job, flush=True)
            click("暂停")
            expect(page.get_by_text("已暂停", exact=True)).to_be_visible()
            shot("batch")
            page.wait_for_timeout(1400)
            click("继续")
            expect(page.get_by_text("掩膜未确认", exact=False)).to_be_visible(
                timeout=300000
            )
            confirm_browser(client)
            click("继续")
            expect(page.get_by_text("已完成", exact=True)).to_be_visible(timeout=300000)
            seconds = time.perf_counter() - start
            state = client.get("/api/jobs/" + job).json()
            assert state["done"] == state["total"] == 24 and state["spent"] == 0
            print("completed", seconds, flush=True)
            page.get_by_title("关闭批量任务").click()
            expect(page.locator(".tile")).to_have_count(24)
            page.wait_for_load_state("networkidle")
            assert client.get("/api/samples").json()["counts"]["pending"] == 24
            shot("library")
            click("知识库与导出")
            click("前往导出与合并")
            page.get_by_label("导出范围").select_option(job)
            v1 = pack("benchmark_v1")
            click("样本库")
            click("开始核验")
            expect(page.locator("canvas")).to_be_visible()
            choose_sample("zhongchuan_1_r00000_c00000")
            click("研判")
            expect(page.get_by_text("缺少地理坐标，跳过地图分析")).to_be_visible()
            page.get_by_text("来源级区域声明", exact=True).click()
            page.get_by_label("编号前缀").fill("gdcld_train_future_gansu_jishishan")
            page.get_by_label("来源区域", exact=True).fill("积石山 · 演示声明")
            page.get_by_label("隔离证明依据").fill("测试数据，模拟来源复核")
            expect(page.get_by_label("确认人", exact=True)).to_have_count(0)
            page.locator(".declaration input[type=checkbox]").check()
            submit("保存区域声明", "/declarations")
            click("精修")
            page.get_by_text("叠加原始掩码", exact=False).click()
            click("选择实例 1")
            shot("instances")
            submit("删除选中", "/instances")
            expect(page.locator(".stale")).to_contain_text("统计、编号图、文字")
            shot("stale")
            submit("撤销", "/instances")
            submit("重做", "/instances")
            refresh_observations_and_draft()
            expect(page.locator(".stale")).to_have_count(0)
            review()
            submit("收录为知识案例", "/knowledge/cases/")
            choose_sample("zhongchuan_1_r00000_c01024")
            expect(button("一键替换原始掩码")).to_be_enabled()
            submit("一键替换原始掩码", "/instances")
            refresh_observations_and_draft()
            review(True)
            choose_sample("LanC_asc_172-1282_patch_18688")
            click("形变")
            click("卷帘")
            page.get_by_label("卷帘位置").fill("36")
            shot("workspace")
            click("卷帘")
            click("光学")
            click("框选")
            bounds = page.locator("canvas").bounding_box()

            def at(x, y):
                return bounds["x"] + bounds["width"] * x, bounds["y"] + bounds[
                    "height"
                ] * y

            page.mouse.move(*at(0.39, 0.41))
            page.mouse.down()
            page.mouse.move(*at(0.61, 0.68), steps=7)
            page.mouse.up()
            expect(button("追加为新实例")).to_be_enabled()
            submit("追加为新实例", "/instances")
            submit("恢复原始导入掩码", "/instances")
            click("多边形")
            for pos in ((0.38, 0.3), (0.46, 0.36), (0.45, 0.48)):
                page.mouse.click(*at(*pos))
            page.keyboard.press("Enter")
            submit("追加为新实例", "/instances")
            refresh_observations_and_draft()
            click("查看编号提示图")
            page.locator(".som").click()
            page.get_by_label("审核选择").select_option("Approved")
            expect(page.get_by_label("审核人", exact=True)).to_have_count(0)
            page.get_by_label("T1 ·").first.fill("测试修订，需人工核对。")
            submit("保存审核", "/review")
            shot("review")
            expect(button("生成 T1–T5 草稿")).to_be_disabled()
            click("精修")
            submit("撤销", "/instances")
            submit("重做", "/instances")
            click("研判")
            submit("生成 T1–T5 草稿", "/draft")
            expect(page.locator(".draftSuggestion")).to_have_count(5)
            shot("recheck")
            submit("已按新标注校对，沿用人工文字", "/recheck")
            expect(page.get_by_label("审核选择")).to_have_value("Edit")
            expect(page.get_by_label("T1 ·").first).to_have_value(
                "测试修订，需人工核对。"
            )
            page.get_by_label("审核选择").select_option("Approved")
            submit("保存审核", "/review")
            click("样本库")
            click("导出与合并")
            page.get_by_label("导出范围").select_option(job)
            expect(page.get_by_label("对应的 v1 快照")).to_have_value(v1["id"])
            v2 = pack("benchmark_v2")
            assert v2["samples"] == v2["views"] == 3 and v2["parent"] == v1["id"]
            shot("knowledge")
            page.reload()
            expect(page.locator(".tile")).to_have_count(24)
            page.set_viewport_size({"width": 390, "height": 844})
            shot("mobile")
            assert page.evaluate("document.body.scrollWidth<=window.innerWidth")
            assert not errors, errors
            (logs / "run.json").write_text(
                json.dumps(
                    {"job": job, "seconds": seconds, "v1": v1["id"], "v2": v2["id"]},
                    indent=2,
                )
            )
        except Exception:
            print(
                "page errors",
                errors,
                page.locator(".toast").all_text_contents(),
                flush=True,
            )
            shot("browser-error")
            raise
        finally:
            browser.close()


if __name__ == "__main__":
    before = sources()
    (logs / "before.json").write_text(json.dumps(before, indent=2))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    with (logs / "server.log").open("w") as server:
        process = subprocess.Popen(
            ["bash", "scripts/start_studio.sh"],
            env={
                **os.environ,
                "STUDIO_PORT": port,
                "STUDIO_TEST_PROFILE": profile,
                "STUDIO_OFFLINE": "1",
            },
            stdout=server,
            stderr=server,
        )
        try:
            run("http://127.0.0.1:" + port)
        finally:
            process.terminate()
            process.wait(timeout=30)
            after = sources()
            (logs / "after.json").write_text(json.dumps(after, indent=2))
            assert before == after
            print("unchanged source files", len(before))
    print("PASS", profile)

"""用本机小图完整操作 V3，不读取或写入正式样本。"""

import hashlib
import json
import os
import socket
import subprocess
import time
import uuid
from pathlib import Path

import httpx
import numpy as np
from mask_helpers import confirm_browser
from PIL import Image
from playwright.sync_api import expect, sync_playwright


def fixtures(root):
    for sub in ("rgb", "mask", "logs"):
        (root / sub).mkdir(parents=True)
    for i, name in enumerate(["multi", "broken", "blur", "empty"]):
        path = root / "rgb" / f"{name}.png"
        raw = np.zeros((128, 128), dtype="uint8")
        if name != "empty":
            raw[12:40, 11:29] = 1
            raw[63:90, 60:87] = 2
        Image.fromarray(raw).save(root / "mask" / path.name)
        if name == "broken":
            path.write_bytes(b"damaged")
        else:
            rng = np.random.default_rng(12 + i)
            texture = Image.fromarray(
                rng.integers(35, 195, (24, 24), dtype=np.uint8)
            ).resize((128, 128), Image.Resampling.BICUBIC)
            shade = np.asarray(texture, dtype=float) + rng.normal(0, 6, (128, 128))
            rgb = np.stack([shade * 0.84, shade, shade * 0.74], axis=-1)
            rgb[raw > 0] = [186, 139, 95]
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
            if name == "blur":
                rgb = np.tile(np.arange(128, dtype="uint8"), (128, 1))
            Image.fromarray(rgb).save(path)
    (root / "legacy.jsonl").write_text(
        json.dumps(
            {
                "id": "old",
                "phash": "a555555555555555",
                "split": "test",
                "annotation_tier": "development",
            }
        )
        + "\n"
    )


def snapshot(root):
    files = [*root.glob("rgb/*.png"), *root.glob("mask/*.png"), root / "legacy.jsonl"]
    return {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
        if p.parent.name != "logs"
    }


def exercise(root, url):
    logs = root / "logs"
    with (
        httpx.Client(base_url=url, trust_env=False, timeout=90) as client,
        sync_playwright() as driver,
    ):
        for _ in range(100):
            try:
                cfg = client.get("/api/settings").json()
                assert cfg["test_profile"] and cfg["offline"]
                break
            except httpx.ConnectError:
                time.sleep(0.3)
        browser = driver.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        page.set_default_timeout(9000)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("dialog", lambda d: d.accept())
        page.on(
            "response",
            lambda r: (
                errors.append(str(r.status) + " " + r.url) if r.status >= 400 else None
            ),
        )

        def click(title):
            page.get_by_role("button", name=title, exact=True).click()

        def shot(title):
            page.wait_for_timeout(250)
            page.screenshot(path=logs / (title + ".png"), full_page=True)
            assert page.evaluate("document.body.scrollWidth<=window.innerWidth")

        try:
            page.goto(url)
            click("灾种与提示词")
            click("新增灾种")
            for key, value in [
                ("唯一编号", "icefall"),
                ("中文名", "冰崩"),
                ("英文名", "Ice fall"),
            ]:
                page.get_by_label(key).fill(value)
            click("保存灾种")
            expect(page.get_by_role("button", name="冰崩", exact=True)).to_be_visible()
            for name in ["岩屑坡", "泥石流"]:
                click(name)
                box = page.get_by_label("业务引导", exact=True)
                expect(box).not_to_have_value("")
                box.fill("现场核查 · " + box.input_value())
                click("保存模板")
                expect(page.get_by_text("第 2 版", exact=False).first).to_be_visible()
            shot("templates")
            click("数据源管理")
            expect(page.get_by_label("确认人")).to_have_count(0)
            page.get_by_label("数据源名称").fill("高山调查")
            page.get_by_label("本地根目录").fill(str(root))
            page.get_by_label("默认灾种").select_option("debris_flow")
            page.get_by_text("多类别与辅助图层").click()
            page.get_by_label("像元映射").fill('{"1":"debris_flow","2":"talus_slope"}')
            page.get_by_text("图像质检阈值与来源区域声明").click()
            page.get_by_label("确认来源区域（可选）").fill("合成区域")
            click("预检预览")
            expect(page.locator(".preview")).to_contain_text("图像 4")
            click("保存登记")
            expect(page.locator(".toast")).to_contain_text("明确确认")
            assert not client.get("/api/sources").json()
            page.get_by_label("确认已核实来源区域").check()
            click("保存登记")
            expect(page.locator(".toast")).to_contain_text("隔离证明依据")
            page.get_by_label("核查依据").fill("仅限离线测试")
            expect(page.get_by_label("确认已核实来源区域")).not_to_be_checked()
            page.get_by_label("确认已核实来源区域").check()
            click("预检预览")
            expect(page.locator(".preview")).to_contain_text("图像 4")
            assert not client.get("/api/sources").json()
            shot("source")
            click("保存并导入")
            expect(page.locator(".toast")).to_contain_text("新增 4")
            assert (
                client.get("/api/sources").json()[0]["declaration"]["reviewer"]
                == "本机用户"
            )
            click("隔离审核区")
            expect(page.locator(".triageGrid section")).to_have_count(3)
            shot("triage")
            expect(page.get_by_placeholder("处理人")).to_have_count(0)
            page.get_by_placeholder("填写或选择原因").fill("不可用")
            for filename in ["broken", "blur"]:
                page.locator(".triageGrid section").filter(
                    has_text=filename
                ).get_by_role("checkbox").check()
            click("批量确认排除")
            expect(page.locator(".triageGrid section")).to_have_count(1)
            page.get_by_placeholder("填写或选择原因").fill("清晰背景")
            click("本页全选")
            click("批量转为有效负样本")
            expect(page.locator(".triageGrid section")).to_have_count(0)
            confirm_browser(client)
            click("批量任务")
            page.get_by_label("适配器").select_option(label="高山调查")
            page.get_by_label("文字生成方式").select_option("qwen")
            click("启动批处理")
            expect(page.get_by_text("已完成", exact=True)).to_be_visible(timeout=60000)
            job = page.get_by_label("任务编号").input_value()
            click("关闭批量任务")
            click("返回样本库")
            expect(page.locator(".tile")).to_have_count(4)
            shot("library")
            page.locator(".tile").filter(has_text="multi.png").click()
            expect(page.get_by_label("当前研判灾种")).to_have_value("debris_flow")
            page.get_by_label("当前研判灾种").select_option("talus_slope")
            expect(page.get_by_text("岩屑坡 · 正常样本", exact=True)).to_be_visible()
            page.get_by_label("选择实例 岩屑坡 1", exact=True).click()
            expect(page.get_by_label("实例类别", exact=True)).to_have_value(
                "talus_slope"
            )
            shot("desk")
            click("空间与研判")
            expect(page.get_by_text("查看观测事实 · 729 像素")).to_be_visible()
            page.get_by_role("navigation").get_by_role("button", name="样本库").click()
            click("导出与合并")
            page.get_by_label("基座目录或文件").fill(str(root / "legacy.jsonl"))
            page.get_by_label("新增来源").select_option(job)
            click("检查冲突")
            expect(page.locator(".preview")).to_contain_text("预检", timeout=60000)
            assert not list((root / "exports").iterdir())
            click("生成新版本")
            expect(page.locator(".preview")).to_contain_text("已生成", timeout=60000)
            shot("merge")
            folder = next((root / "merges").iterdir())
            records = [
                json.loads(line)
                for line in (folder / "studio_subset.jsonl").read_text().splitlines()
            ]
            assert (
                len(records) == 3
                and sum(r["tasks"]["T1"]["negative"] for r in records) == 1
            )
            assert {
                row["prompt_template_version"]
                for row in records
                if row["triage_status"] == "active"
            } == {2}
            assert (
                json.loads((folder / "merge_manifest.json").read_text())["records"] == 4
            )
            click("灾种与提示词")
            click("泥石流")
            click("恢复出厂默认")
            expect(page.get_by_label("业务引导", exact=True)).not_to_contain_text(
                "现场核查"
            )
            expect(
                page.locator(".toolLayout").get_by_text("出厂默认", exact=False).first
            ).to_be_visible()
            click("返回样本库")
            page.get_by_label("旧模板").check()
            expect(page.locator(".tile")).to_have_count(1)
            page.locator(".tile").click()
            page.get_by_text("排除此低质样本").click()
            page.get_by_label("排除原因").select_option(label="无关图像")
            expect(page.get_by_label("处理人", exact=True)).to_have_count(0)
            click("确认排除")
            expect(page.locator(".hazardTools")).to_contain_text("已排除")
            page.get_by_role("navigation").get_by_role("button", name="样本库").click()
            page.set_viewport_size({"width": 390, "height": 850})
            click("灾种与提示词")
            expect(page.get_by_label("业务引导", exact=True)).to_be_visible()
            shot("narrow")
            assert not errors, errors
            print(
                "batch",
                job,
                "merge",
                folder.name,
                "3 Studio views + 1 legacy, 2 excluded, 1 negative",
            )
        except Exception:
            print(
                "errors", errors, page.locator(".toast").all_text_contents(), flush=True
            )
            page.screenshot(path=logs / "error.png", full_page=True)
            raise
        finally:
            browser.close()


if __name__ == "__main__":
    profile = "studio3" + uuid.uuid4().hex[:8]
    print("profile", profile, flush=True)
    root = (Path("workspace/checks") / profile).resolve()
    fixtures(root)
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
                "STUDIO_OFFLINE": "1",
                "STUDIO_TEST_PROFILE": profile,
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
            print("unchanged", len(before))
    print("PASS", profile)

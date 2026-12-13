"""独立浏览器验收，不连接真实地图或模型。"""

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
from PIL import Image, ImageDraw
from playwright.sync_api import expect, sync_playwright


def make_inputs(root):
    (root / "logs").mkdir(parents=True)
    (root / "benchmark.json").write_text(
        json.dumps({"samples": [{"id": "outside", "footprint": [30, 30, 31, 31]}]})
    )
    book = root / "manual/images"
    book.mkdir(parents=True)
    im = Image.new("RGB", (360, 180), "#edf2fa")
    draw = ImageDraw.Draw(im)
    draw.polygon(
        [(0, 10), (40, 20), (110, 130), (350, 150), (360, 180), (0, 180)],
        fill="#475569",
    )
    draw.polygon([(87, 86), (180, 135), (110, 130)], fill="#ff704f")
    im.save(book / "slope.png")
    (root / "manual/demo.md").write_text(
        "# 1.1 坡脚堆积\n观察陡崖下的扇形碎屑与分选特征。\n![坡脚示意](images/slope.png)\n\n| 位置 | 形态 |\n|---|---|\n| 坡脚 | 扇形 |\n\n## 1.2 待复核\n只保留在预览包。"
    )
    for i in range(3):
        folder = root / f"data/{i}"
        (folder / "rgb").mkdir(parents=True)
        (folder / "mask").mkdir()
        for j in range(2):
            rng = np.random.default_rng(17 * i + j)
            x = rng.integers(35, 193, (100, 100, 3), dtype=np.uint8)
            mask = np.zeros((100, 100), dtype=np.uint8)
            mask[12:52, 15:39] = 1
            if i == 1:
                mask[70:85, 72:92] = 2
            Image.fromarray(x).save(folder / f"rgb/input-{i}-{j}.png")
            Image.fromarray(mask).save(folder / f"mask/input-{i}-{j}.png")


def snapshot(root):
    return {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for name in ("data", "manual")
        for p in (root / name).rglob("*")
        if p.is_file()
    }


def exercise(root, url):
    logs = root / "logs"
    with (
        httpx.Client(base_url=url, trust_env=False, timeout=90) as client,
        sync_playwright() as driver,
    ):
        for _ in range(180):
            try:
                config = client.get("/api/settings").raise_for_status().json()
                assert config["offline"] and config["test_profile"]
                break
            except httpx.ConnectError:
                time.sleep(0.4)
        names = ["峡谷", "高原", "丘陵"]
        for i, name in enumerate(names):
            r = (
                client.post(
                    "/api/sources",
                    json={
                        "name": name,
                        "root": str(root / f"data/{i}"),
                        "class_map": {"1": "landslide", "2": "talus_slope"},
                        "mask_pattern": "mask/{stem}.png",
                        "declaration": {
                            "source": name,
                            "split": "train",
                            "region": name,
                            "reviewer": "验收",
                            "confirmed": True,
                            "evidence": "离线合成演示",
                        },
                    },
                )
                .raise_for_status()
                .json()
            )
            assert (
                client.post("/api/sources/" + r["id"] + "/import")
                .raise_for_status()
                .json()["added"]
                == 2
            )
        browser = driver.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 970})
        page.set_default_timeout(17000)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("dialog", lambda dialog: dialog.accept())
        page.on(
            "response",
            lambda r: (
                errors.append(str(r.status) + " " + r.url) if r.status >= 400 else None
            ),
        )

        def click(title):
            page.get_by_role("button", name=title, exact=True).click()

        def shot(name):
            page.wait_for_timeout(400)
            page.screenshot(path=logs / (name + ".png"), full_page=True)
            assert page.evaluate("document.body.scrollWidth<=window.innerWidth"), name

        def request(button, path):
            with page.expect_response(
                lambda r: path in r.url and r.request.method in ("POST", "PUT")
            ) as res:
                click(button)
            assert res.value.ok, res.value.text()
            return res.value.json()

        def label(title):
            return page.get_by_label(title)

        def launch(scope, cid=""):
            click("批量任务")
            label("批处理范围").select_option(scope)
            if cid:
                label("批处理工作集").select_option(cid)
            job = request("启动批处理", "/api/jobs")["id"]
            for _ in range(200):
                result = client.get("/api/jobs/" + job).raise_for_status().json()
                if result["state"] not in ("running", "queued"):
                    break
                time.sleep(0.25)
            assert result["state"] == "completed", result
            expect(
                page.locator(".drawerBody").get_by_text("已完成", exact=True)
            ).to_be_visible(timeout=10000)
            shot(scope)
            print("job", scope, job, result["outcomes"], flush=True)
            click("关闭批量任务")
            return result

        def approve():
            for row in client.get("/api/samples").json()["items"]:
                s = client.get("/api/samples/" + row["id"]).json()
                for code in s["hazard_types"]:
                    if code != s["hazard_type"]:
                        s = (
                            client.put(
                                f"/api/samples/{s['id']}/hazard?version={s['version']}&code={code}"
                            )
                            .raise_for_status()
                            .json()
                        )
                    if (
                        not s["review"]["answers"]
                        or s["review"]["status"] == "Approved"
                    ):
                        continue
                    review = {
                        **s["review"],
                        "status": "Approved",
                        "reviewer": "浏览器模拟验收",
                    }
                    review["answers"]["T5"] = "已对照该图的编号和原标注。"
                    s = (
                        client.put(
                            f"/api/samples/{s['id']}/review",
                            json={
                                "review": review,
                                "version": s["version"],
                                "revision": s["revision"],
                            },
                        )
                        .raise_for_status()
                        .json()
                    )

        try:
            page.goto(url)
            click("知识库与导出")
            click("导入 MinerU Markdown 目录")
            label("本地 Markdown 目录").fill(str(root / "manual"))
            click("扫描章节与图表")
            page.get_by_role("dialog").get_by_role("checkbox").first.check()
            page.get_by_role("dialog").get_by_role("checkbox").last.check()
            shot("chapters")
            click("收录勾选章节为待审规则")
            label("判读要点").fill("坡脚可见扇形碎屑堆积，注意与滑坡鉴别。")
            label("图谱模态").select_option("schematic")
            label("已对照原文核验此附件").first.check()
            label("Markdown 或 CSV").fill("位置,形态\n坡脚,扇状碎屑")
            page.locator(".dropArea input").last.set_input_files(
                str(root / "manual/images/slope.png")
            )
            expect(page.get_by_alt_text("表格截图")).to_be_visible()
            label("已对照原文核验此附件").last.check()
            page.locator(".dropArea").first.evaluate("""async el=>{
              const data=await (await fetch(document.querySelector('.mediaCard img').src)).blob()
              const clip=new DataTransfer();clip.items.add(new File([data],"copy.png",{type:"image/png"}))
              el.dispatchEvent(new ClipboardEvent("paste",{clipboardData:clip,bubbles:true,cancelable:true}))
            }""")
            expect(page.get_by_text("图谱示例 · 2")).to_be_visible()
            request("核对并保存", "/api/knowledge/rules/")
            official = request("导出正式知识包", "/api/knowledge/packs")
            draft = request("导出预览知识包", "/api/knowledge/packs")
            assert (
                official["rules"] == 1
                and official["chunks"] == 3
                and draft["chunks"] == 5
            )
            print("packs", official["id"], draft["id"], flush=True)
            shot("knowledge")
            page.set_viewport_size({"width": 390, "height": 850})
            shot("knowledge-mobile")
            page.set_viewport_size({"width": 1440, "height": 970})
            click("工作集管理")
            label("工作集名称").fill("dev_3")
            label("目标原图数").fill("3")
            label("配额单位").select_option("count")
            for name in names:
                label(name + " 配额").fill("1")
            request("预演抽样", "/api/cohorts/preview")
            shot("quota")
            cid = request("锁定工作集", "/api/cohorts?")["cohort_id"]
            click("查看成员")
            expect(label("筛选工作集")).to_have_value(cid)
            expect(page.locator(".tile")).to_have_count(3)
            first = launch("cohort", cid)
            assert first["processed"] == 3
            click("导出与合并")
            label("发布范围").select_option("cohort")
            label("导出工作集").select_option(cid)
            request("预演导出", "/api/exports")
            small = request("确认导出", "/api/exports")
            assert small["images"] == 3 and small["samples"] == 4
            approve()
            second = launch("all_active")
            assert second["processed"] == 3 and second["skipped_already_completed"] == 3
            label("发布范围").select_option("all_active")
            request("预演导出", "/api/exports")
            full = request("确认导出", "/api/exports")
            assert full["images"] == 6 and full["samples"] == 8
            approve()
            (root / "exports" / small["id"]).rename(root / ("archived-" + small["id"]))
            label("发布版本").select_option("benchmark_v2")
            request("预演导出", "/api/exports")
            gold = request("确认导出", "/api/exports")
            assert gold["silver_parents"] == {small["id"]: 4, full["id"]: 4}
            print("benchmarks", small["id"], full["id"], gold["id"], flush=True)
            shot("export")
            page.set_viewport_size({"width": 390, "height": 850})
            shot("export-mobile")
            click("工作集管理")
            shot("quota-mobile")
            assert not errors, errors
        except Exception:
            print(errors, flush=True)
            page.screenshot(path=logs / "error.png", full_page=True)
            raise
        finally:
            browser.close()


if __name__ == "__main__":
    profile = "studio4" + uuid.uuid4().hex[:8]
    print("profile", profile, flush=True)
    root = (Path("workspace/checks") / profile).resolve()
    make_inputs(root)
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
                "REFERENCE_ROOT": str(root),
                "TRAIN_MANIFEST": "",
                "SUPPLEMENT_MANIFEST": "",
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

import hashlib
import json
import os
import re
import shutil
import socket
import sqlite3
import sys
import threading
import time
import uuid
from pathlib import Path

import uvicorn
from playwright.sync_api import expect, sync_playwright

assert os.getenv("STUDIO_OFFLINE") == "1" and os.getenv("STUDIO_TEST_PROFILE")
os.environ["STUDIO_TEST_PROFILE"] = "soloAfter" + uuid.uuid4().hex[:6]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_studio_v4 import sample_pool

from backend import db
from backend.core import annotations as ann
from backend.core import cohort_planner as cp
from backend.core import mask_refinement as mr
from backend.core import refinement_review as rr
from backend.core.raster_engine import instance_pixels
from backend.main import app
from backend.settings import WORK, file_hash, profile

assert (
    profile.startswith("solo")
    and WORK.parent.name == "checks"
    and os.getenv("STUDIO_OFFLINE") == "1"
)
print(WORK)


def snapshot():
    return {
        s.id: {
            "revision": s.revision,
            "hash": s.mask_revision_hash,
            "review": s.review.status,
            "confirmed": s.mask_confirmation.get("revision"),
            "targets": s.mask_confirmation.get("instances"),
            "stale": {k: d.stale for k, d in s.derived.items()},
            "instances": [
                (
                    o.instance_id,
                    o.label,
                    hashlib.sha256(instance_pixels(s, [o]).tobytes()).hexdigest(),
                )
                for o in s.working_instances
            ],
            "eligible": db.is_complete(s, s.hazard_type, True),
        }
        for s in db.records()
    }


def run(test):
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{so.getsockname()[1]}"
        srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        th = threading.Thread(target=srv.run, kwargs={"sockets": [so]}, daemon=True)
        th.start()
        try:
            with sync_playwright() as pw:
                b = pw.chromium.launch(headless=True)
                page = b.new_page(viewport={"width": 1440, "height": 960})
                page.set_default_timeout(12000)
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.on(
                    "response",
                    lambda r: print(r.status, r.url) if r.status >= 400 else None,
                )
                page.goto(url)
                try:
                    test(page)
                    assert not errors, errors
                except:
                    print(page.locator("body").inner_text()[-1000:], errors)
                    page.screenshot(path=WORK / "logs/error.png")
                    raise
                finally:
                    b.close()
        finally:
            srv.should_exit = True
            th.join(5)


def seed():
    prior = WORK.parent / "soloBaseline"
    if (prior / "original.sqlite").is_file():
        db.DB.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(prior / "original.sqlite", db.DB)
        shutil.copytree(prior / "cache", WORK / "cache", dirs_exist_ok=True)
        db.init()
        return json.loads((prior / "logs/baseline.json").read_text())[
            "results"
        ], json.loads((prior / "inputs.json").read_text())
    db.init()
    pool = sample_pool(WORK, 6)
    for s in pool:
        ann.refresh(s)
        mr.generate(
            s, mr.Request(version=s.version, revision=s.revision, simulate=True)
        )
    plan = cp.Plan(mode="full_active", name="同源六图")
    cp.create(plan, cp.select(plan)[0]["fingerprint"])
    old = db.DB
    db.DB = old.with_name("control.sqlite")
    with sqlite3.connect(old) as c, sqlite3.connect(db.DB) as dest:
        c.backup(dest)
    try:
        for s in db.records():
            mr.confirm(
                s,
                mr.Decision(
                    version=s.version,
                    revision=s.revision,
                    key=s.refinement["key"],
                    accept=[
                        r["instance_id"]
                        for r in mr.cached(s)["items"]
                        if r.get("proposal")
                    ],
                ),
            )
        return json.loads(json.dumps(snapshot())), {
            path: file_hash(Path(path)) for s in pool for path in s.paths.values()
        }
    finally:
        db.DB = old


def after(p):
    button = lambda key: p.get_by_role("button", name=key, exact=True)

    def start():
        p.get_by_label("筛选工作集").select_option(index=1)
        p.locator(".maskProgress").wait_for()
        p.locator(".tabs button").nth(1).click()
        p.locator(".tile").first.wait_for()
        p.evaluate("""() => {
          window.steps = [];
          document.addEventListener('click', e => {
              const button = e.target.closest('button');
              if (button) window.steps.push(button.innerText.trim())
          },true)
        }""")
        button("按来源精修").click()
        expect(p.locator(".diffCard")).to_have_count(6, timeout=15000)

    start()
    assert p.locator(".diffCard input:checked").count() == 0
    p.locator(".diffPair").first.click()
    expect(p.locator(".diffZoom img")).to_be_visible()
    p.locator(".diffZoom").get_by_text("查看整图").click()
    button("关闭放大").click()
    button("单图细修").first.click()
    expect(p.get_by_label("掩膜核对人")).to_have_count(0)
    button("返回来源精修").click()
    expect(p.locator(".diffCard")).to_have_count(6)
    button("本页采用可用建议").click()
    button("核对并提交 6 张").click()
    button("取消，返回查看明细").click()
    assert all(s.revision == 0 and not s.mask_confirmation for s in db.records())
    p.reload()
    start()
    button("本页采用可用建议").click()
    p.wait_for_timeout(450)
    p.screenshot(path=WORK / "logs/diff.png")
    button("核对并提交 6 张").click()
    p.screenshot(path=WORK / "logs/confirm.png")
    with p.expect_response(lambda r: "/refinements/confirm" in r.url) as response:
        button("确认提交 6 张").click()
    assert response.value.ok, response.value.text()
    expect(p.get_by_text("成功 6", exact=False)).to_be_visible(timeout=20000)
    steps = p.evaluate("window.steps")
    assert len(steps) == 4, steps
    states = json.loads(json.dumps(snapshot()))
    (WORK / "logs/after.json").write_text(
        json.dumps(
            {
                "input": 0,
                "clicks": len(steps),
                "steps": steps,
                "submit": 1,
                "opened": 0,
                "page": 0,
                "failed": 0,
                "results": states,
            },
            indent=2,
        )
    )
    assert states == expected, [
        (k, states[k], expected[k]) for k in expected if expected[k] != states[k]
    ][:1]
    assert all(file_hash(Path(k)) == val for k, val in files.items())
    print("six identical")
    button("进度与明细 · 撤销").click()
    button("查看单图与撤销").first.click()
    p.once("dialog", lambda dialog: dialog.accept())
    with p.expect_response(lambda r: r.url.endswith("/undo")) as result:
        button("撤销本批精修").click()
    assert result.value.ok
    sid = result.value.json()["id"]
    assert not db.get(sid).mask_confirmation
    observe = button("刷新统计和编号图")
    expect(observe).to_be_enabled()
    p.route(
        "**/observations",
        lambda route: route.fulfill(status=409, json={"detail": "模拟记录冲突"}),
        times=1,
    )
    observe.click()
    expect(p.locator(".toast")).to_contain_text("模拟记录冲突")
    expect(p.locator(".stale")).to_contain_text("统计")
    with p.expect_response(lambda r: r.url.endswith("/observations")) as refresh:
        observe.click()
    assert refresh.value.ok
    expect(p.locator(".observations")).to_contain_text("编号图 · 最新")
    expect(p.locator(".stale")).to_contain_text("文字")
    expect(p.locator(".stale")).not_to_contain_text("统计")
    observe.scroll_into_view_if_needed()
    p.screenshot(path=WORK / "logs/observations.png")
    button("研判").click()
    p.get_by_label("T1 ·").first.fill("合成测试 · 需复核")
    button("精修").click()
    expect(observe).to_be_disabled()
    expect(p.locator(".observations")).to_contain_text("请先保存")
    button("研判").click()
    with p.expect_response(lambda r: r.url.endswith("/review")) as result:
        p.keyboard.press("Control+s")
    assert result.value.ok, result.value.text()
    assert db.get(sid).review.reviewer == "本机用户"
    assert db.get(sid).review.answers["T1"] == "合成测试 · 需复核"
    assert db.get(sid).derived["annotations"].stale
    expect(p.locator(".toast")).to_contain_text("已保存审核")
    p.reload()
    p.get_by_placeholder("查找区域或样本编号").fill(db.get(sid).key)
    expect(p.locator(".tile")).to_have_count(1)
    p.locator(".tile").click()
    expect(p.locator(".observations")).to_contain_text("编号图 · 最新")
    expect(p.locator(".stale")).to_contain_text("文字")
    button("研判").click()
    expect(p.get_by_label("T1 ·").first).to_have_value("合成测试 · 需复核")
    print("undo, conflict, local refresh, shortcut and reopening ok")


def generate(p):
    button = lambda key: p.get_by_role("button", name=key, exact=True)
    p.get_by_label("筛选工作集").select_option(index=1)
    p.locator(".maskProgress").wait_for()
    expect(p.locator(".pickTile input")).to_have_count(4)
    for i in (0, 1):
        p.get_by_label(f"勾选 rgb/{i}.png").check()
    button("按来源精修 · 已选 2 张").click()
    expect(p.locator(".diffCard")).to_have_count(2)
    assert all(not s.refinement for s in db.records())
    # 预检后清掉后台临时记录，一次点击仍只能生成原先选中的两张。
    p.wait_for_function(
        "() => [...document.querySelectorAll('.diffPair img')].every(el => el.naturalWidth)"
    )
    rr._previews.clear()
    with (
        p.expect_response(lambda r: r.url.endswith("/resume")) as resumed,
        p.expect_response(
            lambda r: r.url.endswith("/jobs")
            and r.request.method == "POST"
            and r.status != 410
        ) as start,
    ):
        button("生成或补齐建议 · 2 张").click()
    assert resumed.value.ok, resumed.value.text()
    assert start.value.ok, start.value.text()
    expect(p.locator(".queueTabs")).to_contain_text("可采用建议 2", timeout=20000)
    expect(p.locator(".diffCard input:checked")).to_have_count(0)
    assert {s.key for s in db.records() if s.refinement} == {"rgb/0.png", "rgb/1.png"}
    with db.connect() as con:
        assert con.execute("select count(*) from batch_jobs").fetchone()[0] == 1
    assert all(
        s.revision == 0 and not s.mask_confirmation and not s.review.answers
        for s in db.records()
    )
    button("进度与明细").click()
    button("按本任务来源继续核对").click()
    expect(p.locator(".diffCard")).to_have_count(2)
    expect(button("生成或补齐建议 · 0 张")).to_be_disabled()
    button("本页采用可用建议").click()
    expect(p.locator(".diffCard input:checked")).to_have_count(2)
    p.get_by_label("每页显示").select_option("25")
    expect(p.locator(".diffCard")).to_have_count(2)
    expect(p.locator(".diffCard input:checked")).to_have_count(0)
    button("本页采用可用建议").click()
    p.get_by_label("精修来源").select_option("")
    expect(p.locator(".diffCard")).to_have_count(0)
    p.get_by_label("精修来源").select_option(index=1)
    expect(p.locator(".diffCard")).to_have_count(2)
    expect(p.locator(".diffCard input:checked")).to_have_count(0)
    p.locator(".diffCard").filter(has_text="0.png").get_by_text("单图细修").click()
    observe = button("刷新统计和编号图")
    expect(p.locator(".observations")).to_contain_text("尚未生成")
    observe.click()
    expect(p.locator(".observations")).to_contain_text("编号图 · 最新")
    p.get_by_label("当前研判灾种").select_option(index=1)
    expect(p.locator(".observations")).to_contain_text("尚未生成")
    p.get_by_label("当前研判灾种").select_option(index=0)
    expect(p.locator(".observations")).to_contain_text("统计 · 最新")
    assert all(not s.review.answers and not s.mask_confirmation for s in db.records())
    print(
        "two of four generated; reused, switched filters and hazards; no auto confirm"
    )


def boundary(p):
    p.get_by_label("每页显示").select_option("25")
    p.get_by_label("掩膜进度").select_option("pending")
    last = db.page(2, 25, mask_filter="pending", sort="mask")["items"][0]
    expect(p.locator(".tile")).to_have_count(25)
    p.locator(".tile").last.click()
    expect(p.locator(".crumb")).to_contain_text("25 / 26")
    p.get_by_text("仅确认").click()
    expect(p.locator(".maskPanel")).to_contain_text("掩膜已确认")
    p.get_by_title("下一例").click()
    expect(p.locator(".crumb")).to_contain_text("26 / 26")
    expect(p.locator(".crumb")).to_contain_text(last["key"])
    p.get_by_text("确认并下一张").click()
    expect(p.locator(".crumb")).to_contain_text("1 / 26")
    assert db.get(last["id"]).mask_confirmation["decision"] == "keep"
    p.locator(".crumb").get_by_text("样本库").click()
    expect(p.locator(".tile")).to_have_count(24)
    print("26→25→24 pending, previous page filled, next mask and return ok")


def large(p):
    from solo_pool import failed_job

    from backend.core import quality_triage as qc

    button = lambda text: p.get_by_role("button", name=text, exact=True)
    resize = p.get_by_label("每页显示")
    next_page = button("下一页").first
    p.set_default_timeout(25000)
    items = p.locator(".tile")
    expect(items).to_have_count(100, timeout=25000)
    expect(resize).to_have_value("100")
    print("大页开始")
    p.locator(".tabs button").nth(1).click()
    expect(items).to_have_count(100)
    button("本页全选").click()
    expect(p.locator(".pickTile input:checked")).to_have_count(100)
    for n in (25, 50, 100, 200, 500):
        started = time.perf_counter()
        resize.select_option(str(n))
        expect(items).to_have_count(n, timeout=25000)
        expect(p.locator(".pickTile input:checked")).to_have_count(0)
        print("每页", n, "等待到卡片出现", round(time.perf_counter() - started, 3))
    p.wait_for_timeout(400)
    first = p.locator(".tile img[src]").count()
    assert 0 < first < 80, first
    items.last.scroll_into_view_if_needed()
    expect(items.last.locator("img")).to_have_attribute("src", re.compile("thumbnail"))
    print("样本库首屏", first, "滚至页底", p.locator(".tile img[src]").count())
    items.last.click()
    expect(p.locator(".crumb")).to_contain_text("500 / 1201")
    p.get_by_title("下一例").click()
    expect(p.locator(".crumb")).to_contain_text("501 / 1201")
    p.get_by_title("上一例").click()
    expect(p.locator(".crumb")).to_contain_text("500 / 1201")
    p.locator(".crumb").get_by_text("样本库").click()
    expect(items).to_have_count(500)
    assert "第 1–500 张" in p.locator(".reviewBar").inner_text()
    next_page.click()
    expect(p.locator(".reviewBar")).to_contain_text("第 501–1000 张")
    next_page.click()
    expect(items).to_have_count(201)
    button("本页全选").click()
    p.reload()
    expect(resize).to_have_value("500")
    expect(p.locator(".pickTile input:checked")).to_have_count(0)
    expect(items).to_have_count(500)
    p.locator(".pickTile input").first.check()
    button("按来源精修 · 已选 1 张").click()
    expect(p.get_by_label("处理范围", exact=True)).to_have_value("")
    p.get_by_label("处理范围", exact=True).select_option("*")
    expect(p.locator(".diffCard")).to_have_count(1, timeout=25000)
    button("返回样本库").click()
    expect(items).to_have_count(500)
    button("按来源精修").click()
    p.get_by_label("处理范围", exact=True).select_option("*")
    p.get_by_label("精修来源").select_option(index=1)
    cards = p.locator(".diffCard")
    expect(cards).to_have_count(100, timeout=45000)
    button("本页采用可用建议").click()
    expect(p.locator(".diffCard.picked")).to_have_count(100)
    next_page.click()
    expect(cards).to_have_count(100)
    expect(p.locator(".diffCard.picked")).to_have_count(0)
    resize.select_option("500")
    expect(cards).to_have_count(500, timeout=25000)
    p.wait_for_timeout(400)
    first = p.locator(".diffPair img[src]").count()
    assert 0 < first < 100, first
    button("跨页采用筛选内全部建议 1201 张").click()
    expect(p.locator(".diffCard.picked")).to_have_count(500)
    cards.last.scroll_into_view_if_needed()
    p.wait_for_function(
        """() => document.querySelector('.diffGrid .diffCard:last-child img[alt=精修差异]')?.naturalWidth > 0"""
    )
    print("差异页首屏", first, "滚至页底", p.locator(".diffPair img[src]").count())
    cards.last.get_by_role("checkbox").uncheck()
    next_page.click()
    expect(p.locator(".selectionBar")).to_contain_text("跨页已选 1200 张")
    expect(p.locator(".diffCard.picked")).to_have_count(500)
    next_page.click()
    expect(cards).to_have_count(201)
    button("核对并提交 1200 张").click()
    expect(p.get_by_role("dialog")).to_contain_text("未显示过差异")
    print(p.get_by_role("dialog").inner_text())
    p.screenshot(path=WORK / "logs/all.png")
    button("取消，返回查看明细").click()
    p.set_viewport_size({"width": 390, "height": 844})
    p.evaluate("window.scrollTo(0,0)")
    p.wait_for_timeout(300)
    p.screenshot(path=WORK / "logs/narrow.png")
    assert p.evaluate("document.body.scrollWidth<=window.innerWidth")
    p.set_viewport_size({"width": 1440, "height": 960})
    p.once("dialog", lambda d: d.accept())
    button("单图细修").first.click()
    button("返回来源精修").click()
    expect(cards).to_have_count(201, timeout=45000)
    expect(p.locator(".diffCard.picked")).to_have_count(0)
    p.reload()
    expect(items).to_have_count(500)
    job = failed_job(ids)
    button("批量任务").click()
    p.get_by_label("任务编号").select_option(job)
    detail = p.locator(".receiptRows")
    later = detail.get_by_text("下一页").first
    later.click()
    later.click()
    expect(detail).to_contain_text("离线测试失败 205")
    expect(button("重试全部 205 条失败项")).to_be_visible()
    detail.get_by_text("仅重试此项").last.click()
    expect(button("重试全部 204 条失败项")).to_be_enabled(timeout=30000)
    button("重试全部 204 条失败项").click()
    expect(p.locator(".drawerBody").get_by_text("已完成", exact=True)).to_be_visible(
        timeout=50000
    )
    button("关闭批量任务").click()
    for chunk in (ids[:500], ids[500:501]):
        db.decide_many(qc.Decision(ids=chunk, reason="离线测试", status="quarantined"))
    button("隔离审核区").click()
    resize.select_option("500")
    expect(p.locator(".triageGrid section")).to_have_count(500, timeout=25000)
    button("本页全选").click()
    expect(p.locator(".triageGrid input:checked")).to_have_count(500)
    expect(button("批量确认排除")).to_be_disabled()
    p.get_by_placeholder("填写或选择原因").fill("合成图检查")
    button("批量确认排除").click()
    expect(p.locator(".triageGrid section")).to_have_count(1, timeout=25000)
    assert db.page(1, 1, triage="excluded_invalid")["total"] == 500
    print("失败 205 单项及全部重试，隔离 500 保留 1，通过")


if __name__ == "__main__":
    if "--generate" in sys.argv:
        db.init()
        sample_pool(WORK, 4)
        plan = cp.Plan(mode="full_active", name="仅处理勾选两图")
        cp.create(plan, cp.select(plan)[0]["fingerprint"])
        run(generate)
    elif "--boundary" in sys.argv:
        from solo_pool import pool

        db.init()
        pool(WORK, 26)
        run(boundary)
    elif "--large" in sys.argv:
        from solo_pool import pool

        db.init()
        ids = pool(WORK)
        run(large)
    else:
        expected, files = seed()
        run(after)

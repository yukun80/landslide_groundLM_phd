"""同一浏览器保留页面，重启离线工作台并故意丢弃提交响应。"""

import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from http.client import HTTPConnection

from browser_solo import WORK, cp, db, expect, profile, sync_playwright
from solo_pool import pool

from backend.schemas import Edit


@contextmanager
def workbench():
    assert profile.startswith("soloAfter") and WORK.parent.name == "checks"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    process = None

    def stop():
        if process and process.poll() is None:
            process.terminate()
            process.wait(timeout=12)

    def restart():
        nonlocal process
        stop()
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--log-level",
                "error",
            ]
        )
        for _ in range(300):
            assert process.poll() is None
            conn = HTTPConnection("127.0.0.1", port, timeout=2)
            try:
                conn.request("GET", "/api/settings")
                response = conn.getresponse()
                assert response.status == 200 and profile.encode() in response.read()
                return
            except ConnectionRefusedError:
                time.sleep(0.1)
            finally:
                conn.close()
        raise TimeoutError("离线工作台未就绪")

    try:
        restart()
        yield f"http://127.0.0.1:{port}", restart
    finally:
        stop()


def lose_response(route):
    response = route.fetch()
    assert response.ok, response.text()
    print("已写入，模拟响应丢失", route.request.url)
    route.abort()


def exercise(p, restart, long_run):
    def click(name):
        p.get_by_role("button", name=name, exact=True).first.click()

    def snap(name):
        p.screenshot(path=WORK / "logs" / f"{name}.png")

    cards = p.locator(".diffCard")
    crumb = p.locator(".crumb")
    p.get_by_label("筛选工作集").select_option(index=1)
    p.locator(".maskProgress").wait_for()
    p.locator(".tabs button").nth(1).click()
    p.locator(".tile").first.wait_for()
    click("按来源精修")
    expect(cards).to_have_count(100 if long_run else 28, timeout=30000)
    if long_run:
        click("单图细修")
        for number in range(1, 270):
            expect(crumb).to_contain_text(f"{number} / 269")
            if number == 34:
                restart()
                snap("34")
            click("确认并下一张")
        expect(p.get_by_role("button", name="已确认 269")).to_be_visible(timeout=30000)
        assert sum(bool(s.mask_confirmation) for s in db.records()) == 269
        snap("269")
        print("269 张连续点击完成，中途重启后无需返回列表")
        return
    p.get_by_label("每页显示").select_option("25")
    expect(cards).to_have_count(25)
    ids = cards.locator("strong[title]").evaluate_all("els=>els.map(e=>e.title)")
    click("跨页采用筛选内全部建议 28 张")
    cards.first.get_by_role("checkbox").uncheck()
    restart()
    click("下一页")
    expect(cards).to_have_count(3)
    expect(p.locator(".selectionBar")).to_contain_text("跨页已选 27 张")
    restart()
    cards.first.locator(".diffPair").click()
    p.wait_for_function(
        "() => document.querySelector('.diffZoom img')?.naturalWidth > 0"
    )
    click("关闭放大")
    click("核对并提交 27 张")
    expect(p.get_by_role("dialog")).to_contain_text("采用 27 张")
    click("取消，返回查看明细")
    p.reload()
    p.get_by_text("继续上次核对 ·", exact=False).click()
    expect(cards).to_have_count(25)
    expect(p.locator(".diffCard.picked")).to_have_count(0)
    assert not any(s.mask_confirmation for s in db.records())
    click("单图细修")
    click("选择整图建议")
    restart()
    p.route("**/confirm-mask*", lose_response, times=1)
    click("采用所选并下一张")
    expect(crumb).to_contain_text("2 / 28")
    assert db.get(ids[0]).mask_confirmation["decision"] == "refine"
    assert len([r for r in db.audit(ids[0]) if r["action"] == "mask"]) == 1
    snap("recovered")
    click("暂时跳过")
    expect(crumb).to_contain_text("3 / 28")
    p.reload()
    p.get_by_text("继续上次核对 ·", exact=False).click()
    expect(cards).to_have_count(25)
    click("继续上次核对")
    expect(crumb).to_contain_text(db.get(ids[2]).key)
    click("返回来源精修")
    expect(cards).to_have_count(25)
    expect(p.get_by_role("button", name="暂时跳过 1")).to_be_visible()
    click("本页保留当前掩膜")
    cards.first.get_by_role("checkbox").check()
    restart()
    click("核对并提交 25 张")
    expect(p.get_by_role("dialog")).to_contain_text("采用 1 张，保留当前 24 张")
    snap("summary")
    restart()
    db.edit(db.get(ids[2]), Edit(action="clear", revision=0))
    # 后台已收到提交，但浏览器等不到第一个响应。重发必须沿用原批次。
    p.evaluate(
        """() => {
            const send = window.fetch;
            window.attempts = [];
            window.fetch = async (url, options) => {
                if (url !== "/api/refinements/confirm") return send(url, options);
                window.attempts.push(JSON.parse(options.body).ticket);
                const response = await send(url, options);
                if (!response.ok || window.attempts.length > 1) return response;
                await response.text();
                return new Promise((_, reject) => {
                    options.signal.addEventListener('abort', () => reject(options.signal.reason));
                });
            };
        }"""
    )
    click("确认提交 25 张")
    expect(p.get_by_text("成功 24 · 跳过 1", exact=False)).to_be_visible(timeout=45000)
    attempts = p.evaluate("window.attempts")
    assert len(attempts) == 2 and len(set(attempts)) == 1
    expect(cards).to_have_count(3)
    assert not db.get(ids[2]).mask_confirmation
    assert sum(bool(s.mask_confirmation) for s in db.records()) == 25
    with db.connect() as con:
        assert con.execute("select count(*) from batch_jobs").fetchone()[0] == 1
    snap("finished")
    print(
        "重启后的翻页、放大、单图、汇总、提交及丢失响应重试通过。只建一批，跳过变动图。"
    )


if __name__ == "__main__":
    long_run = "--long" in sys.argv
    db.init()
    pool(WORK, 269 if long_run else 28)
    plan = cp.Plan(mode="full_active", name="跨天核对")
    cp.create(plan, cp.select(plan)[0]["fingerprint"])
    with workbench() as (url, restart), sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        page.set_default_timeout(15000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url)
        try:
            exercise(page, restart, long_run)
            assert not errors, errors
        except Exception:
            print(page.locator("body").inner_text()[:550], errors)
            page.screenshot(path=WORK / "logs/error.png")
            raise
        finally:
            browser.close()

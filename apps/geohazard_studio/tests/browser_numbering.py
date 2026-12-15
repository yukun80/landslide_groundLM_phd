"""在独立测试区查看断号样例，所有坐标和影像均为合成。"""

import json
from pathlib import Path

import numpy as np
from browser_solo import WORK, ann, db, run
from PIL import Image, ImageDraw
from playwright.sync_api import expect

from backend.core.adapters import generic
from backend.schemas import Review
from backend.settings import file_hash


def seed():
    db.init()
    for sub in ("rgb", "mask"):
        (WORK / sub).mkdir(exist_ok=True)
    y, x = np.indices((480, 600))
    noise = np.random.default_rng(713).normal(0, 12, x.shape)
    rgb = np.stack(
        [
            80 + np.sin(x / 50) * 19 + noise,
            92 + np.cos(y / 65) * 19 + noise,
            113 + noise,
        ],
        axis=2,
    ).clip(0, 255)
    m = Image.new("L", (600, 480))
    pen = ImageDraw.Draw(m)
    for i in range(76):
        left = 60 * (i % 10) + 6
        top = 60 * (i // 10) + 6
        if i + 1 in {6, 10, 20, 21, 28, 29, 35, 61, 73, 76}:
            pen.polygon(
                [
                    (left, top),
                    (left + 44, top + 9),
                    (left + 34, top + 40),
                    (left + 2, top + 26),
                ],
                fill=255,
            )
        else:
            pen.point((left, top), fill=255)
    rgb[np.array(m) > 0] = [174, 142, 132]
    Image.fromarray(rgb.astype(np.uint8)).save(WORK / "rgb/numbers.png")
    m.save(WORK / "mask/numbers.png")
    spec = generic.Source(
        name="编号检查", root=str(WORK), mask_pattern="mask/{stem}.png"
    )
    s = generic.sample(spec, next(iter(generic.scan(spec)))["paths"])
    s.minimum_area_px = 8
    db.save(s, "import", {})
    assert len(s.working_instances) == 10
    print(s.triage_status, s.image_flags)
    return s


def demo(p):
    s = db.records()[0]
    inputs = {k: file_hash(Path(v)) for k, v in s.paths.items()}
    p.locator(".tile").first.click()
    b = p.get_by_role("button", name="刷新统计和编号图")
    expect(b).to_be_enabled()
    with p.expect_response(lambda r: r.url.endswith("/observations")) as resp:
        b.click()
    assert resp.value.ok
    expect(p.locator(".observations")).to_contain_text("编号图 · 最新")
    ids = [a["id"] for a in resp.value.json()["facts"]["instances"]]
    labels = p.locator(".instance button b").all_text_contents()
    print("列表", labels, "统计", ids)
    p.wait_for_timeout(450)
    p.screenshot(path=WORK / "logs/numbers.png")
    (WORK / "logs/numbers.json").write_text(
        json.dumps({"inputs": inputs, "labels": labels, "ids": ids})
    )
    (WORK / "logs/som.png").write_bytes(
        p.request.get(p.url.rstrip("/") + f"/api/samples/{s.id}/som").body()
    )

    assert ids == list(range(1, 11)) and labels == [f"#{i}" for i in ids]
    assert [o.instance_id for o in s.working_instances] == [
        6,
        10,
        20,
        21,
        28,
        29,
        35,
        61,
        73,
        76,
    ]

    def click(title):
        p.get_by_role("button", name=title, exact=True).click()

    def edit_instance(action, count):
        with p.expect_response(lambda r: r.url.endswith("/instances")) as result:
            click(action)
        assert result.value.ok
        expect(p.locator(".instance button b")).to_have_text(
            [f"#{i}" for i in range(1, count + 1)]
        )
        return db.get(s.id)

    # 只隐藏不会改变序号，编辑时显示 #2，实际操作的应为原实例 10。
    p.get_by_title("单实例显隐").first.click()
    expect(p.locator(".instance button b")).to_have_text(labels)
    p.get_by_title("单实例显隐").first.click()
    second = p.context.browser.new_page(viewport=p.viewport_size)
    second.set_default_timeout(15000)
    second.goto(p.url)
    second.locator(".tile").first.click()
    other = second.get_by_role("button", name="刷新统计和编号图")
    expect(other).to_be_enabled()
    v = db.get(s.id).version
    click("选择实例 2")
    remaining = s.working_instances[:1] + s.working_instances[2:]
    assert edit_instance("删除选中", 9).working_instances == remaining
    expect(p.locator(".observations")).to_contain_text("编号图 · 待更新")
    with second.expect_response(lambda r: r.url.endswith("/observations")) as rejected:
        other.click()
    assert rejected.value.status == 422 and "重新加载" in rejected.value.text()
    second.close()
    for kind in ("gis", "som"):
        url = p.url.rstrip("/") + f"/api/samples/{s.id}/{kind}"
        assert p.request.get(url + f"?v={v}").status == 422
        assert p.request.get(url + "?hazard=rockfall").status == 422
    assert db.get(s.id).version == v + 1
    print("另一页旧版本刷新、查看旧统计或错灾种均已拦截")
    assert edit_instance("撤销", 10).working_instances == s.working_instances
    assert edit_instance("重做", 9).working_instances == remaining
    with p.expect_response(lambda r: r.url.endswith("/observations")) as resp:
        b.click()
    result = resp.value.json()
    assert [i["id"] for i in result["facts"]["instances"]] == list(range(1, 10))
    assert result["sample"]["instance_labels"]["20"] == "#2"
    p.reload()
    p.locator(".tile").first.click()
    expect(p.locator(".observations")).to_contain_text("编号图 · 最新")
    expect(p.locator(".instance button b")).to_have_text(labels[:-1])
    p.wait_for_timeout(350)
    p.screenshot(path=WORK / "logs/delete.png")
    click("研判")
    with p.expect_response(lambda r: "/som?" in r.url) as resp:
        click("查看编号提示图")
    assert resp.value.body() == ann.panel(db.get(s.id))
    print("隐藏、删除原实例 10、撤销、重做、刷新、重开与提示图一致")
    # 构造升级前已经有有效文字的旧记录，测试取消及明确切换。
    old = db.get(s.id)
    old.numbering_mode = "legacy"
    ann.refresh(old)
    ann.review(
        old,
        Review(
            status="Edit",
            answers={**old.review.answers, "T2": "原文中的 #76 需要保留。"},
        ),
    )
    with db.connect() as con:
        con.execute(
            "UPDATE samples SET record=json_remove(record,'$.numbering_mode','$.answer_numbers') WHERE id=?",
            (s.id,),
        )
    p.reload()
    p.locator(".tile").first.click()
    expect(p.locator(".instance button b").first).to_have_text("#6")
    switch = "切换为连续编号"
    expect(p.get_by_role("button", name=switch)).to_be_enabled()
    p.wait_for_timeout(250)
    p.screenshot(path=WORK / "logs/old.png")
    p.once("dialog", lambda d: d.dismiss())
    click(switch)
    assert db.get(s.id).version == old.version
    p.once("dialog", lambda d: d.accept())
    with p.expect_response(lambda r: r.url.endswith("/observations")) as resp:
        click(switch)
    assert resp.value.ok
    expect(p.locator(".instance button b")).to_have_text(labels[:-1])
    now = db.get(s.id)
    assert (
        now.revision == old.revision
        and now.review.answers == old.review.answers
        and now.derived["annotations"].stale
    )
    click("研判")
    p.get_by_text("旧文字编号对照", exact=False).click()
    expect(p.locator(".numberCheck")).to_contain_text("旧 #76 → #9")
    p.locator(".numberCheck span").last.scroll_into_view_if_needed()
    p.screenshot(path=WORK / "logs/crosswalk.png")
    expect(p.get_by_text("模拟服务", exact=False).first).to_be_visible()
    p.get_by_label("草稿来源").select_option("qwen")
    with p.expect_response(lambda r: "/draft?" in r.url) as draft:
        click("生成 T1–T5 草稿")
    assert draft.value.ok and draft.value.json()["outcome"] == "suggested"
    assert str(list(range(1, 10))) in draft.value.json()["answers"]["T2"]
    expect(p.get_by_text("对照建议 · 已保留人工文字")).to_be_visible()
    assert db.get(s.id).review.answers == old.review.answers
    again = "已按新标注校对，沿用人工文字"
    p.once("dialog", lambda d: d.accept())
    with p.expect_response(lambda r: "/recheck?" in r.url) as invalid:
        click(again)
    assert invalid.value.status == 422 and "不存在" in invalid.value.text()
    assert db.get(s.id).derived["annotations"].stale
    p.get_by_label("T2 · 实例形态", exact=False).fill("对照原轮廓，现为 #9。")
    with p.expect_response(lambda r: r.url.endswith("/review")) as revised:
        click("保存审核")
    assert revised.value.ok
    p.once("dialog", lambda d: d.accept())
    with p.expect_response(lambda r: "/recheck?" in r.url) as checked:
        click(again)
    assert checked.value.ok
    saved = db.get(s.id)
    assert saved.review.status == "Edit" and ann.current(saved, "annotations")
    assert saved.answer_numbers[9] == 76 and saved.review.answers["T2"].endswith("#9。")
    print("离线建议采用 1–9 号，原文未覆盖，#76 已拦截，保存并复核 #9 后仍需人工审核")
    assert inputs == {k: file_hash(Path(v)) for k, v in s.paths.items()}
    print("保留旧图文、取消、明确切换、核对 #76 → #9，原文件未变")


if __name__ == "__main__":
    seed()
    run(demo)

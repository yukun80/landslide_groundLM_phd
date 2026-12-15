"""离线检查候选过滤和整批删除。所有光学图及模型输出均为合成。"""

import base64
import sys
from pathlib import Path

import numpy as np
from browser_solo import WORK, db, run
from PIL import Image, ImageDraw
from playwright.sync_api import expect

from backend.api import routes
from backend.core.adapters import generic
from backend.core.raster_engine import mask, png
from backend.settings import file_hash


def seed():
    db.init()
    for folder in ("rgb", "mask"):
        (WORK / folder).mkdir(exist_ok=True)
    yy, xx = np.indices((1024, 1024))
    shade = (
        92
        + np.sin((xx + yy) / 43) * 17
        + np.cos(yy / 24) * 18
        + np.random.default_rng(317).normal(0, 9, xx.shape)
    )
    rgb = np.stack([shade, shade + 17, shade + 7], axis=2).clip(0, 255).astype("uint8")
    m = Image.new("L", xx.shape)
    draw = ImageDraw.Draw(m)
    draw.polygon(
        [
            (57, 394),
            (271, 327),
            (586, 407),
            (646, 517),
            (511, 709),
            (309, 640),
            (168, 481),
        ],
        fill=255,
    )
    draw.polygon([(705, 314), (888, 344), (930, 505), (809, 567), (710, 503)], fill=255)
    for j, side in enumerate([10, 12, 16, 23, 27, 71]):
        x = 70 + j * 168
        draw.rectangle((x, 750, x + side - 1, 749 + side), fill=255)
    rgb[np.array(m) > 0] = [193, 140, 114]
    Image.fromarray(rgb).save(WORK / "rgb/tiles.png")
    m.save(WORK / "mask/tiles.png")
    for j in range(140):
        x, y = 40 + (j % 20) * 49, 42 + (j // 20) * 49
        if y > 265:
            y += 555
        draw.rectangle((x, y, x + 3, y + 2), fill=255)
        if j:
            draw.point((x + 1, y + 3), fill=255)
    spec = generic.Source(
        name="离线精修", root=str(WORK), mask_pattern="mask/{stem}.png"
    )
    s = generic.sample(spec, next(iter(generic.scan(spec)))["paths"])
    db.save(s, "import", {})
    assert s.triage_status == "active" and len(s.working_instances) == 8
    return s, base64.b64encode(png(np.asarray(m))).decode()


def demo(p):
    s = db.records()[0]
    inputs = {k: file_hash(Path(v)) for k, v in s.paths.items()}
    p.locator(".tile").first.click()
    p.get_by_title("前景点", exact=True).click()
    with p.expect_response(lambda r: "/sam2/predict" in r.url) as response:
        p.locator("canvas").first.click()
    assert response.value.ok
    print("inputs", inputs)

    def button(label):
        return p.get_by_role("button", name=label, exact=True)

    def commit(label, count):
        with p.expect_response(lambda r: r.url.endswith("/instances")) as edit:
            button(label).click()
        assert edit.value.ok, edit.value.text()[:200]
        expect(p.locator(".instance")).to_have_count(count)
        return db.get(s.id)

    if "--baseline" in sys.argv:
        saved = commit("一键替换原始掩码", 148)
        print(
            "baseline",
            len(saved.working_instances),
            sum(o.area_px < 100 for o in saved.working_instances),
        )
        p.wait_for_timeout(350)
        p.screenshot(path=WORK / "logs/baseline.png")
        return
    area = p.get_by_label("最小保留面积")
    enabled = p.get_by_label("自动过滤", exact=True)
    stats = p.locator(".fragmentStats")
    replace = "一键替换原始掩码"
    expect(area).to_have_value("100")
    expect(enabled).to_be_checked()
    expect(stats).to_contain_text("148 → 8")
    expect(stats).to_contain_text("1,819")
    button("滤去区域").click()
    expect(button(replace)).to_be_disabled()
    p.wait_for_timeout(250)
    p.screenshot(path=WORK / "logs/removed.png")
    button("完整候选").click()
    expect(button("追加为新实例")).to_be_disabled()
    button("将采用").click()
    area.fill("12")
    expect(stats).to_contain_text("148 → 148")
    area.fill("13")
    expect(stats).to_contain_text("148 → 147")
    p.route("**/candidate/preview", lambda route: route.abort(), times=1)
    area.fill("16")
    expect(button("重试预览")).to_be_visible()
    expect(button(replace)).to_be_disabled()
    button("重试预览").click()
    expect(stats).to_contain_text("148 → 8")
    button("恢复默认").click()
    expect(stats).to_contain_text("148 → 8")
    assert len(calls) == 1 and db.get(s.id) == s
    p.wait_for_timeout(250)
    p.screenshot(path=WORK / "logs/preview.png")
    filtered = commit(replace, 8)
    expect(stats).to_have_count(0)
    assert np.array_equal(mask(filtered), mask(s))
    assert min(o.area_px for o in filtered.working_instances) == 100
    assert db.audit(s.id)[-1]["detail"]["candidate_filter"]["removed_pixels"] == 1819
    print("preview 148 -> 8, 1819 px removed, 100 px kept, predictions", len(calls))
    assert commit("撤销", 8).working_instances == s.working_instances
    p.get_by_title("前景点", exact=True).click()
    p.locator("canvas").first.click()
    expect(stats).to_contain_text("148 → 8")
    enabled.uncheck()
    expect(stats).to_contain_text("148 → 148")
    area.fill("25")
    expect(stats).to_contain_text("148 → 148")
    full = commit(replace, 148)
    expect(stats).to_have_count(0)
    assert sum(o.area_px < 100 for o in full.working_instances) == 140
    p.reload()
    p.locator(".tile").first.click()
    expect(enabled).not_to_be_checked()
    expect(area).to_have_value("25")
    button("恢复默认").click()
    quick = button("勾选小实例 · 140")
    quick.click()
    chosen = p.locator(".instance.marked")
    expect(chosen).to_have_count(140)
    area.fill("13")
    expect(chosen).to_have_count(0)
    button("恢复默认").click()
    button("全选当前灾种").click()
    expect(button("删除勾选的 148 个实例")).to_be_disabled()
    button("取消勾选").click()
    p.get_by_label("实例排序").select_option("area")
    quick.click()
    p.get_by_label("只看勾选").check()
    expect(p.locator(".instance")).to_have_count(140)
    p.get_by_label("只看勾选").uncheck()
    first = p.locator(".instance input").first
    first.uncheck()
    expect(chosen).to_have_count(139)
    first.check()
    expect(chosen).to_have_count(140)
    expect(button("刷新统计和编号图")).to_be_disabled()
    p.wait_for_timeout(320)
    p.screenshot(path=WORK / "logs/checked.png")
    p.set_viewport_size({"width": 1100, "height": 760})
    expect(button("删除勾选的 140 个实例")).to_be_in_viewport()
    assert p.locator("aside").evaluate("el => el.scrollWidth <= el.clientWidth")
    p.screenshot(path=WORK / "logs/compact.png")
    record_count = len(db.audit(s.id))
    dialogs = []

    def handle(dialog):
        dialogs.append(dialog.message)
        if len(dialogs) == 1:
            dialog.dismiss()
        else:
            dialog.accept()

    p.on("dialog", handle)
    deletion = "删除勾选的 140 个实例"
    button(deletion).click()
    assert len(dialogs) == 1 and "保留 8 个" in dialogs[0]
    assert db.get(s.id) == full and len(db.audit(s.id)) == record_count
    expect(chosen).to_have_count(140)
    after = commit(deletion, 8)
    assert len(dialogs) == 2 and len(db.audit(s.id)) == record_count + 1
    assert after.revision == full.revision + 1
    assert np.array_equal(mask(filtered), mask(after))
    assert after.working_instances == [
        o for o in full.working_instances if o.area_px >= 100
    ]
    expect(chosen).to_have_count(0)
    p.get_by_label("实例排序").select_option("number")
    expect(p.locator(".instance b")).to_have_text([f"#{i}" for i in range(1, 9)])
    assert commit("撤销", 148).working_instances == full.working_instances
    assert commit("重做", 8).working_instances == after.working_instances
    p.set_viewport_size({"width": 1440, "height": 960})
    p.locator("aside").evaluate("el => el.scrollTop = 0")
    with p.expect_response(lambda r: r.url.endswith("/observations")) as obs:
        button("刷新统计和编号图").click()
    assert obs.value.ok
    assert obs.value.json()["facts"]["mask_pixels"] == int(mask(s).sum())
    expect(p.locator(".observations")).to_contain_text("最新")
    p.wait_for_timeout(350)
    p.screenshot(path=WORK / "logs/clean.png")
    assert len(calls) == 2
    assert inputs == {k: file_hash(Path(v)) for k, v in s.paths.items()}
    print(
        "PASS cancel, delete 140 in one revision, 8 pixel-identical, undo/redo, 1–8, refresh, originals unchanged"
    )
    # 同来源另一尺寸。前景点保护一个单像素，另一个单像素滤掉，二像素照常保留。
    pixels = np.random.default_rng(112).integers(20, 230, (128, 128, 3), dtype=np.uint8)
    original = np.zeros((128, 128), dtype=np.uint8)
    original[6:16, 16:26] = 255
    Image.fromarray(pixels).save(WORK / "rgb/tiny.png")
    Image.fromarray(original).save(WORK / "mask/tiny.png")
    spec = generic.Source(
        name=s.source,
        root=str(WORK),
        rgb_glob="rgb/tiny.png",
        mask_pattern="mask/{stem}.png",
    )
    tiny = generic.sample(spec, next(iter(generic.scan(spec)))["paths"])
    db.save(tiny, "import", {})
    assert tiny.triage_status == "active"
    area.fill("48")
    p.reload()
    p.locator(".tile strong[title$='tiny.png']").click()
    expect(area).to_have_value("2")
    button("前景点").click()
    p.locator("canvas").first.click()
    expect(stats).to_contain_text("3 → 2")
    expect(p.locator(".fragmentControls")).to_contain_text("1 个小区域由前景点保留")
    with p.expect_response(lambda r: r.url.endswith("/instances")) as edit:
        button("追加为新实例").click()
    assert edit.value.ok
    expect(p.locator(".instance")).to_have_count(3)
    record = db.get(tiny.id)
    assert sorted(o.area_px for o in record.working_instances) == [1, 2, 100]
    assert record.working_instances[0] == tiny.working_instances[0]
    area.fill("101")
    button("勾选小实例 · 2").click()
    expect(chosen).to_have_count(2)
    expect(p.locator(".instance input").first).not_to_be_checked()
    button("研判").click()
    button("精修").click()
    expect(chosen).to_have_count(0)
    area.fill("4")
    button("背景点").click()
    p.locator("canvas").first.click()
    expect(stats).to_contain_text("3 → 0")
    expect(button(replace)).to_be_disabled()
    expect(button("追加为新实例")).to_be_disabled()
    button("取消候选").click()
    assert db.get(tiny.id) == record
    assert len(calls) == 4
    print(
        "PASS 128 px, protected positive, retained two-pixel region, raw instance spared, empty blocked, no extra predictions"
    )


if __name__ == "__main__":
    sample, raw = seed()
    calls = []

    def simulate(s, simulated, points, box):
        assert simulated
        calls.append(points)
        if s.width == 128:
            a = np.zeros((128, 128), np.uint8)
            x, y, _ = points[0]
            a[int(y), int(x)] = a[47, 23] = 255
            a[99, 86:88] = 255
            return {"mask": base64.b64encode(png(a)).decode(), "score": 0.85}
        assert s.id == sample.id
        return {"mask": raw, "score": 0.95}

    routes.segment = simulate
    run(demo)

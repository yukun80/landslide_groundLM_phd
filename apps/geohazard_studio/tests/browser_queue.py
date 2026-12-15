"""在隔离库比较同一百张图、同一组保留与采用决定。"""

import json
import shutil
import sys
import time
from pathlib import Path

from browser_solo import WORK, cp, db, expect, file_hash, run, snapshot
from solo_pool import backup, pool


def start(p):
    p.set_default_timeout(20000)
    p.get_by_label("筛选工作集").select_option(index=1)
    p.locator(".maskProgress").wait_for()
    p.locator(".tabs button").nth(1).click()
    p.locator(".tile").first.wait_for()
    p.get_by_role("button", name="按来源精修", exact=True).click()
    expect(p.locator(".diffCard")).to_have_count(100, timeout=20000)


def compare(p):
    button = lambda text: p.get_by_role("button", name=text, exact=True)
    start(p)
    cards = p.locator(".diffCard")
    keep = cards.locator("strong[title]").evaluate_all(
        "els => els.slice(0,50).map(e=>e.title)"
    )
    p.evaluate(
        "window.steps=[];document.addEventListener('click',e=>{if(e.target.closest('button,input'))steps.push(e.target.closest('button,input').innerText||'input')},true)"
    )
    begin = time.perf_counter()
    if before:
        for sid in keep:
            cards.filter(has=p.locator(f'strong[title="{sid}"]')).get_by_text(
                "单图细修"
            ).click()
            expect(p.get_by_title("下一例")).to_have_count(0)
            button("保留当前掩膜并确认").click()
            expect(p.locator(".maskPanel")).to_contain_text("掩膜已确认")
            button("返回来源精修").click()
            expect(cards).to_have_count(100, timeout=20000)
        button("本页全选").click()
        total = 50
    else:
        assert keep == reference["keep"]
        button("本页采用可用建议").click()
        for i in range(50):
            cards.nth(i).get_by_role("button", name="保留当前", exact=True).click()
        total = 100
    button(f"核对并提交 {total} 张").click()
    button(f"确认提交 {total} 张").click()
    expect(p.get_by_text(f"成功 {total}", exact=False)).to_be_visible(timeout=40000)
    elapsed = round(time.perf_counter() - begin, 2)
    steps = p.evaluate("window.steps")
    data = {
        "clicks": len(steps),
        "single": steps.count("单图细修"),
        "submits": sum("确认提交" in s or "保留当前掩膜并确认" in s for s in steps),
        "page": steps.count("下一页"),
        "seconds": elapsed,
    }
    print(data)
    results = json.loads(json.dumps(snapshot()))
    assert all(
        db.get(i).mask_confirmation["decision"] == ("keep" if i in keep else "refine")
        for i in results
    )
    hashes = {
        path: file_hash(Path(path)) for s in db.records() for path in s.paths.values()
    }
    assert hashes == original
    (WORK / "logs/comparison.json").write_text(
        json.dumps(
            dict(**data, steps=steps, results=results, keep=keep, files=hashes),
            ensure_ascii=False,
            indent=2,
        )
    )
    if not before:
        assert results == reference["results"]


if __name__ == "__main__":
    before = sys.argv[1] == "--baseline"
    if before:
        db.init()
        pool(WORK, 100)
        plan = cp.Plan(mode="full_active", name="百图对照")
        cp.create(plan, cp.select(plan)[0]["fingerprint"])
        backup(WORK / "initial.sqlite")
        original = {
            path: file_hash(Path(path))
            for s in db.records()
            for path in s.paths.values()
        }
    else:
        prior = WORK.parent / sys.argv[1]
        assert prior.resolve().parent == WORK.parent.resolve()
        reference = json.loads((prior / "logs/comparison.json").read_text())
        original = reference["files"]
        shutil.copy2(prior / "initial.sqlite", db.DB)
        shutil.copytree(prior / "cache", WORK / "cache", dirs_exist_ok=True)
        db.init()
    run(compare)

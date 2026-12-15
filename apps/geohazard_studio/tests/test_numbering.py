"""同图按灾种编号，编辑和精修只使用内部实例号。"""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from test_mask_refinement import choose, propose
from test_studio_v4 import sample_pool
from test_studio_v42 import isolate  # noqa: F401

from backend import db
from backend.core import annotations as ann
from backend.core import benchmark_exporter as exporter
from backend.core import knowledge_pack, numbering, rag_workshop, refinement_review
from backend.core import mask_refinement as refine
from backend.core.adapters import generic
from backend.core.instance_engine import activate
from backend.core.raster_engine import instance_pixels
from backend.schemas import Edit, Review
from backend.settings import WORK, file_hash
from scripts.verify_export import verify

pytestmark = pytest.mark.usefixtures("isolate")


def sparse(tmp_path):
    for sub in ("rgb", "mask"):
        (tmp_path / sub).mkdir()
    data = np.random.default_rng(394).integers(10, 240, (128, 128, 3), dtype=np.uint8)
    Image.fromarray(data).save(tmp_path / "rgb/tiles.png")
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[2, 2] = 255
    for a in (12, 49, 89):
        mask[a : a + 20, a : a + 19] = 255
    Image.fromarray(mask).save(tmp_path / "mask/tiles.png")
    spec = generic.Source(
        name="编号",
        root=str(tmp_path),
        mask_pattern="mask/{stem}.png",
        declaration={
            "source": "编号",
            "split": "train",
            "prefix": "",
            "region": "合成区",
            "evidence": "试验",
            "reviewer": "原审",
            "confirmed": True,
        },
    )
    s = generic.sample(spec, next(iter(generic.scan(spec)))["paths"])
    s.minimum_area_px = 8
    db.save(s, "import", {})
    assert s.triage_status == "active"
    return s


def observe(s, **kw):
    return ann.update_observations(
        s,
        **s.model_dump(
            include={"version", "revision", "mask_revision_hash", "hazard_type"}
        ),
        **kw,
    )


def change(s, action, instance=None, **kw):
    db.edit(s, Edit(action=action, revision=s.revision, instance_id=instance, **kw))


def text(s, phrase, status="Edit"):
    ann.review(
        s,
        Review(
            status=status, reviewer="原审", answers={**s.review.answers, "T2": phrase}
        ),
    )


def strip_fields(s):
    with db.connect() as con:
        con.execute(
            """UPDATE samples SET record=json_remove(record,'$.numbering_mode','$.answer_numbers','$.highest_instance_id') WHERE id=?""",
            (s.id,),
        )
    return db.get(s.id)


def test_filter_delete_restore_append_and_history(tmp_path):
    s = sparse(tmp_path)
    original = {k: file_hash(Path(v)) for k, v in s.paths.items()}
    assert numbering.mapping(s) == {1: 2, 2: 3, 3: 4}
    before = (s.revision, s.mask_revision_hash)
    facts = observe(s)["facts"]
    assert [i["id"] for i in facts["instances"]] == [1, 2, 3]
    assert before == (s.revision, s.mask_revision_hash)
    assert not s.review.answers
    old = s.model_copy(deep=True)
    change(s, "delete", 3)
    assert numbering.mapping(s) == {1: 2, 2: 4}
    assert all(s.derived[k].stale for k in ["atomic_facts", "som_preview"])
    with pytest.raises(ValueError, match="更新"):
        observe(old)
    observe(s)
    assert numbering.mapping(db.get(s.id)) == {1: 2, 2: 4}
    change(s, "undo")
    assert s.working_instances == old.working_instances
    change(s, "redo")
    assert numbering.mapping(s) == {1: 2, 2: 4}
    change(s, "delete", 4)
    s = strip_fields(s)
    polygon = [[[[30, 65], [30, 78], [39, 78], [39, 65]]]]
    change(s, "append", polygon=polygon)
    assert numbering.mapping(s) == {1: 2, 2: 5}
    change(s, "undo")
    change(s, "replace", polygon=polygon)
    assert numbering.mapping(s) == {1: 6}
    change(s, "restore")
    assert numbering.mapping(s) == {i: i for i in (1, 2, 3, 4)}
    change(s, "clear")
    assert not numbering.mapping(s) and not observe(s)["facts"]["instances"]
    assert original == {k: file_hash(Path(v)) for k, v in s.paths.items()}


def test_same_number_new_object_needs_deliberate_recheck(tmp_path):
    s = sparse(tmp_path)
    ann.refresh(s)
    text(s, "核实 #2 的位置")
    change(s, "delete", 2)
    observe(s)
    assert s.answer_numbers[2] == 3 and numbering.mapping(s)[2] == 4
    with pytest.raises(ValueError, match="逐项核对"):
        ann.recheck(s, s.version)
    with pytest.raises(ValueError, match="过期"):
        text(s, "核实 #2 的位置", "Approved")
    ann.recheck(s, s.version, confirmed_numbers=True)
    assert s.answer_numbers == {1: 3, 2: 4} and ann.current(s, "annotations")
    assert s.review.status == "Edit" and not s.reviewed_hash
    for bad in ("#4", "＃４", "实例 4", "编号 #4"):
        with pytest.raises(ValueError, match="不存在"):
            text(s, bad)
    text(s, "新的 #2 位于右下方", "Approved")


def test_old_review_and_figure_preserved_until_explicit_switch(tmp_path):
    s = sparse(tmp_path)
    s.numbering_mode = "legacy"
    ann.refresh(s)
    refine.confirm(s, choose(s))
    text(s, "保留原文 #4", "Approved")
    card = {
        "sample_id": s.id,
        "case_type": "regular",
        "summary_text": "原文 #4",
        "required_modalities": ["RGB"],
    }
    rag_workshop.edit("cases", "C-old", card.copy())
    assert len(knowledge_pack.safe_cases(True)[0]) == 1
    s = strip_fields(s)
    before = s.model_copy(deep=True)
    original = ann.panel(s)
    assert numbering.presentation(s)["legacy_numbers"]
    assert numbering.mapping(s) == {2: 2, 3: 3, 4: 4}
    assert ann.panel(s, rebuild=True) == original
    assert db.get(s.id) == before
    assert numbering.case_matches(s, {})
    with pytest.raises(ValueError, match="已核验"):
        observe(s, renumber=True)
    text(s, "保留原文 #4")
    observe(s)
    assert s.derived["som_preview"] == before.derived["som_preview"]
    observe(s, renumber=True)
    s = db.get(s.id)
    assert s.answer_numbers == {2: 2, 3: 3, 4: 4} and numbering.mapping(s) == {
        1: 2,
        2: 3,
        3: 4,
    }
    assert (
        s.revision == before.revision
        and s.mask_revision_hash == before.mask_revision_hash
    )
    assert s.mask_confirmation == before.mask_confirmation
    assert ann.panel(s) != original and s.review.answers == before.review.answers
    assert s.derived["annotations"].stale and s.derived["rag_case_sync"].stale
    assert not knowledge_pack.safe_cases(True)[0]
    assert not numbering.case_matches(s, {})
    with pytest.raises(ValueError, match="不存在"):
        ann.recheck(s, s.version, confirmed_numbers=True)
    with pytest.raises(ValueError, match="过期"):
        exporter.export_package([s], "benchmark_v1")
    text(s, "新图 #3")
    ann.recheck(s, s.version, confirmed_numbers=True)
    assert s.derived["rag_case_sync"].stale and s.review.answers["T2"] == "新图 #3"
    text(s, "新图 #3", "Approved")
    assert knowledge_pack.safe_cases(True)[1]["excluded"] == {"C-old": "stale"}
    with pytest.raises(ValueError, match="不存在"):
        rag_workshop.edit("cases", "C-old", card.copy())
    rag_workshop.edit("cases", "C-old", {**card, "summary_text": "新图 #3"})
    cases, _ = knowledge_pack.safe_cases(True)
    assert len(cases) == 1 and cases[0]["instance_numbering"] == {
        "1": 2,
        "2": 3,
        "3": 4,
    }


def test_stale_legacy_text_no_longer_locks_numbers(tmp_path):
    s = sparse(tmp_path)
    s.numbering_mode = "legacy"
    ann.refresh(s)
    text(s, "原文 #4")
    s.derived["annotations"].stale = True
    db.save(s, "legacy", {})
    s = strip_fields(s)
    page = numbering.presentation(s)
    assert not page["legacy_numbers"] and page["instance_labels"][2] == "#1"
    assert (
        page["derived"]["som_preview"]["stale"]
        and page["derived"]["atomic_facts"]["stale"]
    )
    observe(s)
    assert ann.current(s, "som_preview") and ann.current(s, "atomic_facts")
    assert not ann.current(s, "annotations") and s.review.answers["T2"] == "原文 #4"


def test_other_hazard_and_negative_do_not_renumber_review(tmp_path):
    s = sample_pool(tmp_path, 1)[0]
    activate(s, "talus_slope")
    ann.refresh(s)
    text(s, "#1 岩屑坡", "Approved")
    before = s.model_copy(deep=True)
    assert numbering.labels(s) == {1: "滑坡 #1", 2: "岩屑坡 #1"}
    activate(s, "landslide")
    change(s, "update", 1, label="hard_negative")
    assert numbering.labels(s) == {1: "负例 1", 2: "#1"}
    activate(s, "talus_slope")
    assert s.derived == before.derived and s.review == before.review
    assert s.reviewed_hash == before.reviewed_hash and s.answer_numbers == {1: 2}
    assert ann.panel(s) == ann.panel(before)
    assert [o["id"] for o in ann.gis.facts(s).instances] == [1]
    change(s, "update", 1, label="talus_slope")
    assert numbering.mapping(s) == {1: 1, 2: 2} and not s.reviewed_hash
    assert not ann.current(s, "annotations")


def test_proposals_keep_internal_targets(tmp_path):
    s = sparse(tmp_path)
    propose(s)
    row = refinement_review.inspect_sample(s)
    assert row["labels"] == {2: "#1", 3: "#2", 4: "#3"} and 2 in row["accept"]
    retained = s.working_instances[1:]
    refine.confirm(s, choose(s, 2))
    assert s.mask_confirmation["instances"] == [2]
    assert exporter.lineage.metadata(s, False)["mask_confirmation"]["instances"] == [1]
    assert s.working_instances[0].source == "sam2"
    assert s.working_instances[1:] == retained and numbering.mapping(s)[1] == 2


def test_prompt_condition_pixels_and_package(tmp_path):
    s = sparse(tmp_path)
    ann.refresh(s)
    f = ann.gis.facts(s)
    assert ann.llm.evidence(s, f)[0]["ids"] == [1, 2, 3]
    text(s, "#2 位于中间", "Approved")
    f.geo["relationships"] = {
        "road": {"distance_m": 10, "within_m": {"50": True, "100": True}}
    }
    f.instances[1]["relationships"] = {
        "road": {"distance_m": 10, "within_m": {"50": True, "100": True}}
    }
    (tmp_path / s.unit_id).mkdir()
    t3 = exporter.make_tasks(f, s, "mask", tmp_path, True)["T3"]
    assert t3["target_ids"] == [2]
    assert np.array_equal(
        np.asarray(Image.open(tmp_path / t3["conditional_mask"])) > 0,
        instance_pixels(s, [s.working_instances[1]]),
    )
    release = exporter.export_package([s], "benchmark_v1")
    folder = WORK / "exports" / release["id"]
    row = json.loads((folder / "benchmark.jsonl").read_text())
    assert row["instance_numbering"] == {"1": 2, "2": 3, "3": 4}
    assert [
        o["instance_id"] for o in json.loads((folder / row["instances"]).read_text())
    ] == [1, 2, 3]
    assert (folder / row["som"]).read_bytes() == ann.panel(s)
    assert [o["id"] for o in row["atomic_facts"]["instances"]] == [1, 2, 3]
    verify(folder.with_suffix(".zip"))
    promoted = exporter.export_package([s], "benchmark_v2", parent=release["id"])
    gold_folder = WORK / "exports" / promoted["id"]
    gold = json.loads((gold_folder / "benchmark.jsonl").read_text())
    assert gold["instance_numbering"] == row["instance_numbering"]
    assert gold["tasks"]["T2"]["text"] == "#2 位于中间"
    verify(gold_folder.with_suffix(".zip"))


def test_old_multiclass_review_is_not_rewritten_on_unrelated_edit(tmp_path):
    s = sample_pool(tmp_path, 1)[0]
    activate(s, "talus_slope")
    s.numbering_mode = "legacy"
    ann.refresh(s)
    text(s, "沿用岩屑坡 #2", "Approved")
    old = strip_fields(s)
    fig = ann.panel(old)
    assert numbering.labels(old) == {1: "滑坡 #1", 2: "岩屑坡 #2"}
    activate(old, "landslide")
    change(old, "delete", 1)
    other = db.get(s.id)
    assert other.hazard_type == "talus_slope"
    assert other.answer_numbers is None and other.numbering_mode is None
    assert (
        other.review.status == "Approved" and other.review.answers == s.review.answers
    )
    assert other.derived == s.derived and ann.panel(other) == fig
    change(other, "append", polygon=[[[[1, 28], [16, 28], [16, 45], [1, 45]]]])
    assert other.review.status == "Edit" and other.answer_numbers == {2: 2}
    assert (
        numbering.mapping(other) == {1: 2, 2: 3} and other.derived["annotations"].stale
    )
    assert other.review.answers["T2"] == "沿用岩屑坡 #2"

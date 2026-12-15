"""独立发布知识包，所有图片均为相对路径，不依赖原始教材。"""

import json
import shutil
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path

from backend import db
from backend.core import numbering
from backend.core import rag_workshop as rag
from backend.core.annotations import current
from backend.core.instance_engine import activate, source_signature, targets
from backend.core.knowledge_importer import asset, normalized
from backend.core.leakage_audit import ReferenceIndex, background, comparable
from backend.schemas import KnowledgeChunk
from backend.settings import WORK, file_hash, profile, write_json

ROOT = WORK / "knowledge_packs"


def bundle_rules(rows: list[dict], folder: Path, official: bool) -> list[dict]:
    out = []
    for row in rows:
        if official and not row.get("route_reviewed"):
            continue
        record = {**row}
        for group in ("figure_examples", "structured_tables"):
            record[group] = [
                c for c in row.get(group, []) if not official or c["verified"]
            ]
        rule = normalized(record)
        rag.check_card("rules", rule)
        for group, field, kind in (
            ("figure_examples", "asset_rel_path", "figures"),
            ("structured_tables", "table_image_rel_path", "tables"),
        ):
            for item in rule[group]:
                if item[field]:
                    path = asset(item[field], kind)
                    relative = f"assets/{kind}/{path.name}"
                    output = folder / relative
                    output.parent.mkdir(parents=True, exist_ok=True)
                    if not output.exists():
                        shutil.copyfile(path, output)
                    item[field] = relative
        out.append(rule)
    return out


def safe_cases(official: bool) -> tuple[list, dict]:
    refs, _, missing = background([])
    with db.connect() as con:
        test = [
            comparable(json.loads(row[0]))
            for row in con.execute("select signature from catalog where split!='train'")
        ]
    index = ReferenceIndex(refs + test)
    incomplete = sum(
        not (
            r.get("footprint")
            or (r.get("declaration") or {}).get("confirmed")
            and r.get("phash")
        )
        for r in refs + test
    )
    cases = []
    skipped = {}
    for c in rag.stored("cases"):
        cid = c["case_id"]
        issue = ""
        if (
            c.get("split") != "train"
            or c.get("source") == "GVLM"
            or c.get("stale")
            or c.get("triage_status") in ("excluded_invalid", "quarantined")
        ):
            issue = "invalid"
        elif official and not c.get("route_reviewed"):
            issue = "pending"
        elif (
            not refs
            or incomplete
            or missing
            or not (
                c.get("footprint")
                or (c.get("declaration", {}) or {}).get("confirmed")
                and c.get("phash")
            )
        ):
            issue = "missing_evidence"
        elif any(index.matches(comparable(c))):
            issue = "overlap"
        elif c.get("sample_id"):
            try:
                s = db.get(c["sample_id"])
                db.check_quality(s)
                code = c.get("hazard_type", "landslide")
                activate(s, code)
                if (
                    code not in targets(s)
                    or not rag.eligible(s)
                    or s.split != "train"
                    or s.source == "GVLM"
                    or s.review.status not in ("Approved", "Abstain")
                    or s.reviewed_hash != s.mask_revision_hash
                    or s.source_signature != source_signature(s)
                    or not current(s, "rag_case_sync")
                    or s.derived["rag_case_sync"].key != cid
                    or not numbering.case_matches(s, c)
                    or c.get("revision") != s.basis_revision
                    or c.get("based_on_mask_hash") != s.mask_revision_hash
                    or any(not current(s, k) for k in s.derived)
                ):
                    issue = "stale"
            except (OSError, ValueError):
                issue = "unavailable"
        if issue:
            skipped[cid] = issue
            continue
        rag.check_card("cases", c)
        cases.append(c)
    return cases, {
        "reference_samples": len(refs),
        "workspace_heldout": len(test),
        "references_missing_evidence": incomplete,
        "unavailable": missing,
        "excluded": skipped,
        "leaks_found": 0,
        "spatial_isolation_verified": bool(refs)
        and not missing
        and all(r.get("footprint") for r in cases + test + refs),
    }


def chunks(rules, cases):
    for rule in rules:
        checked = bool(rule.get("route_reviewed"))
        common = {
            "required_modalities": rule["required_modalities"],
            "hazard_types": rule["hazard_types"],
            "source_ref": rule["source_pdf"],
            "source_page": str(rule["source_section_or_page"]),
            "verified": checked,
        }
        prefix = "rule/" + rule["rule_id"]
        yield KnowledgeChunk(
            chunk_id=prefix,
            chunk_type="rule_text",
            text_payload=rule["title"] + "\n" + rule["rule_text"],
            image_paths=[],
            **common,
        )
        for f in rule["figure_examples"]:
            mods = common["required_modalities"].copy()
            if f["modality"] not in (*mods, "schematic"):
                mods.append(f["modality"])
            yield KnowledgeChunk(
                chunk_id=prefix + "/figure/" + f["figure_id"],
                chunk_type="rule_figure",
                text_payload="\n".join([rule["title"], f["caption"], f["visual_cues"]]),
                image_paths=[f["asset_rel_path"]],
                required_modalities=mods,
                hazard_types=[f["hazard_type"]],
                source_ref=f["source_ref"] or common["source_ref"],
                source_page=f["source_page"] or common["source_page"],
                verified=checked and f["verified"],
            )
        for t in rule["structured_tables"]:
            path = t["table_image_rel_path"]
            yield KnowledgeChunk(
                chunk_id=prefix + "/table/" + t["table_id"],
                chunk_type="rule_table",
                text_payload=t["title"] + "\n" + t["linearized_text"],
                image_paths=[path] if path else [],
                **{
                    **common,
                    "source_ref": t["source_ref"] or common["source_ref"],
                    "source_page": t["source_page"] or common["source_page"],
                    "verified": checked and t["verified"],
                },
            )
    for c in cases:
        yield KnowledgeChunk(
            chunk_id="case/" + c["case_id"],
            chunk_type="case_prototype",
            text_payload=c["summary_text"],
            image_paths=[],
            required_modalities=c["required_modalities"],
            hazard_types=[c.get("hazard_type", "landslide")],
            source_ref=c["source_sample_id"],
            verified=bool(c.get("route_reviewed")),
        )


def publish(tier: str) -> dict:
    if tier not in ("official", "preview"):
        raise ValueError("知识包类型错误")
    official = tier == "official"
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
    name = f"knowledge_{tier}_v4_{stamp}"
    ROOT.mkdir(exist_ok=True)
    target = ROOT / name
    with rag.LOCK, tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp) / name
        for sub in ("figures", "tables"):
            (folder / "assets" / sub).mkdir(parents=True)
        rules = bundle_rules(rag.load("rules"), folder, official)
        cases, audit = safe_cases(official)
        if not rules and not cases:
            raise ValueError("没有适用条目，请先核验规则或案例")
        write_json(folder / "rules.json", {"rules": rules})
        write_json(folder / "cases.json", {"cases": cases})
        write_json(folder / "leakage_audit.json", audit)
        identifiers = set()
        images = set()
        with (folder / "multimodal_chunks.jsonl").open("w") as stream:
            for chunk in chunks(rules, cases):
                if chunk.chunk_id in identifiers or official and not chunk.verified:
                    raise ValueError("切片编号重复或未经核验")
                identifiers.add(chunk.chunk_id)
                images.update(chunk.image_paths)
                stream.write(chunk.model_dump_json() + "\n")
        hashes = {
            str(p.relative_to(folder)): file_hash(p)
            for p in folder.rglob("*")
            if p.is_file()
        }
        if any(hashes.get(name) != Path(name).stem for name in images):
            raise ValueError("图片未完整归档")
        info = {
            "id": name,
            "pack_tier": tier,
            "schema": "studio_knowledge_v4",
            "test_only": bool(profile or not official),
            "rules": len(rules),
            "text_only": sum(
                not r["figure_examples"] and not r["structured_tables"] for r in rules
            ),
            "with_figures": sum(bool(r["figure_examples"]) for r in rules),
            "with_tables": sum(bool(r["structured_tables"]) for r in rules),
            "cases": len(cases),
            "chunks": len(identifiers),
            "assets": len(images),
            "all_assets_present": True,
            "leakage": audit,
            "sha256": hashes,
        }
        write_json(folder / "knowledge_manifest.json", info)
        shutil.make_archive(str(Path(tmp) / name), "zip", tmp, name)
        folder.rename(target)
        (Path(tmp) / (name + ".zip")).rename(ROOT / (name + ".zip"))
    return dict(info, download="/api/knowledge/packs/" + name, output=str(target))

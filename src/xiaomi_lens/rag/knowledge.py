"""读取已经发布的 Studio V4 离线知识包。"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from .case_store import CasePrototype, CaseStore, extract_visual_descriptor
from .isolation import reserved
from .rule_store import RuleCard, RuleStore
from .snapshots import inside, verify_files


def load_pack(folder: Path) -> tuple[RuleStore, CaseStore]:
    manifest = json.loads((folder / "knowledge_manifest.json").read_text())
    if (manifest.get("schema") != "studio_knowledge_v4" or manifest.get("test_only") is not False
            or manifest.get("pack_tier") != "official" or not manifest.get("all_assets_present")):
        raise ValueError("仅接受非测试的正式知识包")
    verify_files(folder, manifest, {"rules.json","cases.json","multimodal_chunks.jsonl","leakage_audit.json"})
    audit = json.loads((folder/"leakage_audit.json").read_text())
    if audit != manifest["leakage"] or audit.get("leaks_found") != 0:
        raise ValueError("知识包隔离记录不一致")
    parents = {}
    expected = set()
    for kind in ("rules","cases"):
        entries = json.loads((folder/f"{kind}.json").read_text())[kind]
        if len(entries) != manifest[kind]:
            raise ValueError("父项计数不一致")
        for parent in entries:
            stem = kind[:-1]
            key = stem + "/" + parent[stem+"_id"]
            if (not parent[stem+"_id"] or "/" in parent[stem+"_id"] or key in parents
                    or parent.get("route_reviewed") is not True or parent.get("verified") is False):
                raise ValueError("父项编号重复或未经审核")
            parents[key] = parent
            expected.add(key)
            for group, label in (("figure_examples","figure"), ("structured_tables","table")):
                for child in parent.get(group, []):
                    ref = f"{key}/{label}/" + child[label+"_id"]
                    if ref in parents or not child["verified"]:
                        raise ValueError("附件编号重复或未经审核")
                    parents[ref] = child
                    expected.add(ref)
    rules, cases, assets = [], [], set()
    with (folder / "multimodal_chunks.jsonl").open() as stream:
        for line in stream:
            chunk = json.loads(line)
            key = chunk["chunk_id"]
            if key not in expected or chunk["verified"] is not True:
                raise ValueError("知识条目多余、重复或未经审核")
            expected.remove(key)
            ids = key.split("/")
            parent, child = parents["/".join(ids[:2])], parents[key]
            kind = chunk["chunk_type"]
            required = set(parent["required_modalities"]) | set(chunk["required_modalities"]) | set(child.get("required_modalities",[]))
            hazard = set(parent.get("hazard_types",[parent.get("hazard_type","landslide")])) & set(chunk["hazard_types"])
            if child.get("hazard_types"):
                hazard &= set(child["hazard_types"])
            if child.get("hazard_type"):
                hazard &= {child["hazard_type"]}
            if child.get("modality") not in (None,"schematic"):
                required.add(child["modality"])
            if not required or not hazard:
                raise ValueError("灾种或适用观测缺失")
            attachment = child.get("asset_rel_path") or child.get("table_image_rel_path")
            paths = chunk["image_paths"]
            if paths != ([attachment] if attachment else []):
                raise ValueError("附件与父项不符")
            descriptor = []
            for relative in paths:
                path = inside(folder,relative)
                if manifest["sha256"].get(relative) != path.stem:
                    raise ValueError("附件指纹不符")
                with Image.open(path) as image:
                    image.verify()
                descriptor = extract_visual_descriptor([path])
                assets.add(relative)
            if ids[0] == "case":
                if (kind != "case_prototype" or chunk["source_ref"] != parent["source_sample_id"]
                        or chunk["text_payload"] != parent["summary_text"]):
                    raise ValueError("案例来源或正文不符")
                if (reserved(parent) or parent.get("split")!="train" or not parent.get("footprint")
                        or not audit.get("spatial_isolation_verified") or not audit.get("reference_samples")
                        or not parent.get("optical_sha256") or key[5:] in audit.get("excluded",{})):
                    raise ValueError("案例隔离依据不足")
                cases.append(CasePrototype(key,parent["source_sample_id"],"train",parent.get("region_id",""),
                    parent.get("case_type","regular"),chunk["text_payload"],parent.get("physical_vector",[]),
                    descriptor or parent.get("visual_vector",[]),parent["footprint"],parent.get("image_sha256",""),
                    parent["optical_sha256"],parent.get("dhash"),required_modalities=tuple(sorted(required)),
                    hazard_types=tuple(sorted(hazard)), units=parent.get("units",{}),event_id=parent.get("event_id",""),
                    phash=parent.get("phash"),source_ref=chunk["source_ref"],image_paths=tuple(paths)))
                continue
            ref = child.get("source_ref") or parent["source_pdf"]
            page = str(child.get("source_page") or parent["source_section_or_page"])
            if (not ref or page.strip() in ("", "None","0","-1") or chunk["source_ref"] != ref
                    or str(chunk["source_page"]) != page):
                raise ValueError("出处或页码不一致")
            if len(ids)==2:
                expected_kind, text = "rule_text", parent["title"]+"\n"+parent["rule_text"]
            elif ids[2]=="figure":
                expected_kind, text = "rule_figure", "\n".join([parent["title"],child["caption"],child["visual_cues"]])
            else:
                expected_kind, text = "rule_table", child["title"]+"\n"+child["linearized_text"]
            if kind != expected_kind or text != chunk["text_payload"]:
                raise ValueError("图表或规则正文与审核版本不一致")
            if kind == "rule_table":
                text += "\n" + json.dumps({k:v for k,v in child.items() if k in
                    ("columns","rows","units","exceptions","unit","exception","notes")},ensure_ascii=False)
            quantitative=set(parent.get("quantitative",[])) | set(child.get("quantitative",[]))
            if kind=="rule_table":
                quantitative |= required & {"DEM","InSAR"}
            if kind=="rule_figure" and not paths:
                kind="caption_only"
            rules.append(RuleCard(key,parent.get("category",""),parent["title"],text,
                source_pdf=ref,source_section_or_page=page,required_modalities=tuple(sorted(required)),
                hazard_types=tuple(sorted(hazard)),image_paths=tuple(paths),chunk_type=kind,
                visual_vector=tuple(descriptor),quantitative=tuple(sorted(quantitative))))
    if expected or len(rules)+len(cases) != manifest["chunks"] or len(assets) != manifest["assets"]:
        raise ValueError("附件或切片计数不符")
    return RuleStore(rules,"studio_knowledge_v4"), CaseStore(cases,"studio_knowledge_v4")

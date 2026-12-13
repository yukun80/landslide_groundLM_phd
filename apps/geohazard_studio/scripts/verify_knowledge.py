"""仅用知识包内文件组装图文输入，无须启动 Studio 或下载模型。"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image


def verify(folder: Path, allow_preview=False, allow_test=False):
    folder = folder.resolve()
    manifest = json.loads((folder / "knowledge_manifest.json").read_text())
    tier = manifest["pack_tier"]
    assert tier in ("official", "preview") and folder.name.startswith(
        "knowledge_" + tier + "_"
    )
    if (
        tier == "preview"
        and not allow_preview
        or manifest["test_only"]
        and tier == "official"
        and not allow_test
    ):
        raise ValueError("仅允许正式实验包，请检查测试和预览标识")

    def local(name):
        path = (folder / name).resolve()
        assert not Path(name).is_absolute() and path.is_relative_to(folder)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["sha256"][name]
        return path

    for path in manifest["sha256"]:
        local(path)
    assets = set()
    seen = set()
    counts = Counter()
    for line in local("multimodal_chunks.jsonl").read_text().splitlines():
        item = json.loads(line)
        assert item["chunk_id"] not in seen
        seen.add(item["chunk_id"])
        assert item["text_payload"].strip() and item["source_ref"]
        assert item["chunk_type"] in (
            "rule_text",
            "rule_figure",
            "rule_table",
            "case_prototype",
        )
        assert "RGB" in item["required_modalities"] and isinstance(
            item["hazard_types"], list
        )
        assert tier == "preview" or item["verified"] is True
        counts[item["chunk_type"]] += 1
        for ref in item["image_paths"]:
            with Image.open(local(ref)) as image:
                image.convert("RGB").load()
            assets.add(ref)
    rules = json.loads(local("rules.json").read_text())["rules"]
    refs = {f["asset_rel_path"] for r in rules for f in r["figure_examples"]}
    refs.update(
        t["table_image_rel_path"]
        for r in rules
        for t in r["structured_tables"]
        if t["table_image_rel_path"]
    )
    assert refs == assets and len(assets) == manifest["assets"]
    assert len(seen) == manifest["chunks"]
    return {
        "tier": tier,
        "assets": len(assets),
        "chunks": len(seen),
        "counts": dict(counts),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--allow-preview", action="store_true")
    parser.add_argument("--allow-test", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.folder, args.allow_preview, args.allow_test)))

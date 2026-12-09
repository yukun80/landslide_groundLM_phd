"""领域评测入口；支持常规全量评测以及多源 RAG 缓存优先评测。"""

import argparse, json, hashlib
from pathlib import Path
from xiaomi_lens.domain_evaluation import evaluate, evaluate_prediction_cache
from xiaomi_lens.train.data.domain import DEST, ROOT, jsonlines

p = argparse.ArgumentParser()
p.add_argument("--checkpoint")
p.add_argument("--dataset-dir", type=Path, default=DEST)
p.add_argument("--split", choices=["val", "test"], default="val")
p.add_argument("--rgb-only", action="store_true")
p.add_argument("--output", required=True)
p.add_argument("--lock", default="outputs/final-models-locked.json")
p.add_argument("--rag-cache", type=Path, help="多源 RAG 预测缓存 JSONL 路径（纯读缓存算分，不启动模型）")
p.add_argument("--benchmark", type=Path, help="校准后的试点 Benchmark JSON 路径")
a = p.parse_args()

if a.rag_cache:
    if not a.benchmark:
        raise ValueError("使用 --rag-cache 时必须同时指定 --benchmark")
    bench = json.loads(a.benchmark.read_text(encoding="utf-8"))
    samples = bench["samples"] if isinstance(bench, dict) and "samples" in bench else bench
    preds = jsonlines(a.rag_cache)
    summary = evaluate_prediction_cache(samples, preds, Path(a.output))
    print(
        json.dumps(
            {
                "n_total": summary["n_total"],
                "regular_mIoU": summary["segmentation"]["regular"]["mIoU"]["mean"],
                "hidden_mIoU": summary["segmentation"]["hidden_conflict"]["mIoU"]["mean"],
                "fact_f1": summary["reasoning"]["fact_f1"]["mean"],
                "abstention_f1": summary["reasoning"]["abstention"]["f1"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    raise SystemExit(0)

from xiaomi_lens.domain_runtime import load, seed_all

dataset_dir = a.dataset_dir.resolve()
if (dataset_dir / "build.json").exists():
    summary_path = dataset_dir / "summary.json"
    if not summary_path.exists() or not json.loads(summary_path.read_text()).get("complete", False):
        raise ValueError("全量数据尚未完成文字与检查，禁止用于评估")
if a.split == "test" and not (ROOT / a.lock).exists():
    raise RuntimeError("先完成正式训练并锁定最终模型，不能提前查看最终评估")
if a.split == "test":
    lock = json.loads((ROOT / a.lock).read_text())
    if (
        hashlib.sha256((dataset_dir / "test.jsonl").read_bytes()).hexdigest()
        != lock["test_sha256"]
    ):
        raise RuntimeError("test split changed")
    if a.checkpoint:
        h = hashlib.sha256()
        with open(a.checkpoint, "rb") as f:
            for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(b)
        expected = lock["models"]["rgb" if a.rgb_only else "multiview"]["sha256"]
        if h.hexdigest() != expected:
            raise RuntimeError("模型与锁定记录不一致")
seed_all()
m, processor = load(a.checkpoint)
evaluate(m, processor, jsonlines(dataset_dir / f"{a.split}.jsonl"), a.output, a.rgb_only)

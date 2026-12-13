"""独立、仅本机的读图服务。用各自的视觉与语言权重，不运行分割头。"""

import argparse
import base64
import io
import threading
import time
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration


def serve(weights: Path, kind: str, port: int):
    if not torch.cuda.is_available():
        raise RuntimeError("无法使用显卡")
    processor = AutoProcessor.from_pretrained(weights, local_files_only=True)
    model, report = Qwen3_5ForConditionalGeneration.from_pretrained(
        weights,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    # 两份权重的词表和分词器不同。只允许略去与图文生成无关的附加头。
    unused = report.get("unexpected_keys", [])
    if (
        report.get("missing_keys")
        or report.get("mismatched_keys")
        or any(not k.startswith(("mask_decoder.", "mtp.")) for k in unused)
    ):
        raise RuntimeError(f"图文权重不完整 {report}")
    model.eval()
    app = FastAPI()
    lock = threading.Lock()

    @app.get("/health")
    @app.get("/v1/models")
    def status():
        return {"kind": kind, "model": weights.name, "data": [{"id": weights.name}]}

    @torch.inference_mode()
    def generate(prompt: str, images: list[str]):
        if len(images) > 4 or len(prompt) > 100000:
            raise HTTPException(422, "图片或提示词超限")
        rgb = []
        for data in images:
            with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as im:
                copy = im.convert("RGB")
                copy.thumbnail((1024, 1024))
                rgb.append(copy)
        content = [{"type": "image", "image": v} for v in rgb]
        content.append({"type": "text", "text": prompt})
        query = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = processor(
            text=[query],
            images=rgb or None,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to("cuda:0")
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        result = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=650,
            use_cache=True,
            repetition_penalty=1.05,
        )
        tokens = result[0, inputs.input_ids.shape[1] :]
        answer = processor.decode(tokens, skip_special_tokens=True).strip()
        print(
            f"{kind} images={len(rgb)} tokens={len(tokens)} seconds={time.monotonic() - start:.2f} peak_MiB={torch.cuda.max_memory_allocated() // 1048576}",
            flush=True,
        )
        return answer

    @app.post("/vision")
    def xiaomi(body: dict):
        if kind != "XIAOMI":
            raise HTTPException(404)
        with lock:
            return {
                "text": generate(
                    body["prompt"],
                    [body["image_base64"], *body.get("additional_images", [])],
                )
            }

    @app.post("/v1/chat/completions")
    def qwen(body: dict):
        if kind != "QWEN":
            raise HTTPException(404)
        parts = body["messages"][0]["content"]
        images = [
            p["image_url"]["url"].split(",", 1)[1]
            for p in parts
            if p["type"] == "image_url"
        ]
        with lock:
            answer = generate(parts[0]["text"], images)
        return {"choices": [{"message": {"content": answer}}]}

    uvicorn.run(app, host="127.0.0.1", port=port, access_log=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["QWEN", "XIAOMI"])
    parser.add_argument("weights", type=Path)
    parser.add_argument("port", type=int)
    args = parser.parse_args()
    serve(args.weights, args.kind, args.port)

import sys

import httpx
import uvicorn
from fastapi import FastAPI, Request

from backend.core.model_requests import simulate

app = FastAPI()


@app.get("/health")
def health() -> dict:
    return {"simulation": True}


@app.post("/vision")
@app.post("/v1/chat/completions")
@app.post("/segment")
async def respond(request: Request) -> dict:
    kind = {"/segment": "segment", "/vision": "xiaomi", "/v1/chat/completions": "qwen"}[
        request.url.path
    ]
    payload = simulate(
        httpx.Request(
            "POST", "http://simulation.invalid/" + kind, json=await request.json()
        )
    ).json()
    payload["studio_mock"] = True
    return payload


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]))

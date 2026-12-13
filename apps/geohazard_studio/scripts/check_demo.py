"""在独立测试工作区登记、检查并导出固定示例。"""

from fastapi.testclient import TestClient

from backend import db
from backend.core.benchmark_exporter import export_package
from backend.core.quality_triage import eligible
from backend.main import app
from backend.settings import WORK, profile, write_json


def check():
    if not profile:
        raise ValueError("请先设置独立的 STUDIO_TEST_PROFILE，禁止向正式库导入示例")
    with TestClient(app) as client:
        result = (
            client.post("/api/datasets/import", json={"source": "demo"})
            .raise_for_status()
            .json()
        )
        ids = result["ids"]
        if len(set(ids)) != 12 or len(ids) != 12:
            raise ValueError("首轮示例应为 12 张不同原图，请检查三个来源目录")
        ready = []
        for sid in ids:
            s = db.get(sid)
            if not eligible(s) or s.review.status == "Rejected":
                print(s.key, "待人工检查，跳过")
                continue
            path = f"/api/samples/{sid}"
            for action in ("/gis", "/som"):
                client.get(path + action).raise_for_status()
            if not s.review.answers:
                client.post(path + "/draft?provider=local").raise_for_status()
            ready.append(db.get(sid))
        package = export_package(ready, "preview")
        print("测试预览包", WORK / "exports" / (package["id"] + ".zip"))
        write_json(WORK / "logs/demo-samples.json", result)
        print(f"测试工作区 {profile} · 示例 {len(ids)} · 预览 {len(ready)}")


if __name__ == "__main__":
    check()

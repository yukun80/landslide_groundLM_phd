from fastapi.testclient import TestClient

from backend.main import app

with TestClient(app) as c:
    r = c.post("/api/datasets/import", json={})
    print(r.text)
    assert r.status_code == 200
    ids = r.json()["ids"]
    assert len(ids) == 12
    for s in c.get("/api/samples").json()["items"]:
        if s["id"] not in ids:
            continue
        path = "/api/samples/" + s["id"]
        for action in ["/gis", "/som", "/draft"]:
            r = c.post(path + action) if action == "/draft" else c.get(path + action)
            print(
                s["key"],
                action,
                r.status_code,
                len(r.content),
                r.text[:300] if r.status_code != 200 else "",
            )
            assert r.status_code == 200
    print(c.get("/api/knowledge").json()["audit"])
    r = c.post("/api/export")
    print(r.status_code, r.text[:500])
    assert r.status_code == 200

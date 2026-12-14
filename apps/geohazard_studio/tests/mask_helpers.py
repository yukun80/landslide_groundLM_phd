"""只在隔离测试区模拟逐张选择保留。"""


def confirm_pool():
    from backend import db
    from backend.core.mask_refinement import Decision, confirm
    from backend.settings import profile

    assert profile
    for s in db.records():
        if db.mask_state(s) not in ("confirmed", "blocked"):
            confirm(
                s,
                Decision(
                    reviewer="隔离测试",
                    version=s.version,
                    revision=s.revision,
                    key=s.refinement.get("key", ""),
                ),
            )


def confirm_browser(client):
    assert client.get("/api/settings").json()["test_profile"]
    for s in client.get("/api/samples?mask_filter=pending&page_size=100").json()[
        "items"
    ]:
        client.post(
            "/api/samples/" + s["id"] + "/confirm-mask",
            json={
                "version": s["version"],
                "revision": s["revision"],
                "reviewer": "自动化测试",
            },
        ).raise_for_status()

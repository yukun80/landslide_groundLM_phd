import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime

from backend.schemas import SampleRecord
from backend.settings import WORK

DB = WORK / "database/studio.sqlite"


def init() -> None:
    with closing(sqlite3.connect(DB)) as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS samples(id TEXT PRIMARY KEY,record TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS audit(id TEXT, time TEXT, action TEXT, detail TEXT);
        CREATE INDEX IF NOT EXISTS audit_sample ON audit(id);
        """)


def get(sample_id: str) -> SampleRecord:
    with closing(sqlite3.connect(DB)) as con:
        row = con.execute(
            "SELECT record FROM samples WHERE id=?", (sample_id,)
        ).fetchone()
    if not row:
        raise ValueError("样本不存在")
    return SampleRecord.model_validate_json(row[0])


def records() -> list[SampleRecord]:
    with closing(sqlite3.connect(DB)) as con:
        return [
            SampleRecord.model_validate_json(row[0])
            for row in con.execute("SELECT record FROM samples ORDER BY rowid")
        ]


def save(sample: SampleRecord, action: str, detail: dict) -> bool:
    with closing(sqlite3.connect(DB)) as con, con:
        if action == "import":
            if not con.execute(
                "INSERT OR IGNORE INTO samples VALUES (?,?)",
                (sample.id, sample.model_dump_json()),
            ).rowcount:
                return False
        else:
            expected = sample.revision - 1 if action == "mask" else sample.revision
            if not con.execute(
                "UPDATE samples SET record=? WHERE id=? AND json_extract(record,'$.revision')=?",
                (sample.model_dump_json(), sample.id, expected),
            ).rowcount:
                raise ValueError("标注已更新，请刷新")
        con.execute(
            "INSERT INTO audit VALUES (?,?,?,?)",
            (
                sample.id,
                datetime.now(UTC).isoformat(),
                action,
                json.dumps(detail, ensure_ascii=False),
            ),
        )
    return True


def audit(sample_id: str) -> list[dict]:
    with closing(sqlite3.connect(DB)) as con:
        return [
            {"at": t, "action": a, "detail": json.loads(d)}
            for t, a, d in con.execute(
                "SELECT time,action,detail FROM audit WHERE id=? ORDER BY rowid",
                (sample_id,),
            )
        ]

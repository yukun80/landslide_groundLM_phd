import json
import shutil
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

from backend.core import quality_triage as qc
from backend.core.instance_engine import apply_edit, initial, snapshot, targets
from backend.core.mask_quality import prioritize
from backend.schemas import Edit, SampleRecord, SourceDeclaration
from backend.settings import WORK

DB = WORK / "database/studio.sqlite"


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    con = sqlite3.connect(DB, timeout=15)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout=15000")
    try:
        with con:
            yield con
    finally:
        con.close()


def init() -> None:
    with connect() as con:
        version = con.execute("PRAGMA user_version").fetchone()[0]
        if version > 3:
            raise ValueError("此工作区由更高版本创建")
        legacy = (
            not version
            and con.execute(
                "select 1 from sqlite_master where name='samples'"
            ).fetchone()
        )
        if legacy or version in (1, 2):
            base = (
                WORK
                / "backups"
                / datetime.now(UTC).strftime("before-v3-%Y%m%d-%H%M%S-%f")
            )
            base.mkdir(parents=True)
            backup = sqlite3.connect(base / DB.name)
            try:
                con.backup(backup)
            finally:
                backup.close()
            for name in ("annotations", "knowledge"):
                shutil.copytree(WORK / name, base / name)
        con.execute("PRAGMA journal_mode=WAL")
        con.executescript("""
        CREATE TABLE IF NOT EXISTS samples(id TEXT PRIMARY KEY,record TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS audit(id TEXT, time TEXT, action TEXT, detail TEXT);
        CREATE INDEX IF NOT EXISTS audit_sample ON audit(id);
        CREATE TABLE IF NOT EXISTS revisions(sid TEXT,rev INTEGER,snapshot TEXT,PRIMARY KEY(sid,rev));
        CREATE TABLE IF NOT EXISTS catalog(
          id TEXT PRIMARY KEY,source TEXT,split TEXT,key TEXT,status TEXT,area REAL,hard INTEGER,warning INTEGER,
          priority INTEGER,mods TEXT,geo INTEGER,multi INTEGER,stale INTEGER,summary TEXT,signature TEXT);
        CREATE INDEX IF NOT EXISTS catalog_risk ON catalog(priority,id);
        CREATE INDEX IF NOT EXISTS catalog_filter ON catalog(source,status,priority,id);
        CREATE TABLE IF NOT EXISTS batch_jobs(id TEXT PRIMARY KEY,recipe TEXT,state TEXT,created TEXT,spent INTEGER DEFAULT 0,note TEXT DEFAULT '');
        CREATE TABLE IF NOT EXISTS batch_job_items(job TEXT,seq INTEGER,input TEXT,sid TEXT,stage INTEGER DEFAULT 0,
          error TEXT DEFAULT '',seconds REAL DEFAULT 0,PRIMARY KEY(job,seq));
        CREATE INDEX IF NOT EXISTS queue ON batch_job_items(job,stage,seq);
        CREATE INDEX IF NOT EXISTS membership ON batch_job_items(job,sid);
        CREATE TABLE IF NOT EXISTS stage_times(job TEXT,stage INTEGER,elapsed REAL DEFAULT 0,PRIMARY KEY(job,stage));
        CREATE TABLE IF NOT EXISTS calls(key TEXT PRIMARY KEY, job TEXT,state TEXT,created TEXT);
        CREATE TABLE IF NOT EXISTS declarations(source TEXT,split TEXT,prefix TEXT,record TEXT,PRIMARY KEY(source,split,prefix));
        CREATE TABLE IF NOT EXISTS sources(id TEXT PRIMARY KEY, name TEXT UNIQUE, record TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS releases(id TEXT PRIMARY KEY,job TEXT,manifest_hash TEXT);
        """)
        if not version:
            con.execute("BEGIN IMMEDIATE")
            if not con.execute("PRAGMA user_version").fetchone()[0]:
                for row in con.execute("SELECT record FROM samples"):
                    s = SampleRecord.model_validate_json(row[0])
                    original = initial(s)
                    con.execute(
                        "UPDATE samples SET record=? WHERE id=?",
                        (s.model_dump_json(), s.id),
                    )
                    history_init(con, s, original)
                    index(con, s)
        if version < 3:
            if not con.in_transaction:
                con.execute("BEGIN IMMEDIATE")
            for row in con.execute("select record from samples"):
                s = SampleRecord.model_validate_json(row[0])
                s.hazard_types = targets(s)
                s.hazard_revision = s.revision
                con.execute(
                    "update samples set record=? where id=?",
                    (s.model_dump_json(), s.id),
                )
                index(con, s)
            con.execute("PRAGMA user_version=3")


def history_init(con: sqlite3.Connection, s: SampleRecord, original: str) -> None:
    con.execute("INSERT INTO revisions VALUES(?,?,?)", (s.id, -1, original))
    if s.revision:
        con.execute("INSERT INTO revisions VALUES(?,?,?)", (s.id, 0, original))
    con.execute("INSERT INTO revisions VALUES(?,?,?)", (s.id, s.revision, snapshot(s)))


def index(con: sqlite3.Connection, s: SampleRecord) -> None:
    summary = s.model_dump(
        include={
            "id",
            "key",
            "source",
            "split",
            "width",
            "height",
            "crs",
            "fraction",
            "warnings",
            "revision",
            "available_modalities",
            "needs_review_priority",
            "mask_quality_score",
            "quality_flags",
            "replaced_from_raw",
            "text_warning",
            "version",
            "hazard_type",
            "hazard_types",
            "triage_status",
            "quality_checked",
            "quality_metrics",
            "quality_reason",
            "image_flags",
            "source_id",
            "prompt_components",
            "prompt_template_id",
            "prompt_template_version",
        }
    )
    summary["prompts"] = {
        code: state.get("prompt_components", {})
        for code, state in s.hazard_states.items()
        if code in s.hazard_types
    }
    summary["prompts"][s.hazard_type] = s.prompt_components
    others = [
        s.hazard_states.get(code, {})
        for code in s.hazard_types
        if code != s.hazard_type
    ]
    pending = any(
        state.get("review", {}).get("status") not in ("Approved", "Abstain")
        for state in others
    )
    status = (
        "Edit"
        if pending and s.review.status in ("Approved", "Abstain")
        else s.review.status
    )
    summary["review"] = {"status": status, "hard": s.review.hard}
    summary["stale"] = any(d.stale for d in s.derived.values()) or any(
        ref["stale"] for state in others for ref in state.get("derived", {}).values()
    )
    sig = s.model_dump(
        include={
            "id",
            "source",
            "split",
            "key",
            "phash",
            "dhash",
            "image_sha256",
            "optical_sha256",
            "footprint",
            "window",
            "declaration",
        }
    )
    sig["path"] = s.paths.get("RGB")
    con.execute(
        "INSERT OR REPLACE INTO catalog VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            s.id,
            s.source,
            s.split,
            s.key,
            status,
            s.fraction,
            s.review.hard,
            bool(s.warnings or s.quality_flags),
            s.needs_review_priority,
            "," + ",".join(s.available_modalities) + ",",
            bool(s.crs),
            bool(set(s.available_modalities) - {"RGB", "Before"}),
            summary["stale"],
            json.dumps(summary, ensure_ascii=False),
            json.dumps(sig, ensure_ascii=False),
        ),
    )


def get(sample_id: str) -> SampleRecord:
    with connect() as con:
        row = con.execute(
            "SELECT record FROM samples WHERE id=?", (sample_id,)
        ).fetchone()
    if not row:
        raise ValueError("样本不存在")
    return SampleRecord.model_validate_json(row[0])


def records(job: str = "") -> list[SampleRecord]:
    with connect() as con:
        query = "SELECT record FROM samples"
        if job:
            query += " WHERE id IN (SELECT sid FROM batch_job_items WHERE job=?)"
        return [
            SampleRecord.model_validate_json(row[0])
            for row in con.execute(query + " ORDER BY rowid", (job,) if job else ())
        ]


def save(sample: SampleRecord, action: str, detail: dict) -> bool:
    s = sample
    if action == "import":
        if not s.mask_revision_hash:
            original = initial(s)
        else:
            original = snapshot(s)
        qc.inspect(s)
    prioritize(s)
    with connect() as con:
        con.execute("BEGIN IMMEDIATE")
        if action == "import":
            if not s.footprint:
                row = con.execute(
                    "select record from declarations where source=? and split=? and substr(?,1,length(prefix))=prefix order by length(prefix) desc limit 1",
                    (s.source, s.split, s.key),
                ).fetchone()
                if row:
                    s.declaration = SourceDeclaration.model_validate_json(row[0])
            if not con.execute(
                "INSERT OR IGNORE INTO samples VALUES (?,?)",
                (s.id, s.model_dump_json()),
            ).rowcount:
                return False
            history_init(con, s, original)
        else:
            updated = s.model_copy(update={"version": s.version + 1})
            if not con.execute(
                "UPDATE samples SET record=? WHERE id=? AND json_extract(record,'$.version')=?",
                (updated.model_dump_json(), s.id, s.version),
            ).rowcount:
                raise ValueError("记录已更新，旧结果未写入，请刷新")
            s.version += 1
            if action == "mask":
                con.execute(
                    "INSERT INTO revisions VALUES(?,?,?)",
                    (s.id, s.revision, snapshot(s)),
                )
        index(con, s)
        con.execute(
            "INSERT INTO audit VALUES (?,?,?,?)",
            (
                s.id,
                datetime.now(UTC).isoformat(),
                action,
                json.dumps(
                    {"hazard_type": s.hazard_type, **detail}, ensure_ascii=False
                ),
            ),
        )
    return True


def edit(s: SampleRecord, change: Edit) -> SampleRecord:
    state = None
    if change.action in ("undo", "redo", "restore"):
        stack = {"undo": s.undo, "redo": s.redo, "restore": [-1]}[change.action]
        if not stack:
            raise ValueError("无可用历史版本")
        with connect() as con:
            state = json.loads(
                con.execute(
                    "select snapshot from revisions where sid=? and rev=?",
                    (s.id, stack[-1]),
                ).fetchone()[0]
            )
    before = s.mask_revision_hash
    apply_edit(s, change, state)
    save(
        s,
        "mask",
        {
            "action": change.action,
            "instance_id": change.instance_id,
            "revision": s.revision,
            "editor": change.editor,
            "previous_hash": before,
            "mask_revision_hash": s.mask_revision_hash,
            "replaced_from_raw": s.replaced_from_raw,
        },
    )
    return s


def audit(sample_id: str) -> list[dict]:
    with connect() as con:
        return [
            {"at": t, "action": a, "detail": json.loads(d)}
            for t, a, d in con.execute(
                "SELECT time,action,detail FROM audit WHERE id=? ORDER BY rowid",
                (sample_id,),
            )
        ]


def page(
    page: int,
    page_size: int,
    source: str = "",
    status: str = "",
    layer: str = "",
    area: str = "",
    quality: str = "",
    q: str = "",
    sort: str = "risk",
    job: str = "",
    split: str = "",
    triage: str = "",
    hazard: str = "",
    old_template: bool = False,
) -> dict:
    clauses = []
    params = []
    for column, value in (("source", source), ("status", status), ("split", split)):
        if value:
            clauses.append(column + "=?")
            params.append(value)
    if triage:
        clauses.append("json_extract(summary,'$.triage_status')=?")
        params.append(triage)
    if hazard:
        clauses.append(
            "exists(select 1 from json_each(summary,'$.hazard_types') where value=?)"
        )
        params.append(hazard)
    if old_template:
        clauses.append("outdated(summary)")
    if layer:
        clauses.append("instr(mods,?)>0")
        params.append("," + layer + ",")
    if q:
        clauses.append("instr(lower(key),lower(?))>0")
        params.append(q.replace("积石山", "jishishan").replace("芦山", "lushan"))
    if job:
        clauses.append("id IN (select sid from batch_job_items where job=?)")
        params.append(job)
    if area:
        clauses.append(
            {"0": "area=0", "1": "area>0 AND area<0.05", "2": "area>=0.05"}[area]
        )
    if quality:
        clauses.append(
            {
                "hard": "hard=1",
                "warning": "warning=1",
                "stale": "stale=1",
                "risk": "priority<4",
                "pending": "status NOT IN ('Approved','Abstain','Rejected') AND json_extract(summary,'$.triage_status') NOT IN ('excluded_invalid','quarantined')",
            }[quality]
        )
    where = " FROM catalog" + (" WHERE " + " AND ".join(clauses) if clauses else "")
    order = "priority,id" if sort == "risk" else "rowid"
    with connect() as con:
        if old_template:
            from backend.core.prompt_templates import outdated_filter

            con.create_function("outdated", 1, outdated_filter())
        con.execute("begin")
        counts = dict(
            con.execute(
                """SELECT count(*) total,count(*) FILTER (WHERE status IN ('Approved','Abstain')) passed,
           count(*) FILTER (WHERE status IN ('Pending','Edit')) pending,coalesce(sum(hard),0) hard,coalesce(sum(geo),0) geo,coalesce(sum(multi),0) multi"""
                + where,
                params,
            ).fetchone()
        )
        sources = dict(
            con.execute("select source,count(*) from catalog group by source")
        )
        items = [
            json.loads(row[0])
            for row in con.execute(
                "SELECT summary" + where + " ORDER BY " + order + " LIMIT ? OFFSET ?",
                (*params, page_size, (page - 1) * page_size),
            )
        ]
    return {
        "page": page,
        "page_size": page_size,
        "items": items,
        "counts": counts,
        "sources": sources,
        "total": counts["total"],
    }


def check_quality(s: SampleRecord) -> None:
    if s.quality_checked or not s.mask_revision_hash:
        return
    try:
        qc.inspect(s)
    except (ValueError, OSError, RuntimeError) as exc:
        s.image_flags = ["corrupted"]
        s.quality_flags = list(dict.fromkeys([*s.quality_flags, "corrupted"]))
        s.warnings.append(str(exc)[:200])
        s.quality_checked = True
        s.quality_metrics = {"readable": False}
        s.triage_status = "quarantined"
    save(s, "quality_check", {"flags": s.image_flags})


def decide_many(decision: qc.Decision) -> dict:
    samples = [get(i) for i in dict.fromkeys(decision.ids)]
    for s in samples:
        if not s.quality_checked:
            qc.inspect(s)
    with connect() as con:
        con.execute("begin immediate")
        for s in samples:
            before = s.triage_status
            qc.decide(s, decision)
            s.version += 1
            if not con.execute(
                "update samples set record=? where id=? and json_extract(record,'$.version')=?",
                (s.model_dump_json(), s.id, s.version - 1),
            ).rowcount:
                raise ValueError("样本已变化，请刷新隔离区")
            index(con, s)
            con.execute(
                "insert into audit values(?,?,?,?)",
                (
                    s.id,
                    datetime.now(UTC).isoformat(),
                    "triage",
                    json.dumps(
                        {
                            "previous": before,
                            "status": s.triage_status,
                            "reviewer": decision.reviewer,
                            "reason": s.quality_reason,
                        },
                        ensure_ascii=False,
                    ),
                ),
            )
    return {"count": len(samples), "status": decision.status}

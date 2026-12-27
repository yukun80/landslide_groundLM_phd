import json
import shutil
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

from backend.core import numbering
from backend.core import quality_triage as qc
from backend.core.instance_engine import (
    apply_edit,
    initial,
    snapshot,
    source_signature,
    targets,
)
from backend.core.mask_quality import prioritize
from backend.schemas import Edit, SampleRecord, SourceDeclaration, operator_name
from backend.settings import WORK, profile

DB = WORK / "database/studio.sqlite"


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    con = sqlite3.connect(DB, timeout=15)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout=15000")
    if profile:
        con.execute("PRAGMA synchronous=NORMAL")
    try:
        with con:
            yield con
    finally:
        con.close()


def init() -> None:
    with connect() as con:
        version = con.execute("PRAGMA user_version").fetchone()[0]
        if version > 7:
            raise ValueError("此工作区由更高版本创建")
        legacy = (
            not version
            and con.execute(
                "select 1 from sqlite_master where name='samples'"
            ).fetchone()
        )
        if legacy or version in (1, 2, 3, 4, 5):
            base = (
                WORK
                / "backups"
                / datetime.now(UTC).strftime(
                    "before-v6-%Y%m%d-%H%M%S-%f"
                    if version == 5
                    else "before-v5-%Y%m%d-%H%M%S-%f"
                )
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
        CREATE TABLE IF NOT EXISTS source_assignments(
            path TEXT PRIMARY KEY, source_id TEXT NOT NULL, split TEXT NOT NULL,
            history TEXT NOT NULL, fresh INTEGER NOT NULL);
        CREATE INDEX IF NOT EXISTS catalog_rgb ON catalog(json_extract(signature,'$.path'));
        CREATE TABLE IF NOT EXISTS releases(id TEXT PRIMARY KEY,job TEXT,manifest_hash TEXT);
        """)
        if version < 4:
            con.execute("BEGIN IMMEDIATE")
            con.execute("""CREATE TABLE IF NOT EXISTS cohort_plans(
                id TEXT PRIMARY KEY,name TEXT UNIQUE NOT NULL,created TEXT,recipe TEXT,preview TEXT)""")
            con.execute("""CREATE TABLE IF NOT EXISTS cohort_members(
                cohort_id TEXT,sid TEXT,ordinal INTEGER,source TEXT,split TEXT,
                PRIMARY KEY(cohort_id,sid), UNIQUE(cohort_id,ordinal))""")
            con.execute(
                "CREATE INDEX IF NOT EXISTS member_lookup ON cohort_members(sid,cohort_id)"
            )
            con.execute("""CREATE TABLE IF NOT EXISTS silver_lineage(
                unit_id TEXT, test_only INTEGER, release_id TEXT, job TEXT, issued TEXT,
                snapshot TEXT, checksum TEXT, PRIMARY KEY(unit_id,test_only))""")
            if not any(
                row[1] == "outcome"
                for row in con.execute("pragma table_info(batch_job_items)")
            ):
                con.execute(
                    "ALTER TABLE batch_job_items ADD COLUMN outcome TEXT DEFAULT ''"
                )
        if not version and not con.execute("PRAGMA user_version").fetchone()[0]:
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
        if version == 3:
            for row in con.execute("select record from samples"):
                index(con, SampleRecord.model_validate_json(row[0]))
        if version < 4:
            from backend.core.lineage import migrate_releases

            migrate_releases(con)
        if version < 5:
            if not con.in_transaction:
                con.execute("BEGIN IMMEDIATE")
            # 旧表的全局名称唯一约束无法直接移除，保留成员引用和原有顺序。
            if not any(
                col["name"] == "deleted_at"
                for col in con.execute("pragma table_info(cohort_plans)")
            ):
                con.execute("""CREATE TABLE cohort_plans_new(
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, created TEXT, recipe TEXT,
                    preview TEXT, deleted_at TEXT, revision INTEGER NOT NULL DEFAULT 0)""")
                con.execute("""INSERT INTO cohort_plans_new(rowid,id,name,created,recipe,preview)
                    SELECT rowid,id,name,created,recipe,preview FROM cohort_plans""")
                con.execute("DROP TABLE cohort_plans")
                con.execute("ALTER TABLE cohort_plans_new RENAME TO cohort_plans")
            con.execute("""CREATE UNIQUE INDEX IF NOT EXISTS active_cohort_name
                ON cohort_plans(name) WHERE deleted_at IS NULL""")
            con.execute("""CREATE TABLE IF NOT EXISTS cohort_events(
                cohort_id TEXT,revision INTEGER,changed TEXT,action TEXT,name TEXT,
                PRIMARY KEY(cohort_id,revision))""")
        if version < 6:
            if not con.in_transaction:
                con.execute("BEGIN IMMEDIATE")
            for row in con.execute(
                "SELECT record FROM samples WHERE id IN (SELECT id FROM catalog WHERE json_extract(summary,'$.mask_state') IS NULL)"
            ):
                index(con, SampleRecord.model_validate_json(row[0]))
        if version < 7:
            if not con.in_transaction:
                con.execute("BEGIN IMMEDIATE")
            con.execute("PRAGMA user_version=7")


def active_cohort(con: sqlite3.Connection, cohort_id: str) -> sqlite3.Row:
    row = con.execute("SELECT * FROM cohort_plans WHERE id=?", (cohort_id,)).fetchone()
    if not row:
        raise ValueError("工作集不存在，请重新选择")
    if row["deleted_at"]:
        raise ValueError("工作集已移入回收站，请先恢复或重新选择")
    return row


def history_init(con: sqlite3.Connection, s: SampleRecord, original: str) -> None:
    con.execute("INSERT INTO revisions VALUES(?,?,?)", (s.id, -1, original))
    if s.revision:
        con.execute("INSERT INTO revisions VALUES(?,?,?)", (s.id, 0, original))
    con.execute("INSERT INTO revisions VALUES(?,?,?)", (s.id, s.revision, snapshot(s)))


def is_complete(s: SampleRecord, code: str, reviewed: bool = False) -> bool:
    if code == s.hazard_type:
        review = s.review
        data = s.derived
        ref = s.mask_revision_hash
        revision = s.basis_revision
        verified = s.reviewed_hash
        warning = s.text_warning
        schema_ver = s.text_schema_version
    else:
        from backend.schemas import Derived, Review

        state = s.hazard_states.get(code)
        if not state:
            return False
        data = {k: Derived.model_validate(v) for k, v in state["derived"].items()}
        review = Review.model_validate(state["review"])
        ref = state["mask_revision_hash"]
        revision = state.get("hazard_revision")
        verified = state["reviewed_hash"]
        warning = state.get("text_warning")
        schema_ver = str(state.get("text_schema_version") or "")
    required_tasks = ("T1", "T2", "T4", "T5") if schema_ver else tuple(f"T{i}" for i in range(1, 6))
    if (
        warning
        or not ref
        or review.status == "Rejected"
        or not all(review.answers.get(k, "").strip() for k in required_tasks)
    ):
        return False
    if (reviewed or review.status in ("Approved", "Abstain")) and (
        verified != ref or review.status not in ("Approved", "Abstain")
    ):
        return False
    return all(
        k in data
        and not data[k].stale
        and data[k].based_on_mask_hash == ref
        and data[k].revision == revision
        for k in ("atomic_facts", "som_preview", "annotations")
    )


def draft_state(data):
    active = single_state(data)
    if not data.get("hazard_states"):
        return active
    states = {
        active,
        *(
            single_state(data["hazard_states"].get(code, {}))
            for code in data.get("hazard_types", [])
            if code != data.get("hazard_type")
        ),
    }
    return next(
        key
        for key in (
            "suggested",
            "stale",
            "disputed",
            "empty",
            "manual",
            "template",
            "ready",
            "verified",
        )
        if key in states
    )


def single_state(data):
    review = data.get("review", {})
    result = data.get("assessment", {})
    if result.get("proposal"):
        return "suggested"
    if any(
        data.get("derived", {}).get(key, {}).get("stale")
        for key in ("annotations", "atomic_facts", "som_preview")
    ):
        return "stale"
    if review.get("status") in ("Approved", "Abstain"):
        return "verified"
    if data.get("manual_text"):
        return "manual"
    if result.get("differences"):
        return "disputed"
    if not review.get("answers"):
        return "empty"
    return "template" if data.get("text_pipeline_mode") == "template" else "ready"


def mask_state(s: SampleRecord) -> str:
    if s.triage_status in qc.BLOCKED or s.review.status == "Rejected":
        return "blocked"
    if (
        s.mask_confirmation.get("revision") == s.revision
        or s.triage_status in ("valid_negative", "abstain_quality")
        or all(is_complete(s, c, True) for c in targets(s))
    ):
        return "confirmed"
    if s.refinement:
        return s.refinement["risk"]
    if qc.pending_mask(s) or s.revision or s.candidate or not s.working_instances:
        return "manual"
    return "new"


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
            "original_missing",
            "phash",
            "quality_metrics",
            "quality_reason",
            "image_flags",
            "historical_review",
            "source_id",
            "prompt_components",
            "prompt_template_id",
            "prompt_template_version",
            "text_schema_version",
        }
    )
    summary["review_queue"] = (
        str(s.gate_report.get("review_queue", ""))
        if isinstance(s.gate_report, dict)
        else ""
    )
    summary["policy_role"] = (
        "cross_domain_eval_only"
        if ("landslide4sense" in s.source.lower() or "gvlm" in s.source.lower())
        else "dev_and_train"
    )
    summary["mask_state"] = mask_state(s)
    summary["drafting"] = draft_state(
        s.model_dump(
            include={
                "hazard_type",
                "hazard_types",
                "hazard_states",
                "review",
                "assessment",
                "manual_text",
                "text_pipeline_mode",
                "derived",
            }
        )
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
    summary["raw_mask_nonempty"] = bool(s.quality_metrics.get("raw_fraction", 0))
    summary["raw_mask_good"] = summary["raw_mask_nonempty"] and not any(
        flag in s.image_flags for flag in ("mask_area", "fragmented", "unmapped_class")
    )
    summary["completed_targets"] = sum(is_complete(s, code) for code in targets(s))
    summary["reviewed_targets"] = sum(is_complete(s, code, True) for code in targets(s))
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
    sig["source_id"] = s.source_id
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


def running(sid: str, con=None, except_job="") -> bool:
    if con is None:
        with connect() as conn:
            return running(sid, conn, except_job=except_job)
    return bool(
        con.execute(
            """select 1 from batch_job_items i join batch_jobs j on j.id=i.job
           where i.sid=? and i.stage<4 and i.error='' and j.state='running' and j.id!=? limit 1""",
            (sid, except_job),
        ).fetchone()
    )


def save(sample: SampleRecord, action: str, detail: dict, *, receipt=None) -> bool:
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
        cleanup = action == "mask" and (
            detail.get("action") == "delete_many" or "candidate_filter" in detail
        )
        confirming = (
            action == "mask_confirm" or action == "mask" and bool(s.mask_confirmation)
        )
        if (
            action in ("observe", "mask_unconfirm") or cleanup or confirming
        ) and running(s.id, con, detail.get("job", "") if confirming else ""):
            raise ValueError("该图正在处理，请稍后重试")
        if cleanup and source_signature(s) != s.source_signature:
            raise ValueError("源文件已变化，请重新核对")
        if action == "import":
            if not s.footprint:
                row = con.execute(
                    """select record from declarations where source=? and split=?
                       and substr(?,1,length(prefix))=prefix order by length(prefix) desc limit 1""",
                    ("id:" + s.source_id if s.source_id else s.source, s.split, s.key),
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
        if action in ("mask", "mask_unconfirm") and not s.mask_confirmation:
            pause_text(con, s.id)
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
        if receipt is not None:
            receipt(con, s)
    return True


def pause_text(con: sqlite3.Connection, sid: str):
    con.execute(
        """UPDATE batch_jobs SET state='paused',note='掩膜已变化，请重新核对后继续'
        WHERE state='running' AND id IN (SELECT job FROM batch_job_items WHERE sid=?)
        AND (json_extract(recipe,'$.assessment_only')=1 OR EXISTS
        (SELECT 1 FROM batch_job_items WHERE job=batch_jobs.id AND stage=3))""",
        (sid,),
    )


def edit(s: SampleRecord, change: Edit) -> SampleRecord:
    if change.version is not None and change.version != s.version:
        raise ValueError("记录已更新，不能覆盖后续编辑")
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

    def masks():
        return {
            s.hazard_type: s.mask_revision_hash,
            **{
                code: row["mask_revision_hash"] for code, row in s.hazard_states.items()
            },
        }

    # 旧样本首次分配新实例时才查本图历史，删除或撤销后不复用已有编号。
    if s.highest_instance_id is None and change.action in ("append", "replace"):
        with connect() as con:
            s.highest_instance_id = con.execute(
                """SELECT coalesce(max(json_extract(i.value,'$.instance_id')),0)
                FROM revisions r, json_each(r.snapshot,'$.instances') i WHERE r.sid=?""",
                (s.id,),
            ).fetchone()[0]
    previous = masks()
    label = (
        numbering.labels(s).get(change.instance_id)
        if change.instance_id is not None
        else None
    )
    count = len(s.working_instances)
    detail = apply_edit(s, change, state)
    latest = masks()
    affected = sorted(
        k for k in previous.keys() | latest.keys() if previous.get(k) != latest.get(k)
    )
    save(
        s,
        "mask",
        {
            "action": change.action,
            "affected_hazards": affected,
            "instance_id": change.instance_id,
            "previous_label": label,
            **detail,
            "before_count": count,
            "after_count": len(s.working_instances),
            "revision": s.revision,
            "editor": operator_name(change.editor),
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


SOURCE_KEY = """case when coalesce(json_extract(summary,'$.source_id'),'')!=''
    then 'id:'||json_extract(summary,'$.source_id') else 'name:'||source end"""


def _selection(
    con,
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
    cohort_id: str = "",
    drafting: str = "",
    mask_filter: str = "",
    source_key: str = "",
    selected_ids: list[str] | None = None,
    all_active: bool = False,
):
    clauses = []
    params = []
    if cohort_id:
        active_cohort(con, cohort_id)
    if source_key:
        clauses.append(SOURCE_KEY + "=?")
        params.append(source_key)
    if selected_ids is not None:
        clauses.append("id in (select value from json_each(?))")
        params.append(json.dumps(selected_ids))
    if all_active:
        clauses.append(
            "json_extract(summary,'$.triage_status') not in ('quarantined','excluded_invalid') and status!='Rejected'"
        )
    for column, value in (("source", source), ("status", status), ("split", split)):
        if value:
            clauses.append(column + "=?")
            params.append(value)
    if cohort_id:
        clauses.append("id IN (select sid from cohort_members where cohort_id=?)")
        params.append(cohort_id)
    in_progress = """id in (select i.sid from batch_job_items i join batch_jobs j on i.job=j.id
         where j.state='running' and json_extract(j.recipe,'$.assessment_only')=1 and i.stage<4 and i.error='')"""
    state = "json_extract(summary,'$.mask_state')"
    if mask_filter == "pending":
        clauses.append(state + " NOT IN ('confirmed','blocked')")
    elif mask_filter == "suggested":
        clauses.append(state + " IN ('high','medium','low')")
    elif mask_filter:
        clauses.append(state + "=?")
        params.append(mask_filter)
    if drafting == "running":
        clauses.append(in_progress)
    elif drafting == "attention":
        clauses.append("not " + in_progress)
        clauses.append(
            "json_extract(summary,'$.review_queue') IN ('high_value_conflict','soft_flagged','gate_failed')"
        )
    elif drafting:
        clauses.append("not " + in_progress)
        clauses.append(
            """coalesce(json_extract(summary,'$.drafting'),(select draft_state(record) from samples s where s.id=catalog.id))=?"""
        )
        params.append(drafting)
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
                "historical": "json_extract(summary,'$.historical_review.id') is not null",
                "hard": "hard=1",
                "warning": "warning=1",
                "stale": "stale=1",
                "risk": "priority<4",
                "pending": "status NOT IN ('Approved','Abstain','Rejected') AND json_extract(summary,'$.triage_status') NOT IN ('excluded_invalid','quarantined')",
            }[quality]
        )
    where = " FROM catalog" + (" WHERE " + " AND ".join(clauses) if clauses else "")
    order = "priority,id" if sort == "risk" else "rowid"
    if sort == "mask":
        order = f"CASE {state} WHEN 'high' THEN 0 WHEN 'failed' THEN 1 WHEN 'manual' THEN 2 WHEN 'medium' THEN 3 WHEN 'low' THEN 4 WHEN 'new' THEN 5 ELSE 6 END,priority,id"
    if old_template:
        from backend.core.prompt_templates import outdated_filter

        con.create_function("outdated", 1, outdated_filter())
    if drafting:
        con.create_function(
            "draft_state", 1, lambda record: draft_state(json.loads(record))
        )
    return where, params, order, in_progress


def mask_order(con, **filters):
    where, params, order, _ = _selection(con, **filters)
    return [
        tuple(r)
        for r in con.execute(
            "select id,json_extract(summary,'$.mask_state')"
            + where
            + " order by "
            + order,
            params,
        )
    ]


def selected_rows(con, **filters):
    where, params, order, _ = _selection(con, **filters)
    return con.execute("SELECT id,summary" + where + " order by " + order, params)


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
    cohort_id: str = "",
    drafting: str = "",
    mask_filter: str = "",
    source_key: str = "",
) -> dict:
    filters = locals().copy()
    filters.pop("page")
    filters.pop("page_size")
    with connect() as con:
        con.execute("begin")
        where, params, order, in_progress = _selection(con, **filters)
        counts = dict(
            con.execute(
                """SELECT count(*) total,count(*) FILTER (WHERE status IN ('Approved','Abstain')) passed,
           count(*) FILTER (WHERE status IN ('Pending','Edit')) pending,
           count(*) FILTER (WHERE json_extract(summary,'$.drafting') IN ('ready','disputed','manual','verified')) ready,
           count(*) FILTER (WHERE json_extract(summary,'$.review_queue') IN ('high_value_conflict','soft_flagged','gate_failed')) attention,
           count(*) FILTER (WHERE json_extract(summary,'$.drafting')='manual') manual_edited,
           count(*) FILTER (WHERE json_extract(summary,'$.mask_state')='confirmed') mask_confirmed,
           coalesce(sum(hard),0) hard,coalesce(sum(geo),0) geo,coalesce(sum(multi),0) multi"""
                + where,
                params,
            ).fetchone()
        )
        sources = dict(
            con.execute(
                "select source,count(*) from catalog where id in (select sid from cohort_members where cohort_id=?) group by source",
                (cohort_id,),
            )
            if cohort_id
            else con.execute("select source,count(*) from catalog group by source")
        )
        groups = [
            dict(row)
            for row in con.execute(
                "select "
                + SOURCE_KEY
                + " as key, coalesce((select name from sources where sources.id=json_extract(summary,'$.source_id')),source) as name,count(*) total from catalog"
                + (
                    " where id in (select sid from cohort_members where cohort_id=?)"
                    if cohort_id
                    else ""
                )
                + " group by 1 order by name,1",
                (cohort_id,) if cohort_id else (),
            )
        ]
        items = []
        for summary, running in con.execute(
            "select summary,"
            + in_progress
            + where
            + " order by "
            + order
            + " limit ? offset ?",
            (*params, page_size, (page - 1) * page_size),
        ):
            entry = json.loads(summary)
            if running:
                entry["drafting"] = "running"
            elif "drafting" not in entry:
                old = con.execute(
                    "select record from samples where id=?", (entry["id"],)
                ).fetchone()
                if old:
                    entry["drafting"] = draft_state(json.loads(old[0]))
            items.append(entry)
    return {
        "page": page,
        "page_size": page_size,
        "items": items,
        "counts": counts,
        "sources": sources,
        "source_groups": groups,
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
            if before != s.triage_status:
                pause_text(con, s.id)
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
                            "reviewer": operator_name(decision.reviewer),
                            "reason": s.quality_reason,
                        },
                        ensure_ascii=False,
                    ),
                ),
            )
    return {"count": len(samples), "status": decision.status}

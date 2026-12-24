"""Hypothesis framework — 가설-예측-검증-수정 공통 프레임워크.

모든 A군(학습) 모듈이 공유하는 기반.

원칙:
- 통계(빈도) 기반 선택 금지. 가설 선택은 "구조적 적합성"으로만.
- 가설은 명시적 규칙. 예측 → 검증 → 원인 분석 → 수정 루프로만 진화.
- 완벽한 이력 저장 (컴퓨터의 강점): 모든 가설·예측·검증·수정을 SQLite에 영속화.
- 검증 소스 우선순위: user_correction > self_consistency > prediction_observation.
- 가설 간 모순 자동 감지 (ConsistencyChecker).
"""
import json
import sqlite3
import time
from pathlib import Path


VERDICT_SOURCES = {
    "user_correction": 3,
    "self_consistency": 2,
    "prediction_observation": 1,
}


def verdict_priority(source):
    """검증 소스의 우선순위. 높을수록 강한 신호."""
    return VERDICT_SOURCES.get(source, 0)


KEY_FIELDS = {
    "particle": ("suffix",),
    "emotion_word": ("word",),
    "question_ending": ("ending",),
    "trigger_response": ("trigger",),
    "concept": ("word",),
    "word": ("word",),
    "procedure": ("name",),
    "recurring_topic": ("topic",),
    "value_weight": ("value",),
    "strategy": ("situation", "strategy"),
    "reasoning_strategy": ("query_type", "strategy"),
    "skill": ("name", "situation"),
    "meta_strategy": ("context", "strategy"),
    "goal": ("description",),
    "analogy": ("a", "b", "c", "d"),
    "similarity": ("a", "b"),
    "property_transfer": ("source", "target", "property"),
    "key_sentence": ("sentence",),
    "topic": ("concept",),
    "category": ("concept", "category"),
    "character": ("concept",),
    "command": ("command",),
    "routing_trigger": ("route", "keyword"),
    "answer_strategy": ("answer_type",),
    "copula": ("word",),
    "correction_marker": ("word",),
    "question_type": ("word",),
    "metaphor_mapping": ("source", "target"),
    "personality_trait": ("trait",),
    "physical_property": ("concept", "property"),
    "physical_cause": ("concept", "effect"),
    "spatial_relation": ("relation",),
    "temporal_relation": ("relation",),
    "response_pattern": ("answer_type",),
    "domain_useful": ("domain",),
    "domain_useless": ("domain",),
    "composite_skill": ("name",),
    "value_conflict": ("value_a", "value_b"),
    "action_value": ("action_pattern", "value"),
    "fact_hypothesis": ("subject", "predicate", "object"),
    "causal_hypothesis": ("cause", "effect"),
}


class Hypothesis:
    """명시적 가설. 규칙 하나를 표현한다."""

    def __init__(self, kind, content, hid=None, status="active",
                 created_from=None, created_at=None, updated_at=None):
        self.id = hid
        self.kind = kind
        self.content = content
        self.status = status
        self.created_from = created_from
        self.created_at = created_at or int(time.time())
        self.updated_at = updated_at or self.created_at

    def to_dict(self):
        return {
            "id": self.id,
            "kind": self.kind,
            "content": self.content,
            "status": self.status,
            "created_from": self.created_from,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class HypothesisStore:
    """가설·예측·검증·수정 이력의 SQLite 영속 저장소."""

    def __init__(self, db_path="hypotheses.db"):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS hypotheses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                content TEXT NOT NULL,
                status TEXT DEFAULT 'active',
                created_from TEXT,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                hypothesis_id INTEGER NOT NULL,
                input_data TEXT NOT NULL,
                prediction TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS verdicts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id INTEGER NOT NULL,
                correct INTEGER NOT NULL,
                source TEXT NOT NULL,
                evidence TEXT,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS repairs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                hypothesis_id INTEGER NOT NULL,
                action TEXT NOT NULL,
                before TEXT,
                after TEXT,
                reason TEXT,
                created_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_hyp_kind ON hypotheses(kind);
            CREATE INDEX IF NOT EXISTS idx_hyp_status ON hypotheses(status);
            CREATE INDEX IF NOT EXISTS idx_pred_hyp ON predictions(hypothesis_id);
            CREATE INDEX IF NOT EXISTS idx_verd_pred ON verdicts(prediction_id);
            CREATE INDEX IF NOT EXISTS idx_rep_hyp ON repairs(hypothesis_id);
        """)
        self.conn.commit()

    def add_hypothesis(self, kind, content, created_from=None, status="active"):
        now = int(time.time())
        cur = self.conn.execute(
            """INSERT INTO hypotheses
               (kind, content, status, created_from, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (kind, json.dumps(content, ensure_ascii=False), status,
             json.dumps(created_from, ensure_ascii=False) if created_from else None,
             now, now),
        )
        self.conn.commit()
        return Hypothesis(kind, content, hid=cur.lastrowid, status=status,
                          created_from=created_from, created_at=now, updated_at=now)

    def get_hypothesis(self, hid):
        row = self.conn.execute(
            "SELECT * FROM hypotheses WHERE id = ?", (hid,)
        ).fetchone()
        if not row:
            return None
        return self._row_to_hypothesis(row)

    def find_hypotheses(self, kind=None, status=None):
        q = "SELECT * FROM hypotheses WHERE 1=1"
        params = []
        if kind:
            q += " AND kind = ?"
            params.append(kind)
        if status:
            q += " AND status = ?"
            params.append(status)
        q += " ORDER BY id"
        rows = self.conn.execute(q, params).fetchall()
        return [self._row_to_hypothesis(r) for r in rows]

    def find_matching(self, kind, predicate, status="active"):
        hyps = self.find_hypotheses(kind=kind, status=status)
        return [h for h in hyps if predicate(h.content)]

    def update_status(self, hid, status):
        now = int(time.time())
        self.conn.execute(
            "UPDATE hypotheses SET status = ?, updated_at = ? WHERE id = ?",
            (status, now, hid),
        )
        self.conn.commit()

    def update_content(self, hid, content):
        now = int(time.time())
        self.conn.execute(
            "UPDATE hypotheses SET content = ?, updated_at = ? WHERE id = ?",
            (json.dumps(content, ensure_ascii=False), now, hid),
        )
        self.conn.commit()

    def _row_to_hypothesis(self, row):
        return Hypothesis(
            kind=row["kind"],
            content=json.loads(row["content"]),
            hid=row["id"],
            status=row["status"],
            created_from=(
                json.loads(row["created_from"]) if row["created_from"] else None
            ),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def record_prediction(self, hid, input_data, prediction):
        now = int(time.time())
        cur = self.conn.execute(
            """INSERT INTO predictions
               (hypothesis_id, input_data, prediction, created_at)
               VALUES (?, ?, ?, ?)""",
            (hid, json.dumps(input_data, ensure_ascii=False),
             json.dumps(prediction, ensure_ascii=False), now),
        )
        self.conn.commit()
        return cur.lastrowid

    def record_verdict(self, prediction_id, correct, source, evidence=None):
        now = int(time.time())
        cur = self.conn.execute(
            """INSERT INTO verdicts
               (prediction_id, correct, source, evidence, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (prediction_id, 1 if correct else 0, source,
             json.dumps(evidence, ensure_ascii=False) if evidence else None, now),
        )
        self.conn.commit()
        return cur.lastrowid

    def record_repair(self, hid, action, before, after, reason=None):
        now = int(time.time())
        cur = self.conn.execute(
            """INSERT INTO repairs
               (hypothesis_id, action, before, after, reason, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (hid, action,
             json.dumps(before, ensure_ascii=False) if before is not None else None,
             json.dumps(after, ensure_ascii=False) if after is not None else None,
             reason, now),
        )
        self.conn.commit()
        return cur.lastrowid

    def get_predictions(self, hid, limit=50):
        rows = self.conn.execute(
            "SELECT * FROM predictions WHERE hypothesis_id = ? "
            "ORDER BY id DESC LIMIT ?",
            (hid, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_verdicts(self, prediction_id):
        rows = self.conn.execute(
            "SELECT * FROM verdicts WHERE prediction_id = ? ORDER BY id",
            (prediction_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_repairs(self, hid, limit=50):
        rows = self.conn.execute(
            "SELECT * FROM repairs WHERE hypothesis_id = ? "
            "ORDER BY id DESC LIMIT ?",
            (hid, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def stats(self):
        return {
            "hypotheses": self.conn.execute(
                "SELECT COUNT(*) FROM hypotheses"
            ).fetchone()[0],
            "active": self.conn.execute(
                "SELECT COUNT(*) FROM hypotheses WHERE status='active'"
            ).fetchone()[0],
            "suspect": self.conn.execute(
                "SELECT COUNT(*) FROM hypotheses WHERE status='suspect'"
            ).fetchone()[0],
            "retired": self.conn.execute(
                "SELECT COUNT(*) FROM hypotheses WHERE status='retired'"
            ).fetchone()[0],
            "predictions": self.conn.execute(
                "SELECT COUNT(*) FROM predictions"
            ).fetchone()[0],
            "verdicts": self.conn.execute(
                "SELECT COUNT(*) FROM verdicts"
            ).fetchone()[0],
            "repairs": self.conn.execute(
                "SELECT COUNT(*) FROM repairs"
            ).fetchone()[0],
        }

    def close(self):
        self.conn.close()


class Predictor:
    """가설을 입력에 적용해 예측을 생성한다."""

    def predict(self, hypothesis, input_data):
        raise NotImplementedError


class Verifier:
    """예측과 관찰을 비교해 정오를 판정한다."""

    def verify(self, prediction, observation):
        raise NotImplementedError


class BlameAssigner:
    """실패한 예측의 원인 가설을 지목한다."""

    def assign(self, failed_prediction, active_hypotheses):
        raise NotImplementedError


class DirectBlameAssigner(BlameAssigner):
    """예측을 생성한 가설을 직접 원인으로 지목."""

    def assign(self, failed_prediction, active_hypotheses):
        hid = failed_prediction.get("hypothesis_id")
        return [hid] if hid else []


class Repairer:
    """원인 가설을 수정한다."""

    def repair(self, culprit, failure_context):
        raise NotImplementedError


class ConsistencyChecker:
    """가설 간 모순 자동 감지."""

    def __init__(self, store):
        self.store = store

    def check(self, kind=None):
        kinds = [kind] if kind else list(KEY_FIELDS.keys())
        conflicts = []
        for k in kinds:
            key_fields = KEY_FIELDS.get(k)
            if not key_fields:
                continue
            hyps = self.store.find_hypotheses(kind=k, status="active")
            groups = {}
            for h in hyps:
                key = tuple(h.content.get(f) for f in key_fields)
                if any(v is None for v in key):
                    continue
                groups.setdefault(key, []).append(h)
            for key, group in groups.items():
                if len(group) <= 1:
                    continue
                contents = [
                    json.dumps(h.content, sort_keys=True, ensure_ascii=False)
                    for h in group
                ]
                if len(set(contents)) > 1:
                    conflicts.append({
                        "kind": k,
                        "key": key,
                        "hypotheses": [h.id for h in group],
                    })
        return conflicts


class LearningLoop:
    """가설-예측-검증-수정 루프를 실행한다."""

    def __init__(self, store, predictor, verifier, blame_assigner, repairer):
        self.store = store
        self.predictor = predictor
        self.verifier = verifier
        self.blame_assigner = blame_assigner
        self.repairer = repairer

    def predict(self, hypotheses, input_data):
        results = []
        for h in hypotheses:
            try:
                pred = self.predictor.predict(h, input_data)
            except Exception:
                continue
            if pred is None:
                continue
            pid = self.store.record_prediction(h.id, input_data, pred)
            results.append({
                "hypothesis_id": h.id,
                "prediction_id": pid,
                "prediction": pred,
            })
        return results

    def observe(self, prediction_records, observation,
                source="prediction_observation"):
        failures = []
        for rec in prediction_records:
            verdict = self.verifier.verify(rec["prediction"], observation)
            correct = bool(verdict.get("correct"))
            self.store.record_verdict(
                rec["prediction_id"], correct, source,
                evidence=verdict.get("evidence"),
            )
            if not correct:
                failures.append({**rec, "verdict": verdict})

        if not failures:
            return {"failures": 0, "repairs": []}

        failures.sort(key=lambda f: -verdict_priority(source))

        repairs_applied = []
        active = self.store.find_hypotheses(status="active")
        seen_culprits = set()
        for f in failures:
            culprit_ids = self.blame_assigner.assign(f, active)
            for cid in culprit_ids:
                if cid in seen_culprits:
                    continue
                seen_culprits.add(cid)
                culprit = self.store.get_hypothesis(cid)
                if not culprit:
                    continue
                actions = self.repairer.repair(culprit, {
                    "input_data": f["prediction"],
                    "observation": observation,
                    "verdict": f["verdict"],
                })
                for act in actions:
                    self._apply_repair(culprit, act)
                    repairs_applied.append(act)

        return {"failures": len(failures), "repairs": repairs_applied}

    def check_consistency(self, kind=None):
        checker = ConsistencyChecker(self.store)
        conflicts = checker.check(kind=kind)
        resolved = []
        for c in conflicts:
            hyps = [
                self.store.get_hypothesis(hid)
                for hid in c["hypotheses"]
            ]
            hyps = [h for h in hyps if h]
            if len(hyps) <= 1:
                continue
            hyps.sort(key=lambda h: -h.updated_at)
            keep = hyps[0]
            for h in hyps[1:]:
                self.store.update_status(h.id, "suspect")
                self.store.record_repair(
                    h.id, "suspect", h.content, None,
                    f"conflicts with hypothesis {keep.id}",
                )
                resolved.append({
                    "suspect": h.id,
                    "kept": keep.id,
                    "kind": c["kind"],
                    "key": list(c["key"]),
                })
        return {
            "conflicts": len(conflicts),
            "resolved": resolved,
        }

    def _apply_repair(self, culprit, action):
        kind = action.get("action")
        before = culprit.content

        if kind == "retire":
            self.store.update_status(culprit.id, "retired")
            self.store.record_repair(
                culprit.id, "retire", before, None, action.get("reason")
            )
        elif kind == "suspect":
            self.store.update_status(culprit.id, "suspect")
            self.store.record_repair(
                culprit.id, "suspect", before, None, action.get("reason")
            )
        elif kind in ("replace", "split", "merge", "adjust"):
            new_content = action.get("new_content")
            if new_content is not None:
                self.store.update_content(culprit.id, new_content)
            self.store.record_repair(
                culprit.id, kind, before, new_content, action.get("reason")
            )
        elif kind == "spawn":
            for nh in action.get("new_hypotheses", []):
                new_h = self.store.add_hypothesis(
                    nh["kind"], nh["content"],
                    created_from={
                        "from_repair_of": culprit.id,
                        "reason": action.get("reason"),
                    },
                )
                self.store.record_repair(
                    culprit.id, "spawn", before,
                    {"spawned_id": new_h.id, "content": nh["content"]},
                    action.get("reason"),
                )
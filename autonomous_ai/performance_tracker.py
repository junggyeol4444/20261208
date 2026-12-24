"""Performance tracker — 성능 추적기.

껍데기 탈출 3단계.

문제:
- 진화가 "상태 전이" (suspect → retire, active → generalize)
- 실제 성능 기반이 아님
- 답변 정확도를 추적하지 않음
- 약한 영역을 파악하지 못함

해결:
- 답변 정확도를 시간별로 기록
- 답변 유형별 정확도 추적
- 전략 성능 + 트렌드 분석 (최근 vs 이전)
- 약한 영역 식별
"""
import sqlite3
import time
from pathlib import Path


class PerformanceTracker:
    """성능 추적기.

    - 답변 정확도: 새 테이블 (answer_performance)
    - 전략 성능: HypothesisStore의 predictions/verdicts 재활용
    - 트렌드 분석: 최근 vs 이전 성공률 비교
    """

    def __init__(self, hypothesis_store, db_path="performance.db"):
        self.hypothesis_store = hypothesis_store
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS answer_performance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp INTEGER NOT NULL,
                query TEXT,
                answer_type TEXT,
                correct INTEGER NOT NULL,
                confidence REAL,
                method TEXT,
                needs_learning INTEGER DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_ap_time ON answer_performance(timestamp);
            CREATE INDEX IF NOT EXISTS idx_ap_type ON answer_performance(answer_type);
        """)
        self.conn.commit()

    def record_answer(self, query, answer_type, verification):
        """답변 검증 결과 기록."""
        now = int(time.time())
        self.conn.execute(
            """INSERT INTO answer_performance
               (timestamp, query, answer_type, correct, confidence, method, needs_learning)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                now,
                query[:200] if query else "",
                answer_type or "unknown",
                1 if verification.get("correct") else 0,
                verification.get("confidence", 0.5),
                verification.get("method", "unknown"),
                1 if verification.get("needs_learning") else 0,
            ),
        )
        self.conn.commit()

    def get_answer_accuracy(self, window=100, answer_type=None):
        """최근 window개 답변의 정확도."""
        if answer_type:
            rows = self.conn.execute(
                """SELECT correct FROM answer_performance
                   WHERE answer_type = ?
                   ORDER BY id DESC LIMIT ?""",
                (answer_type, window),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """SELECT correct FROM answer_performance
                   ORDER BY id DESC LIMIT ?""",
                (window,),
            ).fetchall()
        if not rows:
            return {"total": 0, "correct": 0, "accuracy": 0.0}
        correct = sum(r["correct"] for r in rows)
        return {
            "total": len(rows),
            "correct": correct,
            "accuracy": round(correct / len(rows), 3),
        }

    def get_answer_type_accuracy(self, window=200):
        """답변 유형별 정확도."""
        rows = self.conn.execute(
            """SELECT answer_type, correct FROM answer_performance
               ORDER BY id DESC LIMIT ?""",
            (window,),
        ).fetchall()
        by_type = {}
        for r in rows:
            t = r["answer_type"] or "unknown"
            by_type.setdefault(t, {"total": 0, "correct": 0})
            by_type[t]["total"] += 1
            if r["correct"]:
                by_type[t]["correct"] += 1
        result = {}
        for t, d in by_type.items():
            result[t] = {
                "total": d["total"],
                "correct": d["correct"],
                "accuracy": round(d["correct"] / d["total"], 3),
            }
        return result

    def get_weak_answer_types(self, min_samples=5, limit=5):
        """약한 답변 유형 (정확도 낮은 것)."""
        by_type = self.get_answer_type_accuracy(window=200)
        weak = [
            {"answer_type": t, **d}
            for t, d in by_type.items()
            if d["total"] >= min_samples and d["accuracy"] < 0.5
        ]
        weak.sort(key=lambda x: x["accuracy"])
        return weak[:limit]

    def get_strategy_performance(self, strategy_name,
                                  kind="reasoning_strategy",
                                  recent_window=10, older_window=10):
        """전략 성능 + 트렌드."""
        hyps = self.hypothesis_store.find_matching(
            kind=kind,
            predicate=lambda c, n=strategy_name: c.get("strategy") == n,
            status="active",
        )
        if not hyps:
            return {
                "total": 0, "success": 0, "success_rate": 0.0,
                "recent_rate": 0.0, "older_rate": 0.0, "trend": 0.0,
            }

        all_preds = []
        for h in hyps:
            preds = self.hypothesis_store.get_predictions(
                h.id, limit=recent_window + older_window
            )
            for p in preds:
                verdicts = self.hypothesis_store.get_verdicts(p["id"])
                success = any(v["correct"] for v in verdicts)
                all_preds.append((p["id"], success))

        all_preds.sort(key=lambda x: x[0], reverse=True)

        total = len(all_preds)
        success = sum(1 for _, s in all_preds if s)
        success_rate = success / total if total > 0 else 0.0

        recent = all_preds[:recent_window]
        older = all_preds[recent_window:recent_window + older_window]

        recent_rate = (
            sum(1 for _, s in recent if s) / len(recent)
            if recent else 0.0
        )
        older_rate = (
            sum(1 for _, s in older if s) / len(older)
            if older else 0.0
        )
        trend = recent_rate - older_rate

        return {
            "total": total,
            "success": success,
            "success_rate": round(success_rate, 3),
            "recent_rate": round(recent_rate, 3),
            "older_rate": round(older_rate, 3),
            "trend": round(trend, 3),
        }

    def get_declining_strategies(self, kind="reasoning_strategy",
                                  min_samples=5, limit=5):
        """악화 중인 전략 (트렌드 < -0.2)."""
        hyps = self.hypothesis_store.find_hypotheses(
            kind=kind, status="active"
        )
        strategies = set()
        for h in hyps:
            name = h.content.get("strategy")
            if name:
                strategies.add(name)

        declining = []
        for name in strategies:
            perf = self.get_strategy_performance(name, kind=kind)
            if perf["total"] < min_samples:
                continue
            if perf["trend"] < -0.2:
                declining.append({
                    "strategy": name,
                    **perf,
                })
        declining.sort(key=lambda x: x["trend"])
        return declining[:limit]

    def get_improving_strategies(self, kind="reasoning_strategy",
                                  min_samples=5, limit=5):
        """개선 중인 전략 (트렌드 > 0.2)."""
        hyps = self.hypothesis_store.find_hypotheses(
            kind=kind, status="active"
        )
        strategies = set()
        for h in hyps:
            name = h.content.get("strategy")
            if name:
                strategies.add(name)

        improving = []
        for name in strategies:
            perf = self.get_strategy_performance(name, kind=kind)
            if perf["total"] < min_samples:
                continue
            if perf["trend"] > 0.2:
                improving.append({
                    "strategy": name,
                    **perf,
                })
        improving.sort(key=lambda x: -x["trend"])
        return improving[:limit]

    def stats(self):
        total = self.conn.execute(
            "SELECT COUNT(*) FROM answer_performance"
        ).fetchone()[0]
        if total == 0:
            return {
                "total_answers": 0,
                "overall_accuracy": 0.0,
                "by_answer_type": {},
                "weak_answer_types": [],
            }
        acc = self.get_answer_accuracy(window=total)
        return {
            "total_answers": total,
            "overall_accuracy": acc["accuracy"],
            "by_answer_type": self.get_answer_type_accuracy(window=200),
            "weak_answer_types": self.get_weak_answer_types(limit=3),
        }

    def close(self):
        self.conn.close()
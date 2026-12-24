"""Procedural memory — 가설 기반 절차 기억.

기존(통계): 첫 단어 카운트 ≥ 3 → 절차 등록
신규(가설): "패턴 P → 절차 S" 가설 → 예측 → 검증 → 수정

가설 생성:
- 구조적 관찰: 같은 입력 패턴에 대해 같은 응답 패턴이 반복됨

검증:
- 실행 성공/실패 (사용자 정정, 후속 대화 성공 여부)

수정:
- 실패 시 절차 단계 수정 또는 폐기
"""
import time
from collections import defaultdict

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class ProcedurePredictor(Predictor):
    """가설 "패턴 P → 절차 S"를 입력에 적용."""

    def predict(self, hypothesis, input_data):
        query = input_data.get("query", "")
        if not query:
            return None
        pattern = hypothesis.content.get("pattern")
        if not pattern:
            return None
        if pattern not in query:
            return None
        return {
            "pattern": pattern,
            "steps": hypothesis.content.get("steps", []),
            "applies": True,
        }


class ProcedureVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type in ("execution_result", "user_correction"):
            return {
                "correct": bool(observation.get("success", False)),
                "evidence": {"note": observation.get("note", "")},
            }
        return {"correct": True, "evidence": None}


class ProcedureRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type == "execution_result" and not obs.get("success", False):
            actions.append({
                "action": "suspect",
                "reason": "procedure execution failed",
            })
        elif obs_type == "user_correction":
            if not obs.get("success", False):
                actions.append({
                    "action": "retire",
                    "reason": "user correction: procedure not useful",
                })
            else:
                new_steps = obs.get("steps")
                if new_steps:
                    actions.append({
                        "action": "replace",
                        "new_content": {
                            "pattern": culprit.content.get("pattern"),
                            "steps": new_steps,
                        },
                        "reason": "user correction of steps",
                    })

        return actions


class ProceduralMemory:
    """가설 기반 절차 기억."""

    def __init__(self, db_path=None, hypothesis_store=None, **kwargs):
        self.db_path = db_path
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            ProcedurePredictor(),
            ProcedureVerifier(),
            DirectBlameAssigner(),
            ProcedureRepairer(),
        )
        self.executions = []
        self._procedures_cache = None

    # --- 등록 ---

    def register(self, name, steps, description=None):
        """절차 등록. 가설로 저장."""
        existing = self.store.find_matching(
            kind="procedure",
            predicate=lambda c, n=name: c.get("name") == n,
            status=None,
        )
        if existing:
            hyp = existing[0]
            self.store.update_content(
                hyp.id,
                {
                    "name": name,
                    "pattern": name,
                    "steps": steps,
                    "description": description,
                },
            )
            self.store.record_repair(
                hyp.id, "replace", hyp.content,
                {"name": name, "pattern": name, "steps": steps},
                "re-registered",
            )
        else:
            hyp = self.store.add_hypothesis(
                kind="procedure",
                content={
                    "name": name,
                    "pattern": name,
                    "steps": steps,
                    "description": description,
                },
                created_from={"source": "manual_registration"},
            )
        self._invalidate_cache()
        return {
            "name": name,
            "steps": steps,
            "description": description,
            "hypothesis_id": hyp.id,
            "usage_count": 0,
            "success_count": 0,
        }

    def get(self, name):
        """절차 조회."""
        hyps = self.store.find_matching(
            kind="procedure",
            predicate=lambda c, n=name: c.get("name") == n,
            status="active",
        )
        if not hyps:
            return None
        h = hyps[0]
        return {
            "name": h.content.get("name"),
            "steps": h.content.get("steps", []),
            "description": h.content.get("description"),
            "hypothesis_id": h.id,
        }

    # --- 실행 ---

    def execute(self, name, context=None):
        """절차 실행 시뮬레이션."""
        proc = self.get(name)
        if not proc:
            return {"error": f"절차 '{name}' 없음"}

        execution = {
            "procedure": name,
            "steps": proc["steps"],
            "context": context,
            "timestamp": int(time.time()),
            "status": "simulated",
        }
        self.executions.append(execution)
        return execution

    def record_success(self, name, success=True, note=""):
        """실행 결과 기록 → 가설 검증."""
        hyps = self.store.find_matching(
            kind="procedure",
            predicate=lambda c, n=name: c.get("name") == n,
            status="active",
        )
        if not hyps:
            return False
        records = self.loop.predict(hyps, {"query": name})
        self.loop.observe(
            records,
            {
                "type": "execution_result",
                "success": success,
                "note": note,
            },
            source="prediction_observation",
        )
        self._invalidate_cache()
        return True

    def correct(self, name, success=True, steps=None):
        """사용자 정정."""
        hyps = self.store.find_matching(
            kind="procedure",
            predicate=lambda c, n=name: c.get("name") == n,
            status="active",
        )
        if not hyps:
            return {"corrected": False}
        records = self.loop.predict(hyps, {"query": name})
        self.loop.observe(
            records,
            {
                "type": "user_correction",
                "success": success,
                "steps": steps,
            },
            source="user_correction",
        )
        self._invalidate_cache()
        return {"corrected": True}

    # --- 검색 ---

    def _get_active_procedures(self):
        if self._procedures_cache is None:
            hyps = self.store.find_matching(
                kind="procedure",
                predicate=lambda c: bool(c.get("name")),
                status="active",
            )
            self._procedures_cache = [
                {
                    "name": h.content.get("name"),
                    "pattern": h.content.get("pattern", h.content.get("name")),
                    "steps": h.content.get("steps", []),
                    "description": h.content.get("description"),
                    "hypothesis_id": h.id,
                }
                for h in hyps
            ]
        return self._procedures_cache

    def _invalidate_cache(self):
        self._procedures_cache = None

    def find_procedure(self, query):
        """쿼리와 관련된 절차 찾기 (구조적 매칭)."""
        query_lower = query.lower()
        matches = []
        for proc in self._get_active_procedures():
            name = (proc.get("name") or "").lower()
            pattern = (proc.get("pattern") or "").lower()
            if name and name in query_lower:
                matches.append(proc)
                continue
            if pattern and pattern in query_lower:
                matches.append(proc)
                continue
            desc = (proc.get("description") or "").lower()
            if desc:
                query_words = [w for w in query_lower.split() if len(w) >= 2]
                if any(w in desc for w in query_words):
                    matches.append(proc)
        return matches

    # --- 에피소드에서 학습 ---

    def learn_from_episodes(self, episodic, min_occurrences=3):
        """에피소드에서 절차 학습.

        min_occurrences 인자는 호환성용. 통계로는 쓰지 않음.
        구조적 관찰: 같은 첫 단어로 시작하는 발화가
        서로 다른 문맥(다른 후속 단어)에서 등장하면 패턴 후보.
        """
        episodes = episodic.recall_recent(limit=100)
        if not episodes:
            return {"learned": 0}

        # 첫 단어별로 등장한 에피소드의 후속 문맥 수집
        first_word_contexts = defaultdict(set)
        for ep in episodes:
            user_text = ep.get("user_text", "")
            if not user_text:
                continue
            words = user_text.split()
            if not words:
                continue
            first = words[0]
            if len(first) < 2:
                continue
            rest = " ".join(words[1:])[:50]
            first_word_contexts[first].add(rest)

        learned = 0
        for pattern, contexts in first_word_contexts.items():
            # 구조적 기준: 서로 다른 후속 문맥이 2개 이상
            if len(contexts) < 2:
                continue
            name = f"respond_to_{pattern}"
            existing = self.store.find_matching(
                kind="procedure",
                predicate=lambda c, n=name: c.get("name") == n,
                status=None,
            )
            if existing:
                continue
            self.store.add_hypothesis(
                kind="procedure",
                content={
                    "name": name,
                    "pattern": pattern,
                    "steps": [f"'{pattern}' 관련 응답 생성"],
                    "description": (
                        f"'{pattern}'으로 시작하는 질문에 응답"
                    ),
                },
                created_from={
                    "source": "episode_observation",
                    "contexts": list(contexts)[:3],
                },
            )
            learned += 1

        self._invalidate_cache()
        return {"learned": learned}

    def stats(self):
        hyps = self.store.find_hypotheses(kind="procedure")
        return {
            "total_procedures": sum(1 for h in hyps if h.status == "active"),
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "suspect": sum(1 for h in hyps if h.status == "suspect"),
            "retired": sum(1 for h in hyps if h.status == "retired"),
            "total_executions": len(self.executions),
            "most_used": [],
        }

    def close(self):
        if self._owns_store:
            self.store.close()
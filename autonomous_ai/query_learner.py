"""Query learner — 가설 기반 질의 패턴 학습.

기존(통계): 접두/접미/단어 카운트
신규(가설): "질의 패턴 P" 가설 → 예측 → 검증 → 수정

가설 생성:
- 성공한 질의에서 접미사 추출 → 가설로 등록

검증:
- 이 패턴으로 생성한 질의가 검색에 성공했는가
"""
from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class QueryPredictor(Predictor):
    """가설 "질의 패턴 P"를 focus에 적용."""

    def predict(self, hypothesis, input_data):
        focus = input_data.get("focus")
        if not focus:
            return None
        pattern = hypothesis.content.get("pattern")
        if not pattern:
            return None
        return {
            "query": f"{focus} {pattern}",
            "pattern": pattern,
            "focus": focus,
        }


class QueryVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type in ("search_result", "user_correction"):
            return {
                "correct": bool(observation.get("success", False)),
                "evidence": {"note": observation.get("note", "")},
            }
        return {"correct": True, "evidence": None}


class QueryRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type == "search_result" and not obs.get("success", False):
            actions.append({
                "action": "suspect",
                "reason": "search failed with this pattern",
            })
        elif obs_type == "user_correction" and not obs.get("success", False):
            actions.append({
                "action": "retire",
                "reason": "user correction: pattern not useful",
            })

        return actions


class QueryLearner:
    """가설 기반 질의 패턴 학습기."""

    def __init__(self, hypothesis_store=None, **kwargs):
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            QueryPredictor(),
            QueryVerifier(),
            DirectBlameAssigner(),
            QueryRepairer(),
        )
        self.successful_queries = []
        self.failed_queries = []
        self.total_queries = 0

    def observe_query(self, query, success=False):
        """질의 관찰. 성공 시 접미사에서 후보 가설 생성."""
        self.total_queries += 1
        if success:
            self.successful_queries.append(query)
            self.successful_queries = self.successful_queries[-100:]
            self._extract_patterns(query)
        else:
            self.failed_queries.append(query)
            self.failed_queries = self.failed_queries[-100:]

    def _extract_patterns(self, query):
        """성공한 질의에서 패턴 후보 추출."""
        words = query.split()
        if len(words) < 2:
            return
        pattern = words[-1]
        if len(pattern) < 2:
            return
        existing = self.store.find_matching(
            kind="query_pattern",
            predicate=lambda c, p=pattern: c.get("pattern") == p,
            status=None,
        )
        if existing:
            return
        self.store.add_hypothesis(
            kind="query_pattern",
            content={"pattern": pattern},
            created_from={
                "source": "successful_query",
                "query": query[:100],
            },
        )

    def generate_queries(self, focus, max_queries=3):
        """학습된 패턴으로 질의 생성."""
        if not focus:
            return []
        queries = [focus]
        hyps = self.store.find_matching(
            kind="query_pattern",
            predicate=lambda c: bool(c.get("pattern")),
            status="active",
        )
        for h in hyps[:max_queries - 1]:
            pattern = h.content["pattern"]
            queries.append(f"{focus} {pattern}")
        return queries[:max_queries]

    def record_search_result(self, query, success):
        """검색 결과로 예측 검증."""
        words = query.split()
        if len(words) < 2:
            return {"verified": False}
        pattern = words[-1]
        hyps = self.store.find_matching(
            kind="query_pattern",
            predicate=lambda c, p=pattern: c.get("pattern") == p,
            status="active",
        )
        if not hyps:
            return {"verified": False}
        records = self.loop.predict(hyps, {"focus": words[0]})
        self.loop.observe(
            records,
            {"type": "search_result", "success": success},
            source="prediction_observation",
        )
        return {"verified": True, "count": len(records)}

    def correct(self, query, success):
        """사용자 정정."""
        words = query.split()
        if len(words) < 2:
            return {"corrected": False}
        pattern = words[-1]
        hyps = self.store.find_matching(
            kind="query_pattern",
            predicate=lambda c, p=pattern: c.get("pattern") == p,
            status="active",
        )
        if hyps:
            records = self.loop.predict(hyps, {"focus": words[0]})
            self.loop.observe(
                records,
                {"type": "user_correction", "success": success},
                source="user_correction",
            )
        return {"corrected": True}

    def stats(self):
        hyps = self.store.find_hypotheses(kind="query_pattern")
        return {
            "total_queries": self.total_queries,
            "successful": len(self.successful_queries),
            "failed": len(self.failed_queries),
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "suspect": sum(1 for h in hyps if h.status == "suspect"),
            "retired": sum(1 for h in hyps if h.status == "retired"),
            "top_patterns": [
                (h.content["pattern"], 1)
                for h in hyps if h.status == "active"
            ][:10],
        }

    def close(self):
        if self._owns_store:
            self.store.close()
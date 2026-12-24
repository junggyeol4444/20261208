"""Reasoning evolution — 가설 기반 추론 전략 진화.

기존(통계): 유전 알고리즘 (fitness = success_rate*0.7 + avg_conf*0.3)
신규(가설): "쿼리 유형 Q에서 추론 전략 S가 유효" 가설 → 예측 → 검증 → 수정

가설:
- kind="reasoning_strategy",
  content={"query_type": Q, "strategy": S, "chain": [...]}

선택:
- 통계적 fitness 아님. "최근 성공 이력이 있는 활성 가설"을 선택.

진화 (3단계 - 성능 추적 기반):
- performance_tracker가 있으면: 악화 중인 전략 retire (트렌드 < -0.2)
- 없으면: 기존 방식 (suspect 중 최근 예측 모두 실패면 retire)
"""
import time

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class ReasoningPredictor(Predictor):
    """가설 "쿼리 유형 Q에서 전략 S가 유효"를 입력에 적용."""

    def predict(self, hypothesis, input_data):
        query_type = input_data.get("query_type", "general")
        hyp_query_type = hypothesis.content.get("query_type", "general")
        if hyp_query_type != query_type:
            return None
        return {
            "query_type": query_type,
            "strategy": hypothesis.content.get("strategy"),
            "chain": hypothesis.content.get("chain", []),
            "applies": True,
        }


class ReasoningVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type in ("reasoning_result", "user_correction"):
            return {
                "correct": bool(observation.get("success", False)),
                "evidence": {"note": observation.get("note", "")},
            }
        return {"correct": True, "evidence": None}


class ReasoningRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type == "reasoning_result" and not obs.get("success", False):
            actions.append({
                "action": "suspect",
                "reason": "reasoning strategy failed for this query type",
            })
        elif obs_type == "user_correction":
            if not obs.get("success", False):
                actions.append({
                    "action": "retire",
                    "reason": "user correction: strategy not useful",
                })
            else:
                new_chain = obs.get("chain")
                if new_chain:
                    actions.append({
                        "action": "replace",
                        "new_content": {
                            "query_type": culprit.content.get("query_type"),
                            "strategy": culprit.content.get("strategy"),
                            "chain": new_chain,
                        },
                        "reason": "user correction of chain",
                    })

        return actions


class ReasoningEvolution:
    """가설 기반 추론 전략 진화."""

    BASE_STRATEGIES = [
        ("direct_fact", ["direct"]),
        ("transitive_is_a", ["direct", "is-a-transitive"]),
        ("inheritance_has", ["direct", "is-a-transitive", "has-inherit"]),
        ("causal_chain", ["causal"]),
        ("multi_hop", ["is-a-transitive", "has-inherit", "causal"]),
        ("analogy", ["analogy"]),
        ("deduction", ["direct", "inference"]),
        ("counterfactual", ["causal", "counterfactual"]),
    ]

    def __init__(self, hypothesis_store=None, performance_tracker=None,
                 **kwargs):
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.performance_tracker = performance_tracker
        self.loop = LearningLoop(
            self.store,
            ReasoningPredictor(),
            ReasoningVerifier(),
            DirectBlameAssigner(),
            ReasoningRepairer(),
        )
        self.evolution_history = []
        self.reasoning_log = []
        self._init_population()

    def _init_population(self):
        for name, chain in self.BASE_STRATEGIES:
            existing = self.store.find_matching(
                kind="reasoning_strategy",
                predicate=lambda c, n=name: c.get("strategy") == n,
                status=None,
            )
            if existing:
                continue
            self.store.add_hypothesis(
                kind="reasoning_strategy",
                content={
                    "query_type": "general",
                    "strategy": name,
                    "chain": chain,
                },
                created_from={"source": "initialization"},
            )

    def record_reasoning(self, strategy_name, success, confidence=0.5,
                         query_type=None):
        """추론 결과 기록 → 가설 검증."""
        qt = query_type or "general"
        hyps = self.store.find_matching(
            kind="reasoning_strategy",
            predicate=lambda c, n=strategy_name, q=qt: (
                c.get("strategy") == n and c.get("query_type") == q
            ),
            status="active",
        )
        if not hyps:
            base = self.store.find_matching(
                kind="reasoning_strategy",
                predicate=lambda c, n=strategy_name: c.get("strategy") == n,
                status=None,
            )
            if base:
                self.store.add_hypothesis(
                    kind="reasoning_strategy",
                    content={
                        "query_type": qt,
                        "strategy": strategy_name,
                        "chain": base[0].content.get("chain", []),
                    },
                    created_from={
                        "source": "query_type_specialization",
                        "from_hypothesis": base[0].id,
                    },
                )
                hyps = self.store.find_matching(
                    kind="reasoning_strategy",
                    predicate=lambda c, n=strategy_name, q=qt: (
                        c.get("strategy") == n and c.get("query_type") == q
                    ),
                    status="active",
                )
            else:
                return None

        records = self.loop.predict(hyps, {"query_type": qt})
        self.loop.observe(
            records,
            {
                "type": "reasoning_result",
                "success": success,
                "note": f"confidence={confidence}",
            },
            source="prediction_observation",
        )
        self.reasoning_log.append({
            "strategy": strategy_name,
            "success": success,
            "confidence": confidence,
            "query_type": qt,
            "timestamp": int(time.time()),
        })
        return {
            "strategy": strategy_name,
            "query_type": qt,
            "success": success,
        }

    def _recent_success_count(self, hid, limit=10):
        preds = self.store.get_predictions(hid, limit=limit)
        count = 0
        for p in preds:
            verdicts = self.store.get_verdicts(p["id"])
            if any(v["correct"] for v in verdicts):
                count += 1
        return count

    def _has_recent_success(self, hid, limit=5):
        return self._recent_success_count(hid, limit=limit) > 0

    def _all_recent_failed(self, hid, limit=5):
        preds = self.store.get_predictions(hid, limit=limit)
        if not preds:
            return False
        for p in preds:
            verdicts = self.store.get_verdicts(p["id"])
            if any(v["correct"] for v in verdicts):
                return False
        return True

    def evolve(self):
        """추론 전략 진화 사이클.

        performance_tracker가 있으면:
        - 악화 중인 전략 retire (트렌드 < -0.2)
        없으면:
        - 기존 방식 (suspect 중 최근 예측 모두 실패면 retire)
        """
        retired_count = 0

        # 3단계: 성능 추적 기반 retire
        if self.performance_tracker is not None:
            try:
                declining = self.performance_tracker.get_declining_strategies(
                    kind="reasoning_strategy", min_samples=5, limit=10
                )
                for d in declining:
                    name = d["strategy"]
                    hyps = self.store.find_matching(
                        kind="reasoning_strategy",
                        predicate=lambda c, n=name: c.get("strategy") == n,
                        status="active",
                    )
                    for h in hyps:
                        self.store.update_status(h.id, "retired")
                        self.store.record_repair(
                            h.id, "retire", h.content, None,
                            f"declining trend: {d['trend']} "
                            f"(recent={d['recent_rate']}, "
                            f"older={d['older_rate']})",
                        )
                        retired_count += 1
            except Exception:
                pass

        # 기존 방식 (suspect 중 최근 모두 실패)
        suspect_hyps = self.store.find_hypotheses(
            kind="reasoning_strategy", status="suspect"
        )
        for h in suspect_hyps:
            if self._all_recent_failed(h.id):
                self.store.update_status(h.id, "retired")
                self.store.record_repair(
                    h.id, "retire", h.content, None,
                    "all recent predictions failed",
                )
                retired_count += 1

        # 일반화 (spawn)
        active_hyps = self.store.find_hypotheses(
            kind="reasoning_strategy", status="active"
        )
        spawned = 0
        for h in active_hyps:
            if not self._has_recent_success(h.id):
                continue
            current_qt = h.content.get("query_type", "general")
            if current_qt == "general":
                continue
            existing = self.store.find_matching(
                kind="reasoning_strategy",
                predicate=lambda c, q="general", st=h.content.get("strategy"): (
                    c.get("query_type") == q and c.get("strategy") == st
                ),
                status=None,
            )
            if existing:
                continue
            self.store.add_hypothesis(
                kind="reasoning_strategy",
                content={
                    "query_type": "general",
                    "strategy": h.content.get("strategy"),
                    "chain": h.content.get("chain", []),
                },
                created_from={
                    "source": "generalization",
                    "from_hypothesis": h.id,
                },
            )
            spawned += 1

        best = self.get_best_strategy()
        summary = {
            "generation": len(self.evolution_history) + 1,
            "retired": retired_count,
            "spawned": spawned,
            "best_strategy": best,
            "timestamp": int(time.time()),
        }
        self.evolution_history.append(summary)
        return summary

    def recommend_strategy(self, query_type=None):
        """쿼리 유형에 맞는 추론 전략 추천."""
        qt = query_type or "general"
        hyps = self.store.find_matching(
            kind="reasoning_strategy",
            predicate=lambda c, q=qt: c.get("query_type") == q,
            status="active",
        )
        if not hyps:
            hyps = self.store.find_matching(
                kind="reasoning_strategy",
                predicate=lambda c: c.get("query_type") == "general",
                status="active",
            )
        if not hyps:
            return None
        for h in hyps:
            if self._has_recent_success(h.id, limit=5):
                return {
                    "name": h.content.get("strategy"),
                    "query_type": h.content.get("query_type"),
                    "chain": h.content.get("chain", []),
                }
        h = hyps[0]
        return {
            "name": h.content.get("strategy"),
            "query_type": h.content.get("query_type"),
            "chain": h.content.get("chain", []),
        }

    def get_best_strategy(self):
        active = self.store.find_hypotheses(
            kind="reasoning_strategy", status="active"
        )
        if not active:
            return None
        for h in active:
            if self._has_recent_success(h.id, limit=10):
                return {
                    "name": h.content.get("strategy"),
                    "query_type": h.content.get("query_type"),
                    "chain": h.content.get("chain", []),
                    "fitness": self._recent_success_count(h.id, limit=10),
                }
        h = active[0]
        return {
            "name": h.content.get("strategy"),
            "query_type": h.content.get("query_type"),
            "chain": h.content.get("chain", []),
            "fitness": 0,
        }

    def get_population_summary(self):
        active = self.store.find_hypotheses(
            kind="reasoning_strategy", status="active"
        )
        result = []
        for h in active:
            result.append({
                "name": h.content.get("strategy"),
                "query_type": h.content.get("query_type"),
                "chain": h.content.get("chain", []),
                "fitness": self._recent_success_count(h.id, limit=10),
            })
        result.sort(key=lambda x: -x["fitness"])
        return result

    def get_strategy_by_name(self, name):
        hyps = self.store.find_matching(
            kind="reasoning_strategy",
            predicate=lambda c, n=name: c.get("strategy") == n,
            status="active",
        )
        if not hyps:
            return None
        h = hyps[0]
        return {
            "name": h.content.get("strategy"),
            "query_type": h.content.get("query_type"),
            "chain": h.content.get("chain", []),
        }

    def get_query_type_stats(self):
        active = self.store.find_hypotheses(
            kind="reasoning_strategy", status="active"
        )
        result = {}
        for h in active:
            qt = h.content.get("query_type", "general")
            result.setdefault(qt, {})
            result[qt][h.content.get("strategy")] = 1
        return result

    def correct(self, strategy_name, success, chain=None, query_type="general"):
        """사용자 정정."""
        hyps = self.store.find_matching(
            kind="reasoning_strategy",
            predicate=lambda c, n=strategy_name, q=query_type: (
                c.get("strategy") == n and c.get("query_type") == q
            ),
            status="active",
        )
        if not hyps:
            return {"corrected": False}
        records = self.loop.predict(hyps, {"query_type": query_type})
        self.loop.observe(
            records,
            {
                "type": "user_correction",
                "success": success,
                "chain": chain,
            },
            source="user_correction",
        )
        return {"corrected": True}

    def stats(self):
        hyps = self.store.find_hypotheses(kind="reasoning_strategy")
        return {
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "suspect": sum(1 for h in hyps if h.status == "suspect"),
            "retired": sum(1 for h in hyps if h.status == "retired"),
            "best": self.get_best_strategy(),
            "total_reasonings": len(self.reasoning_log),
            "query_types": len(self.get_query_type_stats()),
            "evolution_cycles": len(self.evolution_history),
        }

    def close(self):
        if self._owns_store:
            self.store.close()
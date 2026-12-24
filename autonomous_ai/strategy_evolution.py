"""Strategy evolution — 가설 기반 전략 진화.

기존(통계): 유전 알고리즘 (fitness = success_rate*0.7 + avg_gain*0.3)
신규(가설): "상황 C에서 전략 S가 유효" 가설 → 예측 → 검증 → 수정

가설:
- kind="strategy", content={"situation": C, "strategy": S, "params": {...}}

선택:
- 통계적 fitness 아님. "최근 성공 이력이 있는 활성 가설"을 선택.
- fitness 필드는 호환성용으로 "최근 성공 예측 수"를 노출하되,
  선택 로직에는 사용하지 않음.

진화 (3단계 - 성능 추적 기반):
- performance_tracker가 있으면: 악화 중인 전략 retire (트렌드 < -0.2)
- 없으면: 기존 방식 (suspect 중 최근 예측 모두 실패면 retire)
- 활성 가설 중 최근 성공이 있으면 다른 상황으로 일반화 (spawn)
"""
import time

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class StrategyPredictor(Predictor):
    """가설 "상황 C에서 전략 S가 유효"를 입력에 적용."""

    def predict(self, hypothesis, input_data):
        situation = input_data.get("situation", "default")
        hyp_situation = hypothesis.content.get("situation", "default")
        if hyp_situation != situation:
            return None
        return {
            "situation": situation,
            "strategy": hypothesis.content.get("strategy"),
            "params": hypothesis.content.get("params", {}),
            "applies": True,
        }


class StrategyVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type in ("execution_result", "user_correction"):
            return {
                "correct": bool(observation.get("success", False)),
                "evidence": {"note": observation.get("note", "")},
            }
        return {"correct": True, "evidence": None}


class StrategyRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type == "execution_result" and not obs.get("success", False):
            actions.append({
                "action": "suspect",
                "reason": "strategy failed in this situation",
            })
        elif obs_type == "user_correction":
            if not obs.get("success", False):
                actions.append({
                    "action": "retire",
                    "reason": "user correction: strategy not useful",
                })
            else:
                new_params = obs.get("params")
                if new_params:
                    actions.append({
                        "action": "replace",
                        "new_content": {
                            "situation": culprit.content.get("situation"),
                            "strategy": culprit.content.get("strategy"),
                            "params": new_params,
                        },
                        "reason": "user correction of params",
                    })

        return actions


class StrategyEvolution:
    """가설 기반 전략 진화."""

    BASE_STRATEGIES = [
        ("web_search", {"search_depth": 2, "max_sources": 3}),
        ("user_teaching", {"confidence_boost": 0.9}),
        ("inference", {"max_hops": 4, "min_confidence": 0.5}),
        ("analogy", {"similarity_threshold": 0.6}),
        ("dream", {"n_hypotheses": 3}),
        ("local_files", {"max_files": 50}),
        ("multi_hop", {"max_depth": 5}),
        ("transfer", {"min_common_ancestors": 1}),
    ]

    def __init__(self, hypothesis_store=None, performance_tracker=None,
                 **kwargs):
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.performance_tracker = performance_tracker
        self.loop = LearningLoop(
            self.store,
            StrategyPredictor(),
            StrategyVerifier(),
            DirectBlameAssigner(),
            StrategyRepairer(),
        )
        self.evolution_history = []
        self._init_population()

    def _init_population(self):
        for name, params in self.BASE_STRATEGIES:
            existing = self.store.find_matching(
                kind="strategy",
                predicate=lambda c, n=name: c.get("strategy") == n,
                status=None,
            )
            if existing:
                continue
            self.store.add_hypothesis(
                kind="strategy",
                content={
                    "situation": "default",
                    "strategy": name,
                    "params": params,
                },
                created_from={"source": "initialization"},
            )

    def record_result(self, strategy_name, success, gain=0.0,
                      situation="default"):
        """전략 결과 기록 → 가설 검증."""
        hyps = self.store.find_matching(
            kind="strategy",
            predicate=lambda c, n=strategy_name, s=situation: (
                c.get("strategy") == n and c.get("situation") == s
            ),
            status="active",
        )
        if not hyps:
            return None
        records = self.loop.predict(hyps, {"situation": situation})
        self.loop.observe(
            records,
            {
                "type": "execution_result",
                "success": success,
                "note": f"gain={gain}",
            },
            source="prediction_observation",
        )
        return {
            "strategy": strategy_name,
            "situation": situation,
            "success": success,
        }

    def _recent_success_count(self, hid, limit=10):
        """최근 예측 중 성공한 개수 (사실 카운트, 선택에는 안 씀)."""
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
        """전략 진화 사이클.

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
                    kind="strategy", min_samples=5, limit=10
                )
                for d in declining:
                    name = d["strategy"]
                    hyps = self.store.find_matching(
                        kind="strategy",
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
            kind="strategy", status="suspect"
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
            kind="strategy", status="active"
        )
        spawned = 0
        for h in active_hyps:
            if not self._has_recent_success(h.id):
                continue
            current_situation = h.content.get("situation", "default")
            if current_situation != "default":
                continue
            new_situation = f"generalized_{h.content.get('strategy')}"
            existing = self.store.find_matching(
                kind="strategy",
                predicate=lambda c, s=new_situation, st=h.content.get("strategy"): (
                    c.get("situation") == s and c.get("strategy") == st
                ),
                status=None,
            )
            if existing:
                continue
            self.store.add_hypothesis(
                kind="strategy",
                content={
                    "situation": new_situation,
                    "strategy": h.content.get("strategy"),
                    "params": h.content.get("params", {}),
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

    def get_best_strategy(self):
        """최고 전략 조회.

        통계적 fitness 아님.
        활성 가설 중 최근 성공 이력이 있는 것 우선.
        """
        active = self.store.find_hypotheses(
            kind="strategy", status="active"
        )
        if not active:
            return None
        for h in active:
            if self._has_recent_success(h.id, limit=10):
                return {
                    "name": h.content.get("strategy"),
                    "situation": h.content.get("situation"),
                    "params": h.content.get("params", {}),
                    "fitness": self._recent_success_count(h.id, limit=10),
                }
        h = active[0]
        return {
            "name": h.content.get("strategy"),
            "situation": h.content.get("situation"),
            "params": h.content.get("params", {}),
            "fitness": 0,
        }

    def get_population_summary(self):
        """개체군 요약.

        fitness 필드는 호환성용으로 "최근 성공 예측 수"를 노출.
        """
        active = self.store.find_hypotheses(
            kind="strategy", status="active"
        )
        result = []
        for h in active:
            result.append({
                "name": h.content.get("strategy"),
                "situation": h.content.get("situation"),
                "params": h.content.get("params", {}),
                "fitness": self._recent_success_count(h.id, limit=10),
            })
        result.sort(key=lambda x: -x["fitness"])
        return result

    def get_strategy_by_name(self, name):
        hyps = self.store.find_matching(
            kind="strategy",
            predicate=lambda c, n=name: c.get("strategy") == n,
            status="active",
        )
        if not hyps:
            return None
        h = hyps[0]
        return {
            "name": h.content.get("strategy"),
            "situation": h.content.get("situation"),
            "params": h.content.get("params", {}),
        }

    def correct(self, strategy_name, success, params=None, situation="default"):
        """사용자 정정."""
        hyps = self.store.find_matching(
            kind="strategy",
            predicate=lambda c, n=strategy_name, s=situation: (
                c.get("strategy") == n and c.get("situation") == s
            ),
            status="active",
        )
        if not hyps:
            return {"corrected": False}
        records = self.loop.predict(hyps, {"situation": situation})
        self.loop.observe(
            records,
            {
                "type": "user_correction",
                "success": success,
                "params": params,
            },
            source="user_correction",
        )
        return {"corrected": True}

    def stats(self):
        hyps = self.store.find_hypotheses(kind="strategy")
        return {
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "suspect": sum(1 for h in hyps if h.status == "suspect"),
            "retired": sum(1 for h in hyps if h.status == "retired"),
            "best": self.get_best_strategy(),
            "evolution_cycles": len(self.evolution_history),
        }

    def close(self):
        if self._owns_store:
            self.store.close()
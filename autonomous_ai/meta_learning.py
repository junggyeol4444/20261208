"""Meta learning — 가설 기반 학습 방법 학습.

기존(통계): 전략별 attempts/success/avg_gain, 점수 = success_rate*0.7 + avg_gain*0.3
신규(가설): "상황 C에서 전략 S가 적합" 가설 → 예측 → 검증 → 수정

가설:
- kind="meta_strategy", content={"context": C, "strategy": S}

선택:
- 통계적 점수 아님. "최근 성공 이력이 있는 활성 가설"을 선택.
"""
import time

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class MetaPredictor(Predictor):
    """가설 "상황 C에서 전략 S가 적합"을 입력에 적용."""

    def predict(self, hypothesis, input_data):
        context = input_data.get("context", "default")
        hyp_context = hypothesis.content.get("context", "default")
        if hyp_context != context:
            return None
        return {
            "context": context,
            "strategy": hypothesis.content.get("strategy"),
            "applies": True,
        }


class MetaVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type in ("attempt_result", "user_correction"):
            return {
                "correct": bool(observation.get("success", False)),
                "evidence": {"note": observation.get("note", "")},
            }
        return {"correct": True, "evidence": None}


class MetaRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type == "attempt_result" and not obs.get("success", False):
            actions.append({
                "action": "suspect",
                "reason": "strategy failed in this context",
            })
        elif obs_type == "user_correction":
            if not obs.get("success", False):
                actions.append({
                    "action": "retire",
                    "reason": "user correction: strategy not appropriate",
                })

        return actions


class MetaLearner:
    """가설 기반 메타 학습."""

    BASE_STRATEGIES = [
        "web_search",
        "user_teaching",
        "local_files",
        "inference",
        "analogy",
        "dream",
    ]

    def __init__(self, hypothesis_store=None, **kwargs):
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            MetaPredictor(),
            MetaVerifier(),
            DirectBlameAssigner(),
            MetaRepairer(),
        )
        self.history = []
        self._init_population()

    def _init_population(self):
        for strategy in self.BASE_STRATEGIES:
            existing = self.store.find_matching(
                kind="meta_strategy",
                predicate=lambda c, s=strategy: c.get("strategy") == s,
                status=None,
            )
            if existing:
                continue
            self.store.add_hypothesis(
                kind="meta_strategy",
                content={"context": "default", "strategy": strategy},
                created_from={"source": "initialization"},
            )

    def record_attempt(self, strategy, success, gain=0.0,
                       context="default"):
        """학습 시도 기록 → 가설 검증."""
        hyps = self.store.find_matching(
            kind="meta_strategy",
            predicate=lambda c, s=strategy, ctx=context: (
                c.get("strategy") == s and c.get("context") == ctx
            ),
            status="active",
        )
        if not hyps:
            base = self.store.find_matching(
                kind="meta_strategy",
                predicate=lambda c, s=strategy: c.get("strategy") == s,
                status=None,
            )
            if base:
                self.store.add_hypothesis(
                    kind="meta_strategy",
                    content={"context": context, "strategy": strategy},
                    created_from={
                        "source": "context_specialization",
                        "from_hypothesis": base[0].id,
                    },
                )
                hyps = self.store.find_matching(
                    kind="meta_strategy",
                    predicate=lambda c, s=strategy, ctx=context: (
                        c.get("strategy") == s and c.get("context") == ctx
                    ),
                    status="active",
                )
            else:
                hyp = self.store.add_hypothesis(
                    kind="meta_strategy",
                    content={"context": context, "strategy": strategy},
                    created_from={"source": "new_strategy"},
                )
                hyps = [hyp]

        records = self.loop.predict(hyps, {"context": context})
        self.loop.observe(
            records,
            {
                "type": "attempt_result",
                "success": success,
                "note": f"gain={gain}",
            },
            source="prediction_observation",
        )
        self.history.append({
            "strategy": strategy,
            "context": context,
            "success": success,
            "gain": gain,
            "timestamp": int(time.time()),
        })
        return {
            "strategy": strategy,
            "context": context,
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

    def get_strategy_score(self, strategy, context="default"):
        """호환성: 최근 성공 예측 수 / 10 (0~1 스케일)."""
        hyps = self.store.find_matching(
            kind="meta_strategy",
            predicate=lambda c, s=strategy, ctx=context: (
                c.get("strategy") == s and c.get("context") == ctx
            ),
            status="active",
        )
        if not hyps:
            return 0.0
        count = self._recent_success_count(hyps[0].id, limit=10)
        return round(min(1.0, count / 10.0), 4)

    def best_strategy(self, context="default"):
        """최고 전략: 최근 성공 이력이 있는 활성 가설."""
        hyps = self.store.find_matching(
            kind="meta_strategy",
            predicate=lambda c, ctx=context: c.get("context") == ctx,
            status="active",
        )
        if not hyps:
            hyps = self.store.find_matching(
                kind="meta_strategy",
                predicate=lambda c: c.get("context") == "default",
                status="active",
            )
        if not hyps:
            return None
        for h in hyps:
            if self._has_recent_success(h.id, limit=5):
                return h.content.get("strategy")
        return hyps[0].content.get("strategy")

    def recommend_strategy(self, context=None):
        """상황에 맞는 전략 추천.

        하드코딩된 상황→전략 매핑 없음.
        컨텍스트별 활성 가설 중 최근 성공 이력이 있는 것.
        """
        ctx = context or "default"
        hyps = self.store.find_matching(
            kind="meta_strategy",
            predicate=lambda c, ctx=ctx: c.get("context") == ctx,
            status="active",
        )
        if hyps:
            for h in hyps:
                if self._has_recent_success(h.id, limit=5):
                    return h.content.get("strategy")
            return hyps[0].content.get("strategy")
        return self.best_strategy(context="default")

    def get_all_scores(self):
        """호환성: 활성 가설별 최근 성공 예측 수."""
        hyps = self.store.find_matching(
            kind="meta_strategy",
            predicate=lambda c: bool(c.get("strategy")),
            status="active",
        )
        result = {}
        for h in hyps:
            key = f"{h.content.get('context')}:{h.content.get('strategy')}"
            count = self._recent_success_count(h.id, limit=10)
            total = len(self.store.get_predictions(h.id, limit=10))
            result[key] = {
                "score": round(min(1.0, count / 10.0), 4),
                "attempts": total,
                "success_count": count,
            }
        return result

    def adapt_weights(self):
        """호환성: 활성 가설 중 최근 성공 이력 있는 것/없는 것."""
        hyps = self.store.find_matching(
            kind="meta_strategy",
            predicate=lambda c: bool(c.get("strategy")),
            status="active",
        )
        with_success = []
        without_success = []
        for h in hyps:
            item = {
                "context": h.content.get("context"),
                "strategy": h.content.get("strategy"),
                "success_count": self._recent_success_count(h.id, limit=10),
            }
            if item["success_count"] > 0:
                with_success.append(item)
            else:
                without_success.append(item)
        return {
            "top": with_success[:2],
            "bottom": without_success[-2:],
        }

    def correct(self, strategy, success, context="default"):
        """사용자 정정."""
        hyps = self.store.find_matching(
            kind="meta_strategy",
            predicate=lambda c, s=strategy, ctx=context: (
                c.get("strategy") == s and c.get("context") == ctx
            ),
            status="active",
        )
        if not hyps:
            return {"corrected": False}
        records = self.loop.predict(hyps, {"context": context})
        self.loop.observe(
            records,
            {"type": "user_correction", "success": success},
            source="user_correction",
        )
        return {"corrected": True}

    def stats(self):
        hyps = self.store.find_hypotheses(kind="meta_strategy")
        return {
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "suspect": sum(1 for h in hyps if h.status == "suspect"),
            "retired": sum(1 for h in hyps if h.status == "retired"),
            "total_attempts": len(self.history),
            "best_strategy": self.best_strategy(),
            "scores": self.get_all_scores(),
        }

    def close(self):
        if self._owns_store:
            self.store.close()
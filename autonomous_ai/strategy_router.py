"""Strategy router — 답변 파이프라인 라우팅 전략.

ReasoningEvolution의 추천 전략과 IntuitionEngine의 빠른 판단을
사용해 답변 시도 순서를 동적으로 결정한다.

핵심: 학습이 실제 답변 행동을 바꾸도록 하는 마지막 고리.
- 이전에 성공한 전략 → 우선 시도
- 이전에 실패한 전략 → 후순위
- 질문 유형별 최적 전략 사용
"""
import time


class StrategyRouter:
    """답변 파이프라인 라우팅 전략."""

    # 전략 이름 → 우선 시도할 답변 함수
    STRATEGY_PRIORITY = {
        "direct_fact": [
            "_answer_from_qa",
            "_answer_from_knowledge",
        ],
        "transitive_is_a": [
            "_answer_from_knowledge",
            "_answer_from_multi_hop",
        ],
        "inheritance_has": [
            "_answer_from_knowledge",
            "_answer_from_multi_hop",
        ],
        "causal_chain": [
            "_answer_from_causal",
            "_answer_from_multi_hop",
        ],
        "multi_hop": [
            "_answer_from_multi_hop",
            "_answer_from_knowledge",
        ],
        "analogy": [
            "_answer_from_metaphor",
            "_answer_from_creativity",
        ],
        "deduction": [
            "_answer_from_knowledge",
            "_answer_from_qa_engine",
        ],
        "counterfactual": [
            "_answer_from_causal",
            "_answer_from_world",
        ],
    }

    # 전체 답변 함수 (기본 순서)
    ALL_ANSWER_FUNCTIONS = [
        "_answer_from_qa",
        "_answer_from_knowledge",
        "_answer_from_causal",
        "_answer_from_multi_hop",
        "_answer_from_metaphor",
        "_answer_from_world",
        "_answer_from_curriculum",
        "_answer_from_creativity",
        "_answer_from_wisdom",
        "_answer_from_procedural",
        "_answer_from_qa_engine",
    ]

    def __init__(self, jarvis_ref):
        self.jarvis = jarvis_ref
        self.routing_log = []

    def get_try_order(self, query):
        """답변 시도 순서와 사용된 전략을 반환.

        Returns:
            (order: list[str], strategy_name: str)
        """
        query_type = self._classify(query)

        # 1. ReasoningEvolution 추천
        strategy_name = "direct_fact"
        try:
            strategy = self.jarvis.reasoning_evolution.recommend_strategy(
                query_type
            )
            if strategy:
                strategy_name = strategy.get("name", "direct_fact")
        except Exception:
            pass

        # 2. IntuitionEngine 빠른 판단
        intuition_judgment = None
        try:
            intuition = self.jarvis.intuition.quick_judge(query)
            intuition_judgment = intuition.get("judgment")
        except Exception:
            pass

        # 3. 우선순위 결정
        priority = list(self.STRATEGY_PRIORITY.get(strategy_name, []))

        # 직관이 question이면 QA 엔진 우선
        if intuition_judgment == "question":
            if "_answer_from_qa_engine" not in priority:
                priority.insert(0, "_answer_from_qa_engine")

        # 4. 전체 순서 구성 (중복 제거)
        order = []
        for fn in priority:
            if fn in self.ALL_ANSWER_FUNCTIONS and fn not in order:
                order.append(fn)
        for fn in self.ALL_ANSWER_FUNCTIONS:
            if fn not in order:
                order.append(fn)

        self.routing_log.append({
            "query": query[:100],
            "query_type": query_type,
            "strategy": strategy_name,
            "intuition": intuition_judgment,
            "order": order,
            "timestamp": int(time.time()),
        })

        return order, strategy_name

    def _classify(self, query):
        """질문 유형 분류."""
        if "?" not in query:
            return "statement"
        try:
            return self.jarvis.qa.classify_question(query)
        except Exception:
            return "general"

    def stats(self):
        return {
            "total_routings": len(self.routing_log),
            "recent": self.routing_log[-1] if self.routing_log else None,
        }
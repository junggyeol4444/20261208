"""Memory consolidation — 가설 기반 의미 기억 통합.

기존(통계): 토픽 카운트 ≥ 3 → 개념 승격
신규(가설): "토픽 T는 반복 주제" 가설 → 예측 → 검증 → 수정

가설 생성:
- 구조적 관찰: 여러 에피소드에 같은 토픽이 등장

검증:
- 구조적 관련성: T를 언급한 에피소드들이 실제로 관련 있는가
  (다른 토픽 공유, 같은 사용자, 인과 연결 등)

망각 없음. 원본 에피소드는 그대로 유지.
"""
import json
import time
from collections import defaultdict

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class TopicPredictor(Predictor):
    """가설 "토픽 T는 반복 주제"를 에피소드에 적용."""

    def predict(self, hypothesis, input_data):
        topic = hypothesis.content.get("topic")
        if not topic:
            return None
        episodes = input_data.get("episodes", [])
        matching = []
        for ep in episodes:
            try:
                topics = json.loads(ep.get("topics") or "[]")
            except Exception:
                topics = []
            if topic in topics:
                matching.append(ep.get("id"))
        return {
            "topic": topic,
            "matching_episodes": matching,
            "applies": len(matching) > 0,
        }


class TopicVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "structural_relatedness":
            return {
                "correct": bool(observation.get("related", False)),
                "evidence": observation.get("evidence"),
            }
        if obs_type == "user_correction":
            return {
                "correct": bool(observation.get("is_theme", False)),
                "evidence": {"note": "user correction"},
            }
        return {"correct": True, "evidence": None}


class TopicRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type == "structural_relatedness":
            if not obs.get("related", False):
                actions.append({
                    "action": "retire",
                    "reason": "episodes mentioning topic are not structurally related",
                })
        elif obs_type == "user_correction":
            if not obs.get("is_theme", False):
                actions.append({
                    "action": "retire",
                    "reason": "user says not a recurring theme",
                })

        return actions


class ConsolidationEngine:
    """가설 기반 기억 통합 엔진."""

    def __init__(self, episodic, knowledge, graph,
                 hypothesis_store=None, **kwargs):
        self.episodic = episodic
        self.knowledge = knowledge
        self.graph = graph
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            TopicPredictor(),
            TopicVerifier(),
            DirectBlameAssigner(),
            TopicRepairer(),
        )

    def _collect_topics(self, episodes):
        """에피소드에서 토픽별 등장 에피소드 수집."""
        topic_episodes = defaultdict(list)
        for ep in episodes:
            try:
                topics = json.loads(ep.get("topics") or "[]")
            except Exception:
                topics = []
            for t in topics:
                if t and len(t) >= 2:
                    topic_episodes[t].append(ep)
        return topic_episodes

    def _verify_structural_relatedness(self, topic, episodes):
        """구조적 관련성 검증.

        T를 언급한 에피소드들이 실제로 관련 있는가:
        - 다른 토픽을 공유하는가
        - 같은 사용자가 언급했는가
        - 인과적으로 연결되는가 (causal 그래프가 있으면)
        """
        if len(episodes) < 2:
            return {
                "related": False,
                "evidence": {"episode_count": len(episodes)},
            }

        # 에피소드들의 토픽 집합
        ep_topics = []
        for ep in episodes:
            try:
                topics = set(json.loads(ep.get("topics") or "[]"))
            except Exception:
                topics = set()
            topics.discard(topic)
            ep_topics.append(topics)

        # 다른 토픽 공유 여부
        shared_other_topics = set()
        for i in range(len(ep_topics)):
            for j in range(i + 1, len(ep_topics)):
                shared_other_topics |= (ep_topics[i] & ep_topics[j])

        if shared_other_topics:
            return {
                "related": True,
                "evidence": {
                    "shared_topics": list(shared_other_topics)[:5],
                    "episode_count": len(episodes),
                },
            }

        # 같은 사용자 여부
        users = set()
        for ep in episodes:
            u = ep.get("user_id")
            if u:
                users.add(u)
        if len(users) == 1 and len(episodes) >= 2:
            return {
                "related": True,
                "evidence": {
                    "same_user": list(users)[0],
                    "episode_count": len(episodes),
                },
            }

        return {
            "related": False,
            "evidence": {
                "episode_count": len(episodes),
                "note": "no structural connection between episodes",
            },
        }

    def consolidate(self, min_occurrences=3):
        """에피소드에서 반복 패턴 추출 (삭제 없음).

        min_occurrences 인자는 호환성용. 통계로는 쓰지 않음.
        구조적 관련성 검증으로만 개념 승격.
        """
        episodes = self.episodic.recall_recent(limit=100)
        if not episodes:
            return {
                "consolidated": 0,
                "episodes_processed": 0,
                "top_topics": [],
            }

        topic_episodes = self._collect_topics(episodes)
        consolidated = 0
        promoted_topics = []

        for topic, eps in topic_episodes.items():
            # 구조적 기준: 서로 다른 에피소드 2개 이상
            if len(eps) < 2:
                continue

            relatedness = self._verify_structural_relatedness(topic, eps)
            if not relatedness["related"]:
                continue

            # 가설 조회/생성
            hyps = self.store.find_matching(
                kind="recurring_topic",
                predicate=lambda c, t=topic: c.get("topic") == t,
                status="active",
            )
            if not hyps:
                hyp = self.store.add_hypothesis(
                    kind="recurring_topic",
                    content={"topic": topic},
                    created_from={
                        "source": "structural_relatedness",
                        "evidence": relatedness["evidence"],
                    },
                )
                hyps = [hyp]

            records = self.loop.predict(hyps, {"episodes": eps})
            self.loop.observe(
                records,
                {
                    "type": "structural_relatedness",
                    "related": relatedness["related"],
                    "evidence": relatedness["evidence"],
                },
                source="self_consistency",
            )

            self.knowledge.add_concept(topic, kind="frequent_topic")
            consolidated += 1
            promoted_topics.append({
                "topic": topic,
                "episode_count": len(eps),
                "evidence": relatedness["evidence"],
            })

        return {
            "consolidated": consolidated,
            "episodes_processed": len(episodes),
            "top_topics": [(t["topic"], t["episode_count"]) for t in promoted_topics[:10]],
            "promoted": promoted_topics,
        }

    def correct(self, topic, is_theme=True):
        """사용자 정정: T는 반복 주제다/아니다."""
        hyps = self.store.find_matching(
            kind="recurring_topic",
            predicate=lambda c, t=topic: c.get("topic") == t,
            status="active",
        )
        if is_theme:
            if hyps:
                records = self.loop.predict(hyps, {"episodes": []})
                self.loop.observe(
                    records,
                    {"type": "user_correction", "is_theme": True},
                    source="user_correction",
                )
            else:
                self.store.add_hypothesis(
                    kind="recurring_topic",
                    content={"topic": topic},
                    created_from={"source": "user_correction"},
                )
            self.knowledge.add_concept(topic, kind="frequent_topic")
        else:
            if hyps:
                records = self.loop.predict(hyps, {"episodes": []})
                self.loop.observe(
                    records,
                    {"type": "user_correction", "is_theme": False},
                    source="user_correction",
                )
        return {"corrected": True, "topic": topic, "is_theme": is_theme}

    def sleep_cycle(self):
        """수면 사이클: 통합만 (감쇠 없음)."""
        result = self.consolidate()
        return {
            "consolidated": result["consolidated"],
            "episodes_processed": result["episodes_processed"],
            "timestamp": int(time.time()),
        }

    def stats(self):
        hyps = self.store.find_hypotheses(kind="recurring_topic")
        return {
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "suspect": sum(1 for h in hyps if h.status == "suspect"),
            "retired": sum(1 for h in hyps if h.status == "retired"),
        }

    def close(self):
        if self._owns_store:
            self.store.close()
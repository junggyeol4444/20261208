"""Collaboration — 협력 프로토콜 (역할 분담·합의 도출·신뢰 구축).

다중 에이전트가 협력하는 방법:
- 역할 분담 (누가 무엇을 잘하는지)
- 합의 도출 (다수결, 신뢰도 가중)
- 신뢰 구축 (성공/실패 이력)
- 위임 (잘하는 에이전트에게 맡김)
- 협력 학습 (함께 배우기)
"""
import time
from collections import defaultdict


class TrustRecord:
    """에이전트 간 신뢰 기록."""

    def __init__(self):
        self.trust = defaultdict(lambda: defaultdict(float))  # (a, b) -> 신뢰도
        self.interactions = defaultdict(int)  # (a, b) -> 상호작용 수
        self.successes = defaultdict(int)

    def record_interaction(self, agent_a, agent_b, success=True):
        """상호작용 기록."""
        key = (agent_a, agent_b)
        self.interactions[key] += 1
        if success:
            self.successes[key] += 1

        # 신뢰도 업데이트 (성공률 기반)
        total = self.interactions[key]
        succ = self.successes[key]
        new_trust = succ / max(1, total)
        self.trust[agent_a][agent_b] = round(new_trust, 3)
        return {
            "trust": new_trust,
            "interactions": total,
            "successes": succ,
        }

    def get_trust(self, agent_a, agent_b):
        """신뢰도 조회."""
        return self.trust[agent_a].get(agent_b, 0.5)

    def get_all_trust(self, agent_a):
        """에이전트가 다른 에이전트에게 갖는 신뢰."""
        return dict(self.trust[agent_a])

    def to_dict(self):
        return {
            "trust": {a: dict(b) for a, b in self.trust.items()},
            "interactions": {f"{a}->{b}": c for (a, b), c in self.interactions.items()},
            "successes": {f"{a}->{b}": c for (a, b), c in self.successes.items()},
        }


class RoleAssignment:
    """역할 분담."""

    def __init__(self):
        self.roles = {}  # agent_id -> role
        self.specialties = defaultdict(list)  # agent_id -> [specialty]
        self.performance = defaultdict(lambda: defaultdict(float))  # agent -> task_type -> 성공률

    def assign_role(self, agent_id, role):
        """역할 할당."""
        self.roles[agent_id] = role
        return {"agent": agent_id, "role": role}

    def add_specialty(self, agent_id, specialty):
        """전문 분야 추가."""
        if specialty not in self.specialties[agent_id]:
            self.specialties[agent_id].append(specialty)
        return {"agent": agent_id, "specialty": specialty}

    def record_performance(self, agent_id, task_type, success):
        """성과 기록."""
        key = (agent_id, task_type)
        perf = self.performance[agent_id]
        current = perf.get(task_type, 0.5)
        # 이동 평균
        new_perf = current * 0.7 + (1.0 if success else 0.0) * 0.3
        perf[task_type] = round(new_perf, 3)
        return {"agent": agent_id, "task_type": task_type, "performance": new_perf}

    def best_agent_for(self, task_type, agent_ids=None):
        """특정 작업에 가장 적합한 에이전트."""
        if agent_ids is None:
            agent_ids = list(self.roles.keys())

        scored = []
        for aid in agent_ids:
            perf = self.performance[aid].get(task_type, 0.5)
            scored.append((perf, aid))

        scored.sort(reverse=True)
        if scored:
            return {
                "agent": scored[0][1],
                "performance": scored[0][0],
                "task_type": task_type,
            }
        return None

    def get_agent_profile(self, agent_id):
        """에이전트 프로필."""
        return {
            "agent": agent_id,
            "role": self.roles.get(agent_id),
            "specialties": list(self.specialties.get(agent_id, [])),
            "performance": dict(self.performance.get(agent_id, {})),
        }

    def to_dict(self):
        return {
            "roles": dict(self.roles),
            "specialties": {a: list(s) for a, s in self.specialties.items()},
            "performance": {
                a: dict(p) for a, p in self.performance.items()
            },
        }


class ConsensusBuilder:
    """합의 도출."""

    def __init__(self, trust_record=None):
        self.trust_record = trust_record
        self.consensus_log = []

    def majority_vote(self, responses):
        """다수결."""
        if not responses:
            return None

        from collections import Counter
        votes = Counter(responses.values())
        top = votes.most_common(1)[0]
        return {
            "method": "majority",
            "winner": top[0],
            "votes": top[1],
            "total": len(responses),
            "agreement": round(top[1] / len(responses), 3),
        }

    def weighted_vote(self, responses, weights=None):
        """가중 투표 (신뢰도 기반)."""
        if not responses:
            return None

        scores = defaultdict(float)
        for agent, response in responses.items():
            weight = 1.0
            if weights and agent in weights:
                weight = weights[agent]
            elif self.trust_record:
                # 평균 신뢰도
                trusts = self.trust_record.get_all_trust(agent)
                if trusts:
                    weight = sum(trusts.values()) / len(trusts)
            scores[response] += weight

        if not scores:
            return None

        winner = max(scores.items(), key=lambda x: x[1])
        total = sum(scores.values())
        return {
            "method": "weighted",
            "winner": winner[0],
            "score": round(winner[1], 3),
            "total_score": round(total, 3),
            "agreement": round(winner[1] / max(1, total), 3),
        }

    def confidence_weighted(self, responses_with_confidence):
        """신뢰도 가중 합의.

        responses_with_confidence: {agent: {"response": str, "confidence": float}}
        """
        if not responses_with_confidence:
            return None

        scores = defaultdict(float)
        for agent, data in responses_with_confidence.items():
            response = data.get("response", "")
            confidence = data.get("confidence", 0.5)
            scores[response] += confidence

        if not scores:
            return None

        winner = max(scores.items(), key=lambda x: x[1])
        total = sum(scores.values())
        return {
            "method": "confidence_weighted",
            "winner": winner[0],
            "score": round(winner[1], 3),
            "total_score": round(total, 3),
            "agreement": round(winner[1] / max(1, total), 3),
        }

    def build_consensus(self, responses, method="majority", **kwargs):
        """합의 도출 (방법 선택)."""
        if method == "majority":
            result = self.majority_vote(responses)
        elif method == "weighted":
            result = self.weighted_vote(responses, **kwargs)
        elif method == "confidence":
            result = self.confidence_weighted(responses)
        else:
            result = self.majority_vote(responses)

        if result:
            result["timestamp"] = int(time.time())
            self.consensus_log.append(result)
        return result

    def stats(self):
        return {
            "total_consensuses": len(self.consensus_log),
            "recent": self.consensus_log[-1] if self.consensus_log else None,
        }


class CollaborationManager:
    """협력 관리자: 역할·신뢰·합의 통합."""

    def __init__(self, multi_agent_system=None):
        self.mas = multi_agent_system
        self.trust = TrustRecord()
        self.roles = RoleAssignment()
        self.consensus = ConsensusBuilder(trust_record=self.trust)
        self.collaboration_log = []

    # ============================================================
    # 1. 에이전트 등록 + 역할 할당
    # ============================================================

    def register_agent(self, agent_id, role="general", specialties=None):
        """에이전트 등록 + 역할 할당."""
        self.roles.assign_role(agent_id, role)
        if specialties:
            for s in specialties:
                self.roles.add_specialty(agent_id, s)
        return {
            "agent": agent_id,
            "role": role,
            "specialties": specialties or [],
        }

    # ============================================================
    # 2. 위임 (Delegation)
    # ============================================================

    def delegate(self, task_type, task_content, agent_ids=None):
        """작업을 가장 적합한 에이전트에게 위임."""
        best = self.roles.best_agent_for(task_type, agent_ids=agent_ids)
        if not best:
            return {"delegated": False, "reason": "적합한 에이전트 없음"}

        agent_id = best["agent"]
        result = {
            "delegated": True,
            "agent": agent_id,
            "task_type": task_type,
            "task_content": task_content,
            "expected_performance": best["performance"],
            "timestamp": int(time.time()),
        }

        # 실제 실행 (MAS가 있으면)
        if self.mas and agent_id in self.mas.agents:
            agent = self.mas.agents[agent_id]
            try:
                response = agent.jarvis.respond(task_content)
                result["response"] = response.get("text", "")
                result["success"] = response.get("type") != "unknown"
                # 성과 기록
                self.roles.record_performance(
                    agent_id, task_type, result["success"]
                )
            except Exception as e:
                result["error"] = str(e)
                result["success"] = False

        self.collaboration_log.append(result)
        return result

    # ============================================================
    # 3. 협력 (Collaborate)
    # ============================================================

    def collaborate(self, task_content, agent_ids=None, method="majority"):
        """여러 에이전트가 협력해 답변."""
        if agent_ids is None:
            agent_ids = list(self.roles.roles.keys())

        if not agent_ids:
            return {"collaborated": False, "reason": "에이전트 없음"}

        responses = {}
        responses_with_conf = {}

        for aid in agent_ids:
            if self.mas and aid in self.mas.agents:
                agent = self.mas.agents[aid]
                try:
                    r = agent.jarvis.respond(task_content)
                    text = r.get("text", "")
                    rtype = r.get("type", "unknown")

                    responses[aid] = text
                    # 신뢰도 추정
                    confidence = 0.8 if rtype != "unknown" else 0.2
                    responses_with_conf[aid] = {
                        "response": text,
                        "confidence": confidence,
                    }
                except Exception as e:
                    responses[aid] = f"(오류: {e})"

        # 합의 도출
        if method == "confidence":
            consensus = self.consensus.build_consensus(
                responses_with_conf, method="confidence"
            )
        else:
            consensus = self.consensus.build_consensus(
                responses, method=method
            )

        # 신뢰 업데이트 (합의에 동의한 에이전트)
        if consensus:
            winner = consensus.get("winner")
            for aid, resp in responses.items():
                agreed = (resp == winner)
                self.trust.record_interaction("system", aid, success=agreed)

        result = {
            "collaborated": True,
            "task": task_content,
            "responses": responses,
            "consensus": consensus,
            "method": method,
            "timestamp": int(time.time()),
        }
        self.collaboration_log.append(result)
        return result

    # ============================================================
    # 4. 협력 학습 (Collaborative learning)
    # ============================================================

    def collaborative_learning(self, topic, agent_ids=None):
        """여러 에이전트가 함께 학습."""
        if agent_ids is None:
            agent_ids = list(self.roles.roles.keys())

        results = {}
        for aid in agent_ids:
            if self.mas and aid in self.mas.agents:
                agent = self.mas.agents[aid]
                try:
                    r = agent.jarvis.autonomy.run_cycle(topic=topic)
                    results[aid] = {
                        "collected": r.get("collected", 0),
                        "facts": r.get("facts_extracted", 0),
                    }
                except Exception as e:
                    results[aid] = {"error": str(e)}

        total_facts = sum(
            r.get("facts", 0) for r in results.values()
            if isinstance(r, dict)
        )

        return {
            "topic": topic,
            "results": results,
            "total_facts": total_facts,
            "agent_count": len(results),
            "timestamp": int(time.time()),
        }

    # ============================================================
    # 5. 신뢰 조회
    # ============================================================

    def get_trust_network(self):
        """신뢰 네트워크."""
        return self.trust.to_dict()

    def get_most_trusted(self, limit=5):
        """가장 신뢰받는 에이전트."""
        agent_trust = defaultdict(float)
        agent_count = defaultdict(int)

        for a, trusts in self.trust.trust.items():
            for b, t in trusts.items():
                agent_trust[b] += t
                agent_count[b] += 1

        avg_trust = {
            a: agent_trust[a] / max(1, agent_count[a])
            for a in agent_trust
        }
        ranked = sorted(avg_trust.items(), key=lambda x: -x[1])
        return [
            {"agent": a, "avg_trust": round(t, 3)}
            for a, t in ranked[:limit]
        ]

    # ============================================================
    # 6. 통계
    # ============================================================

    def stats(self):
        return {
            "total_agents": len(self.roles.roles),
            "total_collaborations": len(self.collaboration_log),
            "total_consensuses": len(self.consensus.consensus_log),
            "trust_network_size": sum(
                len(t) for t in self.trust.trust.values()
            ),
            "most_trusted": self.get_most_trusted(limit=3),
            "recent": (
                self.collaboration_log[-1] if self.collaboration_log else None
            ),
        }
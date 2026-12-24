"""Social reasoning — 다른 사람의 마음 이해 (Theory of Mind)."""
import time


class SocialReasoner:
    """사회적 추론: 다른 에이전트의 믿음/의도 이해."""

    def __init__(self, knowledge, episodic=None):
        self.knowledge = knowledge
        self.episodic = episodic
        self.agents = {}  # agent_name -> {beliefs, intentions, knowledge}
        self.interactions = []

    def register_agent(self, name, description=None):
        """새 에이전트 등록."""
        if name not in self.agents:
            self.agents[name] = {
                "name": name,
                "description": description,
                "beliefs": {},  # agent가 믿는 것
                "intentions": [],  # agent의 의도
                "known_facts": set(),
                "first_seen": int(time.time()),
            }
        return self.agents[name]

    def attribute_belief(self, agent, subject, predicate, obj, confidence=0.7):
        """에이전트의 믿음 귀속: '철수는 사과가 빨갛다고 믿는다'."""
        self.register_agent(agent)
        key = f"{subject}:{predicate}:{obj}"
        self.agents[agent]["beliefs"][key] = {
            "subject": subject,
            "predicate": predicate,
            "object": obj,
            "confidence": confidence,
            "timestamp": int(time.time()),
        }
        return {"agent": agent, "belief": key}

    def attribute_intention(self, agent, intention, priority=0.5):
        """에이전트의 의도 귀속."""
        self.register_agent(agent)
        self.agents[agent]["intentions"].append({
            "intention": intention,
            "priority": priority,
            "timestamp": int(time.time()),
        })
        return {"agent": agent, "intention": intention}

    def get_agent_beliefs(self, agent):
        """에이전트의 믿음 조회."""
        if agent not in self.agents:
            return []
        return list(self.agents[agent]["beliefs"].values())

    def get_agent_intentions(self, agent):
        """에이전트의 의도 조회."""
        if agent not in self.agents:
            return []
        return self.agents[agent]["intentions"]

    def predict_action(self, agent, context):
        """에이전트의 행동 예측."""
        if agent not in self.agents:
            return {"prediction": None, "reason": "unknown agent"}

        intentions = self.agents[agent]["intentions"]
        if not intentions:
            return {"prediction": None, "reason": "no intentions"}

        # 가장 높은 우선순위 의도
        top = max(intentions, key=lambda x: x["priority"])
        return {
            "prediction": top["intention"],
            "confidence": top["priority"],
            "reason": f"{agent}의 주요 의도",
        }

    def detect_deception(self, agent, claimed_fact):
        """에이전트의 거짓말 감지 (간단)."""
        if agent not in self.agents:
            return {"deceptive": False, "reason": "unknown agent"}

        # 실제 지식과 비교
        parts = claimed_fact.split(":")
        if len(parts) != 3:
            return {"deceptive": False, "reason": "invalid format"}

        subject, predicate, obj = parts
        real_facts = self.knowledge.query_facts(
            subject=subject, predicate=predicate, obj=obj
        )
        if not real_facts:
            return {
                "deceptive": True,
                "reason": f"'{claimed_fact}'는 실제 지식에 없다",
            }
        return {"deceptive": False, "reason": "실제 지식과 일치"}

    def record_interaction(self, agent, action, result):
        """상호작용 기록."""
        self.interactions.append({
            "agent": agent,
            "action": action,
            "result": result,
            "timestamp": int(time.time()),
        })

    def stats(self):
        return {
            "total_agents": len(self.agents),
            "total_interactions": len(self.interactions),
            "agents": list(self.agents.keys()),
        }
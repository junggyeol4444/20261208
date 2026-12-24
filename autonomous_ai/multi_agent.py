"""Multi-agent — 다중 에이전트 협력."""
import time


class Agent:
    """단일 에이전트 (Jarvis 래퍼)."""

    def __init__(self, agent_id, jarvis_ref, role="general"):
        self.agent_id = agent_id
        self.jarvis = jarvis_ref
        self.role = role
        self.message_inbox = []
        self.message_outbox = []
        self.created_at = int(time.time())

    def send_message(self, recipient_id, content, message_type="info"):
        """메시지 전송."""
        msg = {
            "from": self.agent_id,
            "to": recipient_id,
            "content": content,
            "type": message_type,
            "timestamp": int(time.time()),
        }
        self.message_outbox.append(msg)
        return msg

    def receive_message(self, msg):
        """메시지 수신."""
        self.message_inbox.append(msg)
        return msg

    def process_inbox(self):
        """받은 메시지 처리."""
        results = []
        for msg in self.message_inbox:
            content = msg.get("content", "")
            if not content:
                continue
            try:
                response = self.jarvis.respond(content)
                results.append({
                    "from": msg["from"],
                    "input": content,
                    "response": response.get("text", ""),
                })
            except Exception as e:
                results.append({"error": str(e)})
        self.message_inbox = []
        return results


class MultiAgentSystem:
    """다중 에이전트 시스템: 협력 학습."""

    def __init__(self):
        self.agents = {}
        self.shared_knowledge = []
        self.message_log = []

    def register_agent(self, agent_id, jarvis_ref, role="general"):
        """에이전트 등록."""
        agent = Agent(agent_id, jarvis_ref, role=role)
        self.agents[agent_id] = agent
        return agent

    def broadcast(self, sender_id, content, message_type="info"):
        """모든 에이전트에게 메시지."""
        sender = self.agents.get(sender_id)
        if not sender:
            return {"error": "sender not found"}

        sent = []
        for aid, agent in self.agents.items():
            if aid == sender_id:
                continue
            msg = sender.send_message(aid, content, message_type)
            agent.receive_message(msg)
            sent.append(msg)
            self.message_log.append(msg)

        return {"sent": len(sent), "messages": sent}

    def collaborate(self, topic, agent_ids=None):
        """협력: 여러 에이전트가 같은 주제에 대해 답변."""
        if agent_ids is None:
            agent_ids = list(self.agents.keys())

        responses = {}
        for aid in agent_ids:
            agent = self.agents.get(aid)
            if not agent:
                continue
            try:
                r = agent.jarvis.respond(topic)
                responses[aid] = {
                    "text": r.get("text", ""),
                    "type": r.get("type", "unknown"),
                }
            except Exception as e:
                responses[aid] = {"error": str(e)}

        consensus = self._find_consensus(responses)
        return {
            "topic": topic,
            "responses": responses,
            "consensus": consensus,
        }

    def _find_consensus(self, responses):
        """응답 합의 도출."""
        types = [r.get("type") for r in responses.values() if "type" in r]
        if not types:
            return None

        from collections import Counter
        most_common = Counter(types).most_common(1)
        if most_common:
            return {
                "agreed_type": most_common[0][0],
                "agreement_count": most_common[0][1],
                "total": len(types),
            }
        return None

    def share_knowledge(self, sender_id, facts):
        """지식 공유: sender의 사실을 모든 에이전트에게."""
        sender = self.agents.get(sender_id)
        if not sender:
            return {"error": "sender not found"}

        shared = 0
        for fact in facts:
            for aid, agent in self.agents.items():
                if aid == sender_id:
                    continue
                try:
                    agent.jarvis.knowledge.add_fact(
                        fact["subject"], fact["predicate"], fact["object"],
                        source=f"shared_from_{sender_id}",
                        confidence=fact.get("confidence", 0.7),
                    )
                    shared += 1
                except Exception:
                    pass

        return {"shared": shared}

    def collective_learning(self, topic):
        """집단 학습: 모든 에이전트가 같은 주제 학습."""
        results = {}
        for aid, agent in self.agents.items():
            try:
                r = agent.jarvis.autonomy.run_cycle(topic=topic)
                results[aid] = {
                    "collected": r.get("collected", 0),
                    "facts": r.get("facts_extracted", 0),
                }
            except Exception as e:
                results[aid] = {"error": str(e)}

        return {
            "topic": topic,
            "results": results,
            "total_facts": sum(
                r.get("facts", 0) for r in results.values()
                if isinstance(r, dict)
            ),
        }

    def stats(self):
        return {
            "total_agents": len(self.agents),
            "agent_ids": list(self.agents.keys()),
            "total_messages": len(self.message_log),
        }
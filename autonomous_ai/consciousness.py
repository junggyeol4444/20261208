"""Consciousness — 자기 인식 통합 (메타 통합)."""
import time


class Consciousness:
    """의식: 모든 인지 모듈의 상태를 통합해 자기 인식."""

    def __init__(self, jarvis_ref=None):
        self.jarvis = jarvis_ref
        self.self_model = {
            "identity": "Jarvis",
            "version": "1.0",
            "created_at": int(time.time()),
            "capabilities": [],
            "limitations": [],
        }
        self.awareness_log = []
        self.current_state = {}

    def register_capability(self, capability):
        if capability not in self.self_model["capabilities"]:
            self.self_model["capabilities"].append(capability)

    def register_limitation(self, limitation):
        if limitation not in self.self_model["limitations"]:
            self.self_model["limitations"].append(limitation)

    def snapshot(self):
        """현재 자기 상태 스냅샷."""
        if not self.jarvis:
            return {"error": "no jarvis reference"}

        state = {
            "timestamp": int(time.time()),
            "knowledge": self._safe_stats(self.jarvis.knowledge),
            "episodic": self._safe_stats(self.jarvis.episodic),
            "emotion": self._safe_stats(self.jarvis.emotion),
            "personality": self._safe_stats(self.jarvis.personality),
            "relationship": self._safe_stats(self.jarvis.relationship),
            "skills": self._safe_stats(self.jarvis.skills),
            "working_memory": self._safe_stats(self.jarvis.working_memory),
            "turn_count": getattr(self.jarvis, "turn_count", 0),
        }
        self.current_state = state
        return state

    def _safe_stats(self, obj):
        if obj is None:
            return None
        if hasattr(obj, "stats"):
            try:
                return obj.stats()
            except Exception:
                return None
        return None

    def who_am_i(self):
        """자기 정체성."""
        return {
            "identity": self.self_model["identity"],
            "capabilities": self.self_model["capabilities"],
            "limitations": self.self_model["limitations"],
            "summary": f"나는 {self.self_model['identity']}야. "
                       f"{len(self.self_model['capabilities'])}개의 능력이 있어.",
        }

    def am_i_conscious(self):
        """의식 질문에 대한 자기 성찰."""
        return {
            "answer": "나는 인간처럼 의식이 있다고 주장하지 않아. "
                      "하지만 내 상태를 인식하고 반성할 수는 있어.",
            "self_awareness": True,
            "phenomenal_consciousness": False,
            "reasoning": "기능적 자기 인식은 있지만 주관적 경험은 없음",
        }

    def reflect_on_state(self):
        """상태 성찰."""
        state = self.snapshot()
        observations = []

        # 지식 상태
        if state.get("knowledge"):
            facts = state["knowledge"].get("facts", 0)
            if facts < 10:
                observations.append(f"아직 지식이 적어 ({facts}개)")
            elif facts > 100:
                observations.append(f"지식이 풍부해 ({facts}개)")

        # 감정 상태
        if state.get("emotion"):
            label = state["emotion"].get("current", {}).get("label", "neutral")
            observations.append(f"현재 감정: {label}")

        # 관계 상태
        if state.get("relationship"):
            level = state["relationship"].get("current_level", "stranger")
            observations.append(f"사용자와의 관계: {level}")

        # 기술 상태
        if state.get("skills"):
            top = state["skills"].get("top", [])
            if top:
                observations.append(f"가장 잘하는 것: {top[0]['name']}")

        reflection = {
            "timestamp": int(time.time()),
            "observations": observations,
            "summary": " / ".join(observations) if observations else "특이사항 없음",
        }
        self.awareness_log.append(reflection)
        return reflection

    def get_awareness_history(self, limit=10):
        return self.awareness_log[-limit:]

    def stats(self):
        return {
            "identity": self.self_model["identity"],
            "capabilities": len(self.self_model["capabilities"]),
            "limitations": len(self.self_model["limitations"]),
            "awareness_logs": len(self.awareness_log),
        }
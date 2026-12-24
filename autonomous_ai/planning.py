"""Planning — 목표를 하위 목표로 분해하고 실행 계획 수립."""
import time


class Planner:
    """목표 → 하위 목표 → 실행 계획."""

    def __init__(self, knowledge, graph, causal=None, goal_system=None):
        self.knowledge = knowledge
        self.graph = graph
        self.causal = causal
        self.goal_system = goal_system
        self.plans = []

    def decompose(self, goal_description, max_depth=3):
        """목표를 하위 목표로 분해."""
        plan = {
            "goal": goal_description,
            "steps": [],
            "created_at": int(time.time()),
            "status": "pending",
        }

        # 1. 인과 사슬로 분해
        if self.causal:
            words = goal_description.split()
            for w in words:
                if len(w) < 2:
                    continue
                effects = self.causal.get_effects(w)
                if effects:
                    for e in effects[:3]:
                        plan["steps"].append({
                            "step": f"{w} → {e['effect']}",
                            "type": "causal",
                            "confidence": e["strength"],
                            "status": "pending",
                        })

        # 2. 지식 공백으로 분해
        if not plan["steps"]:
            words = goal_description.split()
            for w in words:
                if len(w) < 2:
                    continue
                facts = self.knowledge.query_facts(subject=w)
                if not facts:
                    plan["steps"].append({
                        "step": f"'{w}'에 대해 배우기",
                        "type": "learn",
                        "confidence": 0.7,
                        "status": "pending",
                    })

        # 3. 하위 목표 자동 생성
        if not plan["steps"]:
            plan["steps"].append({
                "step": f"'{goal_description}' 관련 정보 수집",
                "type": "collect",
                "confidence": 0.5,
                "status": "pending",
            })

        self.plans.append(plan)
        return plan

    def execute_step(self, plan_index, step_index):
        """계획의 한 단계 실행."""
        if plan_index >= len(self.plans):
            return {"error": "plan not found"}
        plan = self.plans[plan_index]
        if step_index >= len(plan["steps"]):
            return {"error": "step not found"}

        step = plan["steps"][step_index]
        step["status"] = "done"
        step["completed_at"] = int(time.time())

        all_done = all(s["status"] == "done" for s in plan["steps"])
        if all_done:
            plan["status"] = "done"

        return {
            "step": step["step"],
            "status": "done",
            "plan_complete": all_done,
        }

    def get_active_plans(self):
        return [p for p in self.plans if p["status"] == "pending"]

    def progress(self, plan_index):
        if plan_index >= len(self.plans):
            return None
        plan = self.plans[plan_index]
        total = len(plan["steps"])
        done = sum(1 for s in plan["steps"] if s["status"] == "done")
        return {
            "goal": plan["goal"],
            "progress": f"{done}/{total}",
            "percent": round(done / max(1, total) * 100, 1),
        }

    def stats(self):
        return {
            "total_plans": len(self.plans),
            "active": len(self.get_active_plans()),
            "completed": sum(1 for p in self.plans if p["status"] == "done"),
        }
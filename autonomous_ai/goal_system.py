"""Goal system — 목표 관리."""
import time


class GoalSystem:
    """목표 추가, 추적, 완료."""

    def __init__(self, knowledge, curiosity=None):
        self.knowledge = knowledge
        self.curiosity = curiosity

    def add_goal(self, description, priority=0.5):
        goal_id = self.knowledge.add_goal(description, priority=priority)
        return {"id": goal_id, "description": description, "priority": priority}

    def get_pending(self, limit=10):
        return self.knowledge.get_pending_goals(limit=limit)

    def complete(self, goal_id):
        self.knowledge.complete_goal(goal_id)
        return {"completed": goal_id}

    def auto_generate_from_curiosity(self, limit=3):
        if not self.curiosity:
            return {"generated": 0}
        gaps = self.curiosity.find_gaps(limit=limit)
        generated = []
        for gap in gaps:
            existing = self.knowledge.conn.execute(
                "SELECT * FROM goals WHERE description = ? AND status = 'pending'",
                (gap["question"],)
            ).fetchone()
            if existing:
                continue
            goal_id = self.knowledge.add_goal(gap["question"], priority=gap["priority"])
            generated.append({"id": goal_id, "description": gap["question"],
                              "priority": gap["priority"]})
        return {"generated": len(generated), "goals": generated}

    def prioritize(self):
        goals = self.get_pending(limit=100)
        goals.sort(key=lambda g: -g["priority"])
        return goals[:10]

    def stats(self):
        pending = self.knowledge.conn.execute(
            "SELECT COUNT(*) FROM goals WHERE status = 'pending'"
        ).fetchone()[0]
        done = self.knowledge.conn.execute(
            "SELECT COUNT(*) FROM goals WHERE status = 'done'"
        ).fetchone()[0]
        return {"pending": pending, "done": done}
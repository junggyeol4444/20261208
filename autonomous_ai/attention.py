"""Attention — 주의 집중 (중요한 것 우선 처리)."""
import time
from collections import defaultdict


class AttentionSystem:
    """주의 집중: 중요도 기반 우선순위."""

    def __init__(self, working_memory=None):
        self.working_memory = working_memory
        self.attention_history = []
        self.salience_weights = defaultdict(float)

    def compute_salience(self, item, context=None):
        """항목의 현저성(salience) 계산."""
        score = 0.5

        # 1. 최신성
        if isinstance(item, dict) and "added_at" in item:
            age = int(time.time()) - item["added_at"]
            recency = max(0.0, 1.0 - age / 300.0)
            score += recency * 0.3

        # 2. 중요도
        if isinstance(item, dict) and "importance" in item:
            score += item["importance"] * 0.4

        # 3. 접근 빈도
        if isinstance(item, dict) and "access_count" in item:
            score += min(0.3, item["access_count"] * 0.05)

        # 4. 현재 주의 대상과의 관련성
        if context and isinstance(item, dict):
            content = str(item.get("content", ""))
            if context in content:
                score += 0.3

        # 5. 감정적 중요도
        if isinstance(item, dict) and item.get("kind") == "emotion":
            score += 0.2

        return min(1.0, score)

    def select_focus(self, candidates, context=None, top_n=3):
        """후보 중 주의 대상 선택."""
        scored = []
        for c in candidates:
            salience = self.compute_salience(c, context=context)
            scored.append({"item": c, "salience": round(salience, 3)})

        scored.sort(key=lambda x: -x["salience"])
        top = scored[:top_n]

        if top and self.working_memory:
            content = top[0]["item"]
            if isinstance(content, dict):
                content = content.get("content", "")
            self.working_memory.set_focus(str(content))

        self.attention_history.append({
            "timestamp": int(time.time()),
            "selected": top,
            "context": context,
        })

        return top

    def spotlight(self, items, keyword):
        """특정 키워드에 주의 집중."""
        focused = []
        for item in items:
            content = str(item.get("content", item) if isinstance(item, dict) else item)
            if keyword in content:
                focused.append(item)
        return focused

    def filter_important(self, items, threshold=0.6):
        """중요한 것만 필터."""
        result = []
        for item in items:
            if self.compute_salience(item) >= threshold:
                result.append(item)
        return result

    def get_attention_history(self, limit=10):
        return self.attention_history[-limit:]

    def stats(self):
        return {
            "history_size": len(self.attention_history),
            "recent_focus": (
                self.attention_history[-1]["selected"][0]
                if self.attention_history and self.attention_history[-1]["selected"]
                else None
            ),
        }
"""Relationship — 사용자와의 유대 추적."""
import time
from collections import defaultdict


class RelationshipManager:
    """관계: 사용자별 친밀도, 신뢰, 상호작용 이력."""

    def __init__(self):
        self.users = {}  # user_id -> {intimacy, trust, interactions, ...}
        self.current_user = "default"

    def ensure_user(self, user_id=None):
        uid = user_id or self.current_user
        if uid not in self.users:
            self.users[uid] = {
                "user_id": uid,
                "intimacy": 0.1,      # 친밀도 0~1
                "trust": 0.5,          # 신뢰 0~1
                "interactions": 0,
                "positive_count": 0,
                "negative_count": 0,
                "first_seen": int(time.time()),
                "last_seen": int(time.time()),
                "topics": defaultdict(int),
                "shared_facts": [],
            }
        return self.users[uid]

    def record_interaction(self, user_id=None, sentiment="neutral", topic=None):
        """상호작용 기록 + 친밀도/신뢰 업데이트."""
        user = self.ensure_user(user_id)
        user["interactions"] += 1
        user["last_seen"] = int(time.time())

        if sentiment == "positive":
            user["positive_count"] += 1
            user["intimacy"] = min(1.0, user["intimacy"] + 0.02)
            user["trust"] = min(1.0, user["trust"] + 0.01)
        elif sentiment == "negative":
            user["negative_count"] += 1
            user["intimacy"] = max(0.0, user["intimacy"] - 0.01)
            user["trust"] = max(0.0, user["trust"] - 0.02)
        else:
            user["intimacy"] = min(1.0, user["intimacy"] + 0.005)

        if topic:
            user["topics"][topic] += 1

        return {
            "intimacy": round(user["intimacy"], 3),
            "trust": round(user["trust"], 3),
            "interactions": user["interactions"],
        }

    def get_relationship_level(self, user_id=None):
        """관계 수준."""
        user = self.ensure_user(user_id)
        score = (user["intimacy"] + user["trust"]) / 2
        if score >= 0.8:
            return "very_close"
        if score >= 0.6:
            return "close"
        if score >= 0.4:
            return "friendly"
        if score >= 0.2:
            return "acquaintance"
        return "stranger"

    def get_user_topics(self, user_id=None, limit=5):
        """사용자가 자주 얘기하는 주제."""
        user = self.ensure_user(user_id)
        topics = sorted(user["topics"].items(), key=lambda x: -x[1])
        return [{"topic": t, "count": c} for t, c in topics[:limit]]

    def style_for_user(self, text, user_id=None):
        """관계 수준에 따라 응답 스타일 조정."""
        level = self.get_relationship_level(user_id)
        if level == "very_close":
            return text.replace("이다.", "이야.").replace("한다.", "해.")
        if level == "close":
            return text.replace("이다.", "이야.")
        if level == "stranger":
            return text.replace("이야.", "입니다.").replace("해.", "합니다.")
        return text

    def recall_shared(self, user_id=None):
        """공유된 사실 회상."""
        user = self.ensure_user(user_id)
        return user.get("shared_facts", [])

    def add_shared_fact(self, fact, user_id=None):
        """공유된 사실 추가."""
        user = self.ensure_user(user_id)
        user["shared_facts"].append({
            "fact": fact,
            "timestamp": int(time.time()),
        })

    def stats(self):
        return {
            "total_users": len(self.users),
            "current_user": self.current_user,
            "current_level": self.get_relationship_level(),
            "current_intimacy": round(
                self.ensure_user()["intimacy"], 3
            ),
        }
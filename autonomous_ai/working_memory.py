"""Working memory — 단기 기억 (현재 대화의 활성 상태)."""
import time
from collections import deque


class WorkingMemory:
    """작업 기억: 현재 처리 중인 정보를 제한된 용량으로 유지."""

    def __init__(self, capacity=7, decay_sec=300):
        # Miller's magic number 7±2
        self.capacity = capacity
        self.decay_sec = decay_sec
        self.items = deque(maxlen=capacity)
        self.focus = None  # 현재 주의 대상

    def add(self, content, kind="item", importance=0.5):
        """작업 기억에 항목 추가."""
        item = {
            "content": content,
            "kind": kind,
            "importance": importance,
            "added_at": int(time.time()),
            "access_count": 0,
        }
        self.items.append(item)
        return item

    def get_active(self):
        """활성 항목 (감쇠 안 된 것)."""
        now = int(time.time())
        active = []
        for item in self.items:
            age = now - item["added_at"]
            if age < self.decay_sec:
                active.append(item)
        return active

    def access(self, content):
        """항목 접근 (재활성화)."""
        for item in self.items:
            if item["content"] == content:
                item["access_count"] += 1
                item["added_at"] = int(time.time())  # 재활성화
                return item
        return None

    def set_focus(self, content):
        """현재 주의 대상 설정."""
        self.focus = content
        self.access(content)
        return {"focus": content}

    def get_focus(self):
        """현재 주의 대상."""
        return self.focus

    def clear_expired(self):
        """만료된 항목 제거."""
        now = int(time.time())
        before = len(self.items)
        self.items = deque(
            [i for i in self.items if now - i["added_at"] < self.decay_sec],
            maxlen=self.capacity
        )
        return {"removed": before - len(self.items), "remaining": len(self.items)}

    def get_recent(self, n=5):
        """최근 n개 항목."""
        return list(self.items)[-n:]

    def get_by_kind(self, kind):
        """종류별 항목."""
        return [i for i in self.items if i["kind"] == kind]

    def stats(self):
        return {
            "capacity": self.capacity,
            "current": len(self.items),
            "active": len(self.get_active()),
            "focus": self.focus,
        }
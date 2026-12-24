"""Self-reflection — 가설 기반 자기 성찰."""
import time


class SelfReflection:
    """가설 기반 자기 성찰."""

    def __init__(self, knowledge, graph, episodic, curiosity, metacognition):
        self.knowledge = knowledge
        self.graph = graph
        self.episodic = episodic
        self.curiosity = curiosity
        self.metacognition = metacognition
        self.reflections = []

    def reflect(self):
        stats = self.knowledge.stats()
        ep_stats = self.episodic.stats()
        cur_stats = self.curiosity.stats()
        meta_stats = self.metacognition.stats()

        issues = []

        # 구조적: 모순이 있는가
        contradictions = self.knowledge.find_contradictions()
        if contradictions:
            issues.append(f"모순 {len(contradictions)}개")

        # 구조적: 낮은 신뢰도 사실 (기본값 0.5 미만)
        low_conf = self.knowledge.conn.execute(
            "SELECT COUNT(*) FROM facts WHERE confidence < 0.5"
        ).fetchone()[0]
        if low_conf > 0:
            issues.append(f"낮은 신뢰도 사실 {low_conf}개")

        # 구조적: 고아 개념 (다른 개념과 연결 안 됨)
        orphans = self.knowledge.conn.execute("""
            SELECT COUNT(DISTINCT object) FROM facts
            WHERE object NOT IN (SELECT DISTINCT subject FROM facts)
        """).fetchone()[0]
        if orphans > 0:
            issues.append(f"고아 개념 {orphans}개")

        # 구조적: 보정 오차
        cal_err = meta_stats.get("calibration_error", 0)
        if cal_err > 0:
            issues.append(f"보정 오차 {cal_err}")

        reflection = {
            "timestamp": int(time.time()),
            "knowledge": stats,
            "episodic": ep_stats,
            "curiosity": cur_stats,
            "metacognition": meta_stats,
            "issues": issues,
            "summary": self._summarize(stats, ep_stats, issues),
        }
        self.reflections.append(reflection)
        return reflection

    def _summarize(self, kstats, estats, issues):
        parts = [
            f"사실 {kstats.get('facts', 0)}개",
            f"개념 {kstats.get('concepts', 0)}개",
            f"경험 {estats.get('total', 0)}개",
        ]
        if issues:
            parts.append(f"문제: {', '.join(issues)}")
        else:
            parts.append("문제 없음")
        return " / ".join(parts)

    def get_recent(self, limit=5):
        return self.reflections[-limit:]

    def stats(self):
        return {
            "total_reflections": len(self.reflections),
            "latest": self.reflections[-1] if self.reflections else None,
        }
"""Curiosity engine — 지식 공백을 찾아 능동적으로 질문."""
import json
import random
from collections import defaultdict


class CuriosityEngine:
    """지식 공백을 감지하고 사용자에게 질문을 생성."""

    def __init__(self, knowledge, graph, episodic_memory=None):
        self.knowledge = knowledge
        self.graph = graph
        self.episodic = episodic_memory
        self.asked_questions = defaultdict(int)
        self.answered_questions = set()

    def find_gaps(self, limit=5):
        gaps = []

        # 1. 고아 개념
        rows = self.knowledge.conn.execute("""
            SELECT DISTINCT object FROM facts
            WHERE object NOT IN (SELECT DISTINCT subject FROM facts)
            AND LENGTH(object) >= 2
            LIMIT ?
        """, (limit,)).fetchall()
        for r in rows:
            gaps.append({
                "type": "orphan_concept",
                "concept": r["object"],
                "priority": 0.8,
                "question": f"'{r['object']}'에 대해 알려줄래?",
            })

        # 2. 모순
        contradictions = self.knowledge.find_contradictions()
        for c in contradictions[:limit]:
            gaps.append({
                "type": "contradiction",
                "subject": c["subject"],
                "object": c["object"],
                "priority": 0.95,
                "question": f"'{c['subject']}'가 '{c['object']}'인지 아닌지 확실해?",
            })

        # 3. 낮은 신뢰도 사실
        rows = self.knowledge.conn.execute("""
            SELECT subject, predicate, object, confidence FROM facts
            WHERE confidence < 0.4
            ORDER BY confidence ASC LIMIT ?
        """, (limit,)).fetchall()
        for r in rows:
            gaps.append({
                "type": "low_confidence",
                "subject": r["subject"],
                "predicate": r["predicate"],
                "object": r["object"],
                "priority": 0.6,
                "question": f"'{r['subject']}'가 '{r['object']}'라는 게 맞아?",
            })

        # 4. 대화에서 언급됐지만 지식이 없는 것
        if self.episodic:
            recent = self.episodic.recall_recent(limit=20)
            mentioned = set()
            for ep in recent:
                topics_raw = ep.get("topics") or "[]"
                try:
                    topics = json.loads(topics_raw)
                except Exception:
                    topics = []
                for t in topics:
                    if t and len(t) >= 2:
                        mentioned.add(t)
            for topic in mentioned:
                facts = self.knowledge.query_facts(subject=topic)
                if not facts:
                    gaps.append({
                        "type": "mentioned_unknown",
                        "concept": topic,
                        "priority": 0.7,
                        "question": f"아까 '{topic}' 얘기했는데, 그게 뭐야?",
                    })

        seen = set()
        unique = []
        for g in sorted(gaps, key=lambda x: -x["priority"]):
            key = g["question"]
            if key not in seen:
                seen.add(key)
                unique.append(g)

        return unique[:limit]

    def pick_question(self):
        gaps = self.find_gaps(limit=10)
        if not gaps:
            return None

        unasked = [g for g in gaps if self.asked_questions[g["question"]] == 0]
        candidates = unasked if unasked else gaps

        candidates.sort(key=lambda x: -x["priority"])
        top = candidates[:3]
        chosen = random.choice(top)

        self.asked_questions[chosen["question"]] += 1
        return chosen

    def mark_answered(self, question):
        self.answered_questions.add(question)

    def stats(self):
        return {
            "asked": len(self.asked_questions),
            "answered": len(self.answered_questions),
            "top_asked": sorted(
                self.asked_questions.items(), key=lambda x: -x[1]
            )[:5],
        }
"""Reflection loop — 주기적 자기 대화."""
import time


class ReflectionLoop:
    """성찰 루프: 스스로 질문하고 답하며 통찰 생성."""

    def __init__(self, jarvis_ref):
        self.jarvis = jarvis_ref
        self.reflections = []
        self.insights = []

    def self_dialogue(self, n_questions=3):
        """자기 대화: 스스로 질문 → 답."""
        questions = self._generate_questions(n_questions)
        dialogue = []

        for q in questions:
            answer = self._answer_self(q)
            dialogue.append({"question": q, "answer": answer})

        result = {
            "timestamp": int(time.time()),
            "dialogue": dialogue,
        }
        self.reflections.append(result)
        return result

    def _generate_questions(self, n):
        """성찰 질문 생성."""
        questions = []

        try:
            gaps = self.jarvis.curiosity.find_gaps(limit=2)
            for g in gaps:
                questions.append(g.get("question", ""))
        except Exception:
            pass

        try:
            contradictions = self.jarvis.knowledge.find_contradictions()
            for c in contradictions[:1]:
                questions.append(
                    f"'{c['subject']}'가 '{c['object']}'인지 아닌지 왜 모순이 있을까?"
                )
        except Exception:
            pass

        try:
            recent = self.jarvis.episodic.recall_recent(limit=3)
            for ep in recent[:1]:
                user_text = ep.get("user_text", "")[:30]
                if user_text:
                    questions.append(f"'{user_text}'에 대해 잘 답했을까?")
        except Exception:
            pass

        defaults = [
            "지금 가장 중요한 지식은 뭐야?",
            "내가 잘못 알고 있는 건 뭐야?",
            "다음에 배워야 할 것은 뭐야?",
        ]
        for d in defaults:
            if len(questions) >= n:
                break
            questions.append(d)

        return questions[:n]

    def _answer_self(self, question):
        """자기 질문에 답 (turn_count 오염 방지)."""
        try:
            # 성찰 중임을 표시 → turn_count 증가 방지 + 주기 작업 스킵
            self.jarvis._in_reflection = True
            response = self.jarvis.respond(question)
            self.jarvis._in_reflection = False
            return response.get("text", "")
        except Exception as e:
            self.jarvis._in_reflection = False
            return f"(답변 실패: {e})"

    def generate_insight(self):
        """통찰 생성: 최근 성찰에서 패턴 추출."""
        if not self.reflections:
            return None

        last = self.reflections[-1]
        dialogue = last.get("dialogue", [])
        if not dialogue:
            return None

        successful = sum(1 for d in dialogue if d["answer"] and len(d["answer"]) > 10)
        insight = {
            "timestamp": int(time.time()),
            "successful_answers": successful,
            "total_questions": len(dialogue),
            "insight": f"{successful}/{len(dialogue)} 질문에 답할 수 있었음",
        }
        self.insights.append(insight)
        return insight

    def run_cycle(self):
        """전체 성찰 사이클."""
        dialogue = self.self_dialogue(n_questions=3)
        insight = self.generate_insight()
        return {
            "dialogue": dialogue,
            "insight": insight,
            "timestamp": int(time.time()),
        }

    def stats(self):
        return {
            "total_reflections": len(self.reflections),
            "total_insights": len(self.insights),
            "recent": self.insights[-1] if self.insights else None,
        }
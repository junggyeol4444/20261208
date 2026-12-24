"""Writing — 글쓰기 (지식 → 문장)."""
import random
import time


class WritingEngine:
    """작문: 지식베이스에서 글 생성."""

    def __init__(self, knowledge, graph, causal=None, nlg=None):
        self.knowledge = knowledge
        self.graph = graph
        self.causal = causal
        self.nlg = nlg
        self.writings = []

    def write_about(self, topic, length=5):
        """주제에 대해 글쓰기."""
        facts = self.knowledge.query_facts(subject=topic)
        if not facts:
            # 관련 개념
            ancestors = self.graph.get_ancestors(topic)
            descendants = self.graph.get_descendants(topic)
            for c, _ in ancestors[:2] + descendants[:2]:
                facts.extend(self.knowledge.query_facts(subject=c))

        if not facts:
            return {"topic": topic, "text": f"'{topic}'에 대해 아는 게 없어."}

        sentences = []
        for f in facts[:length]:
            if self.nlg:
                sentences.append(self.nlg.fact_to_sentence(
                    f["subject"], f["predicate"], f["object"]
                ))
            else:
                sentences.append(f"{f['subject']}는 {f['object']}이다.")

        # 인과 추가
        if self.causal:
            effects = self.causal.get_effects(topic)
            for e in effects[:2]:
                sentences.append(f"{topic}는 {e['effect']}를 일으킨다.")

        text = " ".join(sentences)
        writing = {
            "topic": topic,
            "text": text,
            "sentence_count": len(sentences),
            "timestamp": int(time.time()),
        }
        self.writings.append(writing)
        return writing

    def write_paragraph(self, topic, style="neutral"):
        """스타일별 문단 작성."""
        base = self.write_about(topic, length=5)
        text = base["text"]

        if style == "formal":
            text = text.replace("이야.", "입니다.").replace("해.", "합니다.")
        elif style == "casual":
            text = text.replace("이다.", "이야.").replace("한다.", "해.")
        elif style == "poetic":
            text = text.replace(".", ".\n")

        return {"topic": topic, "style": style, "text": text}

    def write_essay(self, topic, structure="intro-body-conclusion"):
        """에세이 작성."""
        parts = []

        # 서론
        intro = f"'{topic}'에 대해 알아보자."
        parts.append(intro)

        # 본론
        body = self.write_about(topic, length=5)
        if body["text"]:
            parts.append(body["text"])

        # 결론
        conclusion = f"이상으로 '{topic}'에 대해 알아봤다."
        parts.append(conclusion)

        essay = "\n\n".join(parts)
        return {
            "topic": topic,
            "structure": structure,
            "text": essay,
            "length": len(essay),
        }

    def continue_text(self, prefix, max_sentences=3):
        """주어진 문장 이어쓰기."""
        # 마지막 단어 추출
        words = prefix.split()
        if not words:
            return {"text": prefix, "continued": False}

        last = words[-1]
        facts = self.knowledge.query_facts(subject=last)
        if not facts:
            return {"text": prefix, "continued": False}

        sentences = []
        for f in facts[:max_sentences]:
            if self.nlg:
                sentences.append(self.nlg.fact_to_sentence(
                    f["subject"], f["predicate"], f["object"]
                ))
            else:
                sentences.append(f"{f['subject']}는 {f['object']}이다.")

        return {
            "text": prefix + " " + " ".join(sentences),
            "continued": True,
            "added": len(sentences),
        }

    def stats(self):
        return {
            "total_writings": len(self.writings),
            "recent": self.writings[-1] if self.writings else None,
        }
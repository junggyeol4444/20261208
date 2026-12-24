"""Semantic curiosity — 의미적 호기심.

껍데기 탈출 6단계 + pending question 오작동 수정.

문제:
- 기존 CuriosityEngine은 구조적 갭만 찾음
- 사용자가 다른 질문을 하면 pending question에 대한 답변으로 오해
- "응"/"아니"가 우연히 포함되면 실제로 KB를 수정함

해결:
- 새 질문 감지 → pending 해제하고 정상 흐름으로
- 오래된 pending은 timeout
- 명확한 긍/부정 답변만 처리
"""
import time


class SemanticCuriosity:
    """의미적 호기심 엔진."""

    PENDING_TIMEOUT_SEC = 120

    def __init__(self, jarvis_ref):
        self.jarvis = jarvis_ref
        self.asked_questions = set()
        self.question_history = []
        self.pending_question = None

    # ============================================================
    # 질문 생성
    # ============================================================

    def generate_questions(self, limit=10):
        questions = []

        questions.extend(self._contradiction_questions())
        questions.extend(self._causal_questions())
        questions.extend(self._inheritance_questions())
        questions.extend(self._relation_questions())
        questions.extend(self._property_questions())
        questions.extend(self._comparison_questions())

        questions.sort(key=lambda q: -q["priority"])

        new_questions = [
            q for q in questions
            if q["question"] not in self.asked_questions
        ]

        return new_questions[:limit]

    def pick_question(self):
        questions = self.generate_questions(limit=10)
        if not questions:
            return None

        chosen = questions[0]
        self.asked_questions.add(chosen["question"])
        self.question_history.append({
            **chosen,
            "asked_at": int(time.time()),
        })
        self.pending_question = chosen
        return chosen

    # ============================================================
    # 질문 유형별 생성
    # ============================================================

    def _contradiction_questions(self):
        questions = []
        try:
            contradictions = self.jarvis.knowledge.find_contradictions()
            for c in contradictions[:5]:
                questions.append({
                    "type": "contradiction_resolution",
                    "question": (
                        f"'{c['subject']}'가 '{c['object']}'인지 "
                        f"아닌지 확실해?"
                    ),
                    "priority": 0.95,
                    "context": {
                        "subject": c["subject"],
                        "object": c["object"],
                    },
                })
        except Exception:
            pass
        return questions

    def _causal_questions(self):
        questions = []
        try:
            rows = self.jarvis.causal.conn.execute(
                """SELECT cause, effect, strength FROM causal_edges
                   WHERE strength < 0.6 LIMIT 10"""
            ).fetchall()
            for r in rows:
                questions.append({
                    "type": "causal_verification",
                    "question": (
                        f"'{r['cause']}'가 '{r['effect']}'를 "
                        f"일으킨다고 알고 있는데, 정말이야?"
                    ),
                    "priority": 0.7,
                    "context": {
                        "cause": r["cause"],
                        "effect": r["effect"],
                        "strength": r["strength"],
                    },
                })
        except Exception:
            pass
        return questions

    def _inheritance_questions(self):
        questions = []
        try:
            rows = self.jarvis.knowledge.conn.execute("""
                SELECT concept_a, concept_b FROM relations
                WHERE relation = 'is-a' LIMIT 10
            """).fetchall()
            for r in rows:
                child = r["concept_a"]
                parent = r["concept_b"]
                parent_facts = self.jarvis.knowledge.query_facts(
                    subject=parent, predicate="has"
                )
                if not parent_facts:
                    continue
                prop = parent_facts[0]["object"]
                child_facts = self.jarvis.knowledge.query_facts(
                    subject=child, predicate="has", obj=prop
                )
                if child_facts:
                    continue
                questions.append({
                    "type": "inheritance_verification",
                    "question": (
                        f"'{child}'는 '{parent}'의 일종인데, "
                        f"'{prop}'를 가지고 있어?"
                    ),
                    "priority": 0.7,
                    "context": {
                        "child": child,
                        "parent": parent,
                        "property": prop,
                    },
                })
        except Exception:
            pass
        return questions

    def _relation_questions(self):
        questions = []
        try:
            rows = self.jarvis.knowledge.conn.execute("""
                SELECT concept_b, COUNT(*) as c FROM relations
                WHERE relation = 'is-a'
                GROUP BY concept_b HAVING c >= 2 LIMIT 5
            """).fetchall()
            for r in rows:
                parent = r["concept_b"]
                children = self.jarvis.graph.get_children(parent)
                if len(children) < 2:
                    continue
                a, b = children[0][0], children[1][0]
                existing = self.jarvis.knowledge.query_relations(
                    concept_a=a, relation="similar-to", concept_b=b
                )
                if existing:
                    continue
                questions.append({
                    "type": "relation_discovery",
                    "question": (
                        f"'{a}'와 '{b}'는 '{parent}'의 일종인데, "
                        f"서로 어떤 관계야?"
                    ),
                    "priority": 0.65,
                    "context": {
                        "a": a, "b": b, "parent": parent,
                    },
                })
        except Exception:
            pass
        return questions

    def _property_questions(self):
        questions = []
        try:
            rows = self.jarvis.knowledge.conn.execute("""
                SELECT subject, COUNT(*) as c FROM facts
                GROUP BY subject HAVING c < 2 LIMIT 10
            """).fetchall()
            for r in rows:
                subject = r["subject"]
                if not subject or len(subject) < 2:
                    continue
                questions.append({
                    "type": "property_completion",
                    "question": f"'{subject}'에 대해 더 알려줄래?",
                    "priority": 0.6,
                    "context": {"concept": subject},
                })
        except Exception:
            pass
        return questions

    def _comparison_questions(self):
        questions = []
        try:
            rows = self.jarvis.knowledge.conn.execute("""
                SELECT concept_b, COUNT(*) as c FROM relations
                WHERE relation = 'is-a'
                GROUP BY concept_b HAVING c >= 2 LIMIT 5
            """).fetchall()
            for r in rows:
                parent = r["concept_b"]
                children = self.jarvis.graph.get_children(parent)
                if len(children) < 2:
                    continue
                a, b = children[0][0], children[1][0]
                questions.append({
                    "type": "comparison",
                    "question": f"'{a}'와 '{b}'는 어떻게 달라?",
                    "priority": 0.55,
                    "context": {
                        "a": a, "b": b, "parent": parent,
                    },
                })
        except Exception:
            pass
        return questions

    # ============================================================
    # 사용자 답변 처리 (오작동 수정)
    # ============================================================

    def _looks_like_new_question(self, text):
        """사용자 텍스트가 새 질문/발화인가."""
        text = text.strip()
        if not text:
            return False
        # 물음표로 끝나면 새 질문
        if text.endswith("?"):
            return True
        # 길면 새 발화 (답변은 보통 짧음)
        if len(text) > 40:
            return True
        return False

    def _is_clear_answer(self, text):
        """명확한 긍/부정 답변인가."""
        text = text.strip()
        if not text:
            return False
        positive_words = (
            "응", "맞아", "그래", "네", "yes", "맞습니다",
            "맞아요", "그래요", "맞음", "ㅇ",
        )
        negative_words = (
            "아니", "틀려", "아냐", "no", "아닙니다",
            "아니야", "틀려요", "아님", "ㄴ",
        )
        if any(w in text for w in positive_words + negative_words):
            return True
        # 짧은 텍스트는 답변일 가능성
        if len(text) <= 20:
            return True
        return False

    def process_answer(self, user_text):
        """대기 중인 질문에 대한 사용자 답변 처리."""
        if not self.pending_question:
            return None

        question = self.pending_question

        # 1. 새 질문이면 pending 해제하고 정상 흐름으로
        if self._looks_like_new_question(user_text):
            self.pending_question = None
            return {
                "action": "no_action",
                "reason": "new_question",
                "question_type": question["type"],
            }

        # 2. 오래된 pending이면 해제
        asked_at = question.get("asked_at", 0)
        if int(time.time()) - asked_at > self.PENDING_TIMEOUT_SEC:
            self.pending_question = None
            return {
                "action": "no_action",
                "reason": "timeout",
                "question_type": question["type"],
            }

        # 3. 명확한 답변이 아니면 해제하지 않고 대기
        if not self._is_clear_answer(user_text):
            return {
                "action": "no_action",
                "reason": "not_clear_answer",
                "question_type": question["type"],
            }

        # 4. 응답 처리
        self.pending_question = None

        q_type = question["type"]
        context = question["context"]

        positive = any(
            w in user_text
            for w in ("응", "맞아", "그래", "네", "yes", "맞습니다")
        )
        negative = any(
            w in user_text
            for w in ("아니", "틀려", "아냐", "no", "아닙니다")
        )

        if not positive and not negative:
            return {"action": "no_action", "question_type": q_type}

        if q_type == "causal_verification":
            cause = context["cause"]
            effect = context["effect"]
            if positive:
                self.jarvis.causal.conn.execute(
                    """UPDATE causal_edges
                       SET strength = MIN(1.0, strength + 0.1)
                       WHERE cause = ? AND effect = ?""",
                    (cause, effect),
                )
                self.jarvis.causal.conn.commit()
                return {
                    "action": "confirm_causal",
                    "cause": cause,
                    "effect": effect,
                }
            if negative:
                self.jarvis.causal.conn.execute(
                    """UPDATE causal_edges
                       SET strength = MAX(0.0, strength - 0.2)
                       WHERE cause = ? AND effect = ?""",
                    (cause, effect),
                )
                self.jarvis.causal.conn.commit()
                return {
                    "action": "weaken_causal",
                    "cause": cause,
                    "effect": effect,
                }

        if q_type == "contradiction_resolution":
            subject = context["subject"]
            obj = context["object"]
            if positive:
                self.jarvis.knowledge.conn.execute(
                    """UPDATE facts SET confidence = confidence * 0.3
                       WHERE subject = ? AND predicate = 'is-not'
                       AND object = ?""",
                    (subject, obj),
                )
                self.jarvis.knowledge.conn.commit()
                return {
                    "action": "resolve_contradiction",
                    "kept": "is",
                    "subject": subject,
                    "object": obj,
                }
            if negative:
                self.jarvis.knowledge.conn.execute(
                    """UPDATE facts SET confidence = confidence * 0.3
                       WHERE subject = ? AND predicate = 'is'
                       AND object = ?""",
                    (subject, obj),
                )
                self.jarvis.knowledge.conn.commit()
                return {
                    "action": "resolve_contradiction",
                    "kept": "is-not",
                    "subject": subject,
                    "object": obj,
                }

        if q_type == "inheritance_verification":
            child = context["child"]
            prop = context["property"]
            if positive:
                self.jarvis.knowledge.add_fact(
                    child, "has", prop,
                    source="semantic_curiosity",
                    confidence=0.8,
                )
                return {
                    "action": "confirm_inheritance",
                    "child": child,
                    "property": prop,
                }
            if negative:
                self.jarvis.knowledge.add_fact(
                    child, "not-has", prop,
                    source="semantic_curiosity",
                    confidence=0.8,
                )
                return {
                    "action": "deny_inheritance",
                    "child": child,
                    "property": prop,
                }

        if q_type == "relation_discovery":
            a = context["a"]
            b = context["b"]
            if positive:
                self.jarvis.graph.add_relation(
                    a, "similar-to", b,
                    confidence=0.7, source="semantic_curiosity",
                )
                return {
                    "action": "confirm_relation",
                    "a": a, "b": b,
                }
            if negative:
                return {
                    "action": "deny_relation",
                    "a": a, "b": b,
                }

        return {"action": "no_action", "question_type": q_type}

    # ============================================================
    # 통계
    # ============================================================

    def stats(self):
        return {
            "total_asked": len(self.question_history),
            "unique_asked": len(self.asked_questions),
            "has_pending": self.pending_question is not None,
            "recent": (
                self.question_history[-1]
                if self.question_history else None
            ),
        }
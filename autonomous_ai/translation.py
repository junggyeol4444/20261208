"""Translation — 개념 간 매핑 (의미 번역)."""


class TranslationEngine:
    """번역: 개념을 다른 개념으로 매핑."""

    def __init__(self, knowledge, graph, analogy=None):
        self.knowledge = knowledge
        self.graph = graph
        self.analogy = analogy
        self.translations = []

    def translate_concept(self, source, target_domain):
        """개념을 다른 도메인으로 번역."""
        # source의 속성 추출
        source_facts = self.knowledge.query_facts(subject=source)
        if not source_facts:
            return None

        # target_domain의 개념들
        target_concepts = [c for c, _ in self.graph.get_descendants(target_domain)]
        if not target_concepts:
            target_concepts = [target_domain]

        # 유사도 계산
        best_match = None
        best_score = 0.0
        for tc in target_concepts:
            tc_facts = self.knowledge.query_facts(subject=tc)
            if not tc_facts:
                continue
            source_objs = {f["object"] for f in source_facts}
            tc_objs = {f["object"] for f in tc_facts}
            common = len(source_objs & tc_objs)
            score = common / max(1, len(source_objs | tc_objs))
            if score > best_score:
                best_score = score
                best_match = tc

        if best_match:
            result = {
                "source": source,
                "target": best_match,
                "domain": target_domain,
                "similarity": round(best_score, 3),
            }
            self.translations.append(result)
            return result
        return None

    def translate_sentence(self, sentence, target_domain):
        """문장 번역 (개념별 매핑)."""
        import re
        words = re.findall(r"[가-힣A-Za-z]{2,}", sentence)
        translated = []
        for w in words:
            t = self.translate_concept(w, target_domain)
            if t:
                translated.append(t["target"])
            else:
                translated.append(w)
        return {
            "original": sentence,
            "translated": " ".join(translated),
            "domain": target_domain,
        }

    def find_cross_domain_mapping(self, domain_a, domain_b):
        """두 도메인 간 개념 매핑."""
        a_concepts = [c for c, _ in self.graph.get_descendants(domain_a)]
        b_concepts = [c for c, _ in self.graph.get_descendants(domain_b)]

        mappings = []
        for ac in a_concepts[:10]:
            for bc in b_concepts[:10]:
                a_facts = self.knowledge.query_facts(subject=ac)
                b_facts = self.knowledge.query_facts(subject=bc)
                if not a_facts or not b_facts:
                    continue
                a_objs = {f["object"] for f in a_facts}
                b_objs = {f["object"] for f in b_facts}
                common = len(a_objs & b_objs)
                if common >= 2:
                    mappings.append({
                        "from": ac, "to": bc,
                        "common_properties": common,
                        "similarity": round(
                            common / max(1, len(a_objs | b_objs)), 3
                        ),
                    })

        mappings.sort(key=lambda x: -x["similarity"])
        return mappings[:5]

    def stats(self):
        return {
            "total_translations": len(self.translations),
            "recent": self.translations[-1] if self.translations else None,
        }
"""Metacognition — 자기 평가, 신뢰도 보정, '모르겠다' 판단."""


class Metacognition:
    """자기 인식: 내가 아는지 모르는지 판단."""

    def __init__(self, knowledge, graph, episodic=None):
        self.knowledge = knowledge
        self.graph = graph
        self.episodic = episodic
        self.confidence_history = []

    def assess_confidence(self, query, answer):
        """응답의 신뢰도 평가."""
        if not answer:
            return 0.0

        t = answer.get("type")
        if t == "qa_answer":
            pairs = answer.get("pairs", [])
            if pairs:
                return pairs[0].get("confidence", 0.5)
            return 0.2

        if t == "answer":
            facts = answer.get("facts", [])
            inferences = answer.get("inferences", [])
            transfers = answer.get("transfers", [])

            if facts:
                avg_conf = sum(f.get("confidence", 0.5) for f in facts) / len(facts)
                return avg_conf
            if inferences:
                return max(i.get("confidence", 0.5) for i in inferences)
            if transfers:
                return max(t.get("confidence", 0.5) for t in transfers)
            return 0.3

        if t == "unknown":
            return 0.0

        return 0.5

    def should_say_dont_know(self, query, answer, threshold=0.3):
        """'모르겠다'라고 말해야 하는지 판단."""
        conf = self.assess_confidence(query, answer)
        return conf < threshold

    def calibrate(self, predicted_confidence, actual_correct):
        """신뢰도 보정: 예측과 실제 정확도 비교."""
        self.confidence_history.append({
            "predicted": predicted_confidence,
            "actual": 1.0 if actual_correct else 0.0,
        })

    def calibration_error(self):
        """보정 오차 (ECE 근사)."""
        if not self.confidence_history:
            return 0.0

        bins = [[] for _ in range(10)]
        for item in self.confidence_history:
            idx = min(9, int(item["predicted"] * 10))
            bins[idx].append(item)

        total_error = 0.0
        total_count = 0
        for b in bins:
            if not b:
                continue
            avg_pred = sum(x["predicted"] for x in b) / len(b)
            avg_actual = sum(x["actual"] for x in b) / len(b)
            total_error += abs(avg_pred - avg_actual) * len(b)
            total_count += len(b)

        return total_error / max(1, total_count)

    def reflect(self, query, answer, text):
        """응답 후 자기 성찰."""
        conf = self.assess_confidence(query, answer)
        return {
            "confidence": round(conf, 4),
            "should_dont_know": conf < 0.3,
            "answer_type": answer.get("type"),
            "reflection": self._generate_reflection(conf),
        }

    def _generate_reflection(self, conf):
        if conf >= 0.8:
            return "확실히 알고 있음"
        if conf >= 0.5:
            return "대체로 알고 있음"
        if conf >= 0.3:
            return "조금 알고 있음"
        return "잘 모르겠음"

    def stats(self):
        return {
            "history_size": len(self.confidence_history),
            "calibration_error": round(self.calibration_error(), 4),
        }
"""Jarvis — 인간처럼 학습하는 대화형 비서 (완전 통합).

수정 사항:
- _finalize 문법 오류 수정
- StrategyRouter 통합 (학습이 행동을 바꾸는 고리)
- SemanticVerifier 통합 (순환 검증 탈출)
- 턴 카운트 기반 트리거 제거 → LearningScheduler 이벤트로 통합
- _answer_from_knowledge: subject 외 object/relation 조회 추가
- _answer_from_multi_hop: O(n²) → 상위 후보만
- _answer_from_procedural: substring 매칭 개선
"""
import argparse
import json

from .knowledge import KnowledgeStore
from .knowledge_graph import KnowledgeGraph
from .inference import InferenceEngine
from .morphology import MorphologyLearner
from .syntax import SyntaxLearner
from .extractor import FactExtractor
from .data_store import DataStore
from .autonomy import AutonomyLoop
from .question_learner import QuestionLearner
from .episodic_memory import EpisodicMemory
from .curiosity import CuriosityEngine
from .nlg import RuleBasedNLG
from .causal import CausalGraph
from .analogy import AnalogyEngine
from .metacognition import Metacognition
from .active_learner import ActiveLearner
from .dialogue_state import DialogueState
from .consolidation import ConsolidationEngine
from .belief_revision import BeliefRevisionEngine
from .concept_former import ConceptFormer
from .multi_hop_reasoning import MultiHopReasoner
from .explanation import ExplanationEngine
from .goal_system import GoalSystem
from .emotion import EmotionState
from .self_reflection import SelfReflection
from .planning import Planner
from .dream import DreamEngine
from .world_model import WorldModel
from .learning_curriculum import LearningCurriculum
from .metaphor import MetaphorEngine
from .narrative import NarrativeEngine
from .social import SocialReasoner
from .personality import Personality
from .relationship import RelationshipManager
from .values import ValueSystem
from .creativity import CreativityEngine
from .humor import HumorEngine
from .aesthetic import AestheticEngine
from .wisdom import WisdomEngine
from .working_memory import WorkingMemory
from .attention import AttentionSystem
from .procedural_memory import ProceduralMemory
from .skill import SkillSystem
from .intuition import IntuitionEngine
from .imagination import ImaginationEngine
from .consciousness import Consciousness
from .reading import ReadingEngine
from .writing import WritingEngine
from .summarization import Summarizer
from .question_answering import QuestionAnswerer
from .language_acquisition import LanguageAcquisition
from .translation import TranslationEngine
from .debate import DebateEngine
from .reflection_loop import ReflectionLoop
from .self_improvement import SelfImprovement
from .meta_learning import MetaLearner
from .strategy_evolution import StrategyEvolution
from .transfer_learning import TransferLearner
from .knowledge_merge import KnowledgeMerger
from .web_learner import WebLearner
from .knowledge_compression import KnowledgeCompressor
from .knowledge_organization import KnowledgeOrganizer
from .reasoning_evolution import ReasoningEvolution
from .capability_expansion import CapabilityExpansion
from .skill_evolution import SkillEvolution
from .collaboration import CollaborationManager
from .goal_evolution import GoalEvolution
from .value_evolution import ValueEvolution
from .active_experiment import ActiveExperimenter
from .hypothesis import HypothesisStore
from .answer_verifier import AnswerVerifier
from .semantic_verifier import SemanticVerifier
from .strategy_router import StrategyRouter
from .repair_engine import RepairEngine
from .performance_tracker import PerformanceTracker
from .learning_scheduler import LearningScheduler
from .blame_analyzer import BlameAnalyzer
from .semantic_curiosity import SemanticCuriosity
from .fact_cross_verifier import FactCrossVerifier
from .exploration import ExplorationLoop
from . import voice


COMMAND_SEEDS = [
    ("자기 성찰", ["reflect", "성찰"], "reflection"),
    ("잘자", ["sleep", "수면"], "sleep"),
    ("목표", ["goals"], "goals"),
    ("꿈", ["dream", "꿈꿔"], "dream"),
    ("계획", ["plan"], "plan"),
    ("왜?", ["왜", "어떻게 알았어?", "어떻게 알았어"], "explanation"),
    ("약한 것", ["weak", "뭐가 약해?"], "weak"),
    ("다음 배울 것", ["next", "뭐 배워?"], "next"),
    ("성격", ["personality"], "personality"),
    ("관계", ["relationship"], "relationship"),
    ("가치관", ["values"], "values"),
    ("브레인스토밍", ["brainstorm", "아이디어"], "brainstorm"),
    ("농담", ["joke", "웃겨"], "joke"),
    ("아름다움", ["aesthetic", "예뻐"], "aesthetic"),
    ("조언", ["advice", "어떻게 해?"], "advice"),
    ("작업 기억", ["working memory", "기억 상태"], "working_memory"),
    ("집중", ["focus"], "focus"),
    ("기술", ["skills", "뭘 잘해?"], "skills"),
    ("절차", ["procedures"], "procedures"),
    ("직관", ["intuition"], "intuition"),
    ("상상", ["imagine", "만약"], "imagine"),
    ("의식", ["consciousness", "누구야?"], "consciousness"),
    ("의식 있어?", ["conscious?", "자아"], "consciousness_question"),
    ("상태", ["state", "지금 어때?"], "state"),
    ("언어 습득", ["language", "새 단어"], "language"),
    ("모르는 단어", ["unknown words"], "unknown_words"),
    ("성찰 루프", ["reflection loop", "혼자 생각"], "reflection_loop"),
    ("자기 개선", ["improve", "개선", "병목"], "self_improvement"),
    ("진단", ["diagnose", "상태 진단"], "diagnose"),
    ("개선 이력", ["improvement history"], "improvement_history"),
    ("메타 학습", ["meta learning", "학습 방법"], "meta_learning"),
    ("전략 진화", ["strategy evolution", "진화"], "strategy_evolution"),
    ("전략 목록", ["strategies", "전략 보기"], "strategies"),
    ("최고 전략", ["best strategy"], "best_strategy"),
    ("전이 학습", ["transfer", "전이"], "transfer"),
    ("웹 학습", ["web learn", "인터넷 학습"], "web_learn"),
    ("지식 공백 학습", ["learn gaps", "빈 곳 채워"], "learn_gaps"),
    ("중복 정리", ["deduplicate"], "deduplicate"),
    ("압축", ["compress", "정리"], "compress"),
    ("패턴", ["patterns", "반복 패턴"], "patterns"),
    ("클러스터", ["cluster", "비슷한 것"], "cluster"),
    ("계층", ["hierarchy"], "hierarchy"),
    ("조직화", ["organize", "구조화"], "organize"),
    ("자동 분류", ["categorize", "카테고리"], "categorize"),
    ("분류체계", ["taxonomy", "트리"], "taxonomy"),
    ("관계 발견", ["discover relations", "숨은 관계"], "discover_relations"),
    ("온톨로지", ["ontology", "의미 구조"], "ontology"),
    ("그래프 정리", ["cleanup graph", "관계 정리"], "cleanup_graph"),
    ("카테고리 목록", ["categories"], "categories"),
    ("추론 진화", ["reasoning evolution", "추론 진화해"], "reasoning_evolution"),
    ("추론 전략", ["reasoning strategies", "추론 보기"], "reasoning_strategies"),
    ("최고 추론", ["best reasoning"], "best_reasoning"),
    ("추론 통계", ["reasoning stats"], "reasoning_stats"),
    ("능력 확장", ["capability expand", "능력"], "capability_expand"),
    ("능력 목록", ["capabilities", "능력 보기"], "capabilities"),
    ("능력 성장", ["capability growth", "능력 통계"], "capability_growth"),
    ("기술 진화", ["skill evolution", "기술 진화해"], "skill_evolution"),
    ("기술 조합", ["skill combinations", "기술 조합 찾기"], "skill_combinations"),
    ("기술 계층", ["skill hierarchy", "기술 구조"], "skill_hierarchy"),
    ("협력", ["collaborate", "협력해"], "collaborate"),
    ("신뢰", ["trust", "신뢰 네트워크"], "trust"),
    ("협력 통계", ["collaboration stats"], "collaboration_stats"),
    ("목표 진화", ["goal evolution", "목표 진화해"], "goal_evolution"),
    ("목표 목록", ["goal list", "진화 목표"], "goal_list"),
    ("목표 통계", ["goal stats"], "goal_stats"),
    ("가치 진화", ["value evolution", "가치 진화해"], "value_evolution"),
    ("가치 충돌", ["value conflicts", "가치 충돌 감지"], "value_conflicts"),
    ("가치 통계", ["value stats"], "value_stats"),
    ("실험", ["experiment", "실험해"], "experiment"),
    ("실험 질문", ["pending questions", "확인할 것"], "pending_questions"),
    ("성능", ["performance", "성능 보기"], "performance"),
    ("약한 답변", ["weak answers", "약한 답변 유형"], "weak_answers"),
    ("악화 전략", ["declining strategies", "악화 전략"], "declining_strategies"),
    ("개선 전략", ["improving strategies", "개선 전략"], "improving_strategies"),
    ("학습 이벤트", ["learning events", "학습 이력"], "learning_events"),
    ("원인 분석", ["blame", "원인 분석"], "blame_stats"),
    ("의미 질문", ["semantic questions", "의미 질문"], "semantic_questions"),
    ("사실 검증", ["verify facts", "사실 검증"], "verify_facts"),
    ("탐색", ["explore", "탐색 상태"], "explore_stats"),
    ("탐색 시작", ["explore start", "start exploration"], "start_exploration"),
    ("탐색 중지", ["explore stop", "stop exploration"], "stop_exploration"),
    ("지금 탐색", ["explore now", "탐색해"], "explore_now"),
    ("배운 것", ["learned", "뭐 배웠어?", "learned summary"], "learned_summary"),
]


ROUTING_SEEDS = [
    ("metaphor", ["은유", "비유", "같은"]),
    ("curriculum", ["배우", "학습", "어려"]),
    ("creativity", ["창의", "새로운", "아이디어"]),
    ("wisdom", ["조언", "어떻게", "어떡"]),
    ("causal_effect", ["일으켜", "일으키", "결과"]),
    ("causal_cause", ["원인", "왜", "때문"]),
]


ANSWER_STRATEGY_SEEDS = [
    ("qa_answer", "direct_fact"),
    ("answer", "direct_fact"),
    ("causal", "causal_chain"),
    ("multi_hop", "multi_hop"),
    ("metaphor", "analogy"),
    ("deep_qa", "deduction"),
    ("world", "direct_fact"),
    ("curriculum", "direct_fact"),
    ("creativity", "analogy"),
    ("advice", "deduction"),
    ("procedure", "direct_fact"),
]


class Jarvis:
    """인간처럼 학습하는 대화형 비서."""

    def __init__(self, knowledge_db, data_db, lang,
                 question_learner_path=None, episodes_db="episodes.db",
                 causal_db="causal.db", enable_voice=False,
                 hypothesis_db="hypotheses.db",
                 performance_db="performance.db"):
        self.hypothesis_store = HypothesisStore(hypothesis_db)

        self.knowledge = KnowledgeStore(knowledge_db)
        self.graph = KnowledgeGraph(self.knowledge)
        self.inference = InferenceEngine(self.knowledge, self.graph)
        self.data = DataStore(data_db)

        self.fact_cross_verifier = FactCrossVerifier(
            self.knowledge, self.data
        )

        self.morphology = MorphologyLearner(
            hypothesis_store=self.hypothesis_store
        )
        self.syntax = SyntaxLearner(
            self.morphology,
            hypothesis_store=self.hypothesis_store,
        )
        self.extractor = FactExtractor(self.morphology, self.syntax)

        self.belief_revision = BeliefRevisionEngine(
            self.knowledge, self.graph
        )

        self.autonomy = AutonomyLoop(
            self.knowledge, self.data, self.morphology, self.syntax,
            self.extractor, lang=lang,
            belief_revision=self.belief_revision,
            fact_cross_verifier=self.fact_cross_verifier,
        )

        self.question_learner = QuestionLearner(
            hypothesis_store=self.hypothesis_store
        )
        if question_learner_path:
            self.question_learner.load(question_learner_path)
        self.question_learner_path = question_learner_path

        self.episodic = EpisodicMemory(episodes_db)
        self.causal = CausalGraph(causal_db)
        self.analogy = AnalogyEngine(
            self.knowledge, self.graph,
            hypothesis_store=self.hypothesis_store,
        )
        self.metacognition = Metacognition(
            self.knowledge, self.graph, self.episodic
        )
        self.active_learner = ActiveLearner(
            self.knowledge, self.graph, self.morphology, self.syntax,
            self.extractor, causal=self.causal,
            belief_revision=self.belief_revision,
            question_learner=self.question_learner,
            hypothesis_store=self.hypothesis_store,
        )
        self.dialogue_state = DialogueState()
        self.curiosity = CuriosityEngine(
            self.knowledge, self.graph, self.episodic
        )
        self.consolidation = ConsolidationEngine(
            self.episodic, self.knowledge, self.graph,
            hypothesis_store=self.hypothesis_store,
        )
        self.nlg = RuleBasedNLG(
            self.morphology,
            hypothesis_store=self.hypothesis_store,
        )

        self.concept_former = ConceptFormer(
            self.knowledge, self.graph,
            hypothesis_store=self.hypothesis_store,
        )
        self.multi_hop = MultiHopReasoner(
            self.knowledge, self.graph, self.causal
        )
        self.explanation = ExplanationEngine(
            self.knowledge, self.graph, self.inference,
            causal=self.causal, nlg=self.nlg,
        )
        self.goal_system = GoalSystem(self.knowledge, self.curiosity)
        self.emotion = EmotionState(
            hypothesis_store=self.hypothesis_store
        )
        self.self_reflection = SelfReflection(
            self.knowledge, self.graph, self.episodic,
            self.curiosity, self.metacognition,
        )

        self.planner = Planner(
            self.knowledge, self.graph,
            causal=self.causal, goal_system=self.goal_system,
        )
        self.dream = DreamEngine(
            self.episodic, self.knowledge,
            self.graph, causal=self.causal,
        )
        self.world = WorldModel(
            self.knowledge, self.graph,
            hypothesis_store=self.hypothesis_store,
        )
        self.curriculum = LearningCurriculum(
            self.knowledge, self.graph, curiosity=self.curiosity
        )
        self.metaphor = MetaphorEngine(
            self.knowledge, self.graph, analogy=self.analogy,
            hypothesis_store=self.hypothesis_store,
        )
        self.narrative = NarrativeEngine(
            self.knowledge, causal=self.causal, episodic=self.episodic,
            hypothesis_store=self.hypothesis_store,
        )
        self.social = SocialReasoner(
            self.knowledge, episodic=self.episodic
        )

        self.personality = Personality(
            hypothesis_store=self.hypothesis_store
        )
        self.relationship = RelationshipManager()
        self.values = ValueSystem(
            hypothesis_store=self.hypothesis_store
        )
        self.creativity = CreativityEngine(
            self.knowledge, self.graph,
            causal=self.causal, analogy=self.analogy,
        )
        self.humor = HumorEngine(self.knowledge, self.graph)
        self.aesthetic = AestheticEngine(self.knowledge, self.graph)
        self.wisdom = WisdomEngine(
            self.knowledge, self.episodic, self.metacognition,
            values=self.values, morphology=self.morphology,
            hypothesis_store=self.hypothesis_store,
        )

        self.working_memory = WorkingMemory(capacity=7, decay_sec=300)
        self.attention = AttentionSystem(
            working_memory=self.working_memory
        )
        self.procedural = ProceduralMemory(
            hypothesis_store=self.hypothesis_store
        )
        self.skills = SkillSystem(
            hypothesis_store=self.hypothesis_store
        )
        self.intuition = IntuitionEngine(
            self.knowledge, self.episodic,
            skill_system=self.skills,
            hypothesis_store=self.hypothesis_store,
        )
        self.imagination = ImaginationEngine(
            self.knowledge, self.graph,
            causal=self.causal, world=self.world,
        )
        self.consciousness = Consciousness(jarvis_ref=self)
        self.consciousness.register_capability("지식 학습")
        self.consciousness.register_capability("추론")
        self.consciousness.register_capability("대화")
        self.consciousness.register_capability("자기 성찰")
        self.consciousness.register_capability("음성")
        self.consciousness.register_capability("독해/작문")
        self.consciousness.register_capability("자율 진화")
        self.consciousness.register_capability("능동 실험")
        self.consciousness.register_limitation("주관적 경험 없음")
        self.consciousness.register_limitation("실시간 감각 없음")

        self.reading = ReadingEngine(
            self.knowledge, self.graph, self.extractor,
            self.morphology, self.syntax, causal=self.causal,
            hypothesis_store=self.hypothesis_store,
        )
        self.writing = WritingEngine(
            self.knowledge, self.graph,
            causal=self.causal, nlg=self.nlg,
        )
        self.summarizer = Summarizer(
            self.knowledge, nlg=self.nlg, causal=self.causal,
            hypothesis_store=self.hypothesis_store,
        )
        self.qa = QuestionAnswerer(
            self.knowledge, self.graph, self.inference,
            causal=self.causal, multi_hop=self.multi_hop,
            analogy=self.analogy, morphology=self.morphology,
            hypothesis_store=self.hypothesis_store,
        )
        self.language_acq = LanguageAcquisition(
            self.knowledge, self.morphology, self.syntax,
            hypothesis_store=self.hypothesis_store,
        )
        self.translator = TranslationEngine(
            self.knowledge, self.graph, analogy=self.analogy
        )
        self.debate = DebateEngine(
            self.knowledge, self.graph, self.inference,
            causal=self.causal, values=self.values,
            metacognition=self.metacognition,
        )

        self.reflection_loop = ReflectionLoop(jarvis_ref=self)
        self.self_improvement = SelfImprovement(jarvis_ref=self)

        self.performance_tracker = PerformanceTracker(
            self.hypothesis_store, db_path=performance_db
        )

        self.meta_learner = MetaLearner(
            hypothesis_store=self.hypothesis_store
        )
        self.strategy_evolution = StrategyEvolution(
            hypothesis_store=self.hypothesis_store,
            performance_tracker=self.performance_tracker,
        )

        self.transfer = TransferLearner(
            self.knowledge, self.graph,
            analogy=self.analogy, causal=self.causal,
            hypothesis_store=self.hypothesis_store,
        )
        self.merger = KnowledgeMerger(self.knowledge)
        self.web_learner = WebLearner(
            self.knowledge, self.data, self.reading,
            self.morphology, self.syntax, self.extractor, lang=lang,
        )
        self.compressor = KnowledgeCompressor(
            self.knowledge, self.graph,
            hypothesis_store=self.hypothesis_store,
        )
        self.organizer = KnowledgeOrganizer(
            self.knowledge, self.graph,
            hypothesis_store=self.hypothesis_store,
        )

        self.reasoning_evolution = ReasoningEvolution(
            hypothesis_store=self.hypothesis_store,
            performance_tracker=self.performance_tracker,
        )

        self.capability_expansion = CapabilityExpansion(jarvis_ref=self)
        self.skill_evolution = SkillEvolution(
            self.skills,
            hypothesis_store=self.hypothesis_store,
        )

        self.collaboration = CollaborationManager()

        self.goal_evolution = GoalEvolution(
            jarvis_ref=self,
            hypothesis_store=self.hypothesis_store,
        )
        self.value_evolution = ValueEvolution(
            jarvis_ref=self,
            hypothesis_store=self.hypothesis_store,
        )

        self.experimenter = ActiveExperimenter(jarvis_ref=self)

        self.semantic_verifier = SemanticVerifier(jarvis_ref=self)
        self.answer_verifier = AnswerVerifier(
            jarvis_ref=self,
            semantic_verifier=self.semantic_verifier,
        )

        self.blame_analyzer = BlameAnalyzer(jarvis_ref=self)
        self.repair_engine = RepairEngine(
            jarvis_ref=self,
            blame_analyzer=self.blame_analyzer,
        )

        self.learning_scheduler = LearningScheduler(jarvis_ref=self)

        self.semantic_curiosity = SemanticCuriosity(jarvis_ref=self)

        self.exploration = ExplorationLoop(jarvis_ref=self)

        self.strategy_router = StrategyRouter(jarvis_ref=self)

        self.enable_voice = enable_voice
        self.chat_history = []
        self.last_answer = None
        self.turn_count = 0
        self._in_reflection = False

        self._init_command_hypotheses()
        self._init_routing_hypotheses()
        self._init_answer_strategy_hypotheses()

    # ============================================================
    # 가설 초기화 + 디스패치
    # ============================================================

    def _init_command_hypotheses(self):
        for primary, aliases, handler in COMMAND_SEEDS:
            existing = self.hypothesis_store.find_matching(
                kind="command",
                predicate=lambda c, p=primary: c.get("command") == p,
                status=None,
            )
            if existing:
                continue
            self.hypothesis_store.add_hypothesis(
                kind="command",
                content={
                    "command": primary,
                    "aliases": list(aliases),
                    "handler": handler,
                },
                created_from={"source": "seed_hypothesis"},
            )

    def _init_routing_hypotheses(self):
        for route, keywords in ROUTING_SEEDS:
            for keyword in keywords:
                existing = self.hypothesis_store.find_matching(
                    kind="routing_trigger",
                    predicate=lambda c, r=route, k=keyword: (
                        c.get("route") == r and c.get("keyword") == k
                    ),
                    status=None,
                )
                if existing:
                    continue
                self.hypothesis_store.add_hypothesis(
                    kind="routing_trigger",
                    content={"route": route, "keyword": keyword},
                    created_from={"source": "seed_hypothesis"},
                )

    def _init_answer_strategy_hypotheses(self):
        for answer_type, strategy in ANSWER_STRATEGY_SEEDS:
            existing = self.hypothesis_store.find_matching(
                kind="answer_strategy",
                predicate=lambda c, a=answer_type: (
                    c.get("answer_type") == a
                ),
                status=None,
            )
            if existing:
                continue
            self.hypothesis_store.add_hypothesis(
                kind="answer_strategy",
                content={
                    "answer_type": answer_type,
                    "strategy": strategy,
                },
                created_from={"source": "seed_hypothesis"},
            )

    def _get_answer_strategy(self, answer_type):
        hyps = self.hypothesis_store.find_matching(
            kind="answer_strategy",
            predicate=lambda c, a=answer_type: (
                c.get("answer_type") == a
            ),
            status="active",
        )
        if hyps:
            return hyps[0].content.get("strategy")
        return "direct_fact"

    def _has_routing_trigger(self, query, route):
        hyps = self.hypothesis_store.find_matching(
            kind="routing_trigger",
            predicate=lambda c, r=route: c.get("route") == r,
            status="active",
        )
        return any(
            h.content.get("keyword", "") in query for h in hyps
        )

    def _command_matches(self, content, query):
        primary = content.get("command")
        aliases = content.get("aliases", [])
        if query == primary:
            return True
        return query in aliases

    def _handle_command(self, query):
        hyps = self.hypothesis_store.find_matching(
            kind="command",
            predicate=lambda c: self._command_matches(c, query),
            status="active",
        )
        if not hyps:
            return None
        hyps.sort(key=lambda h: -len(h.content.get("command", "")))
        hyp = hyps[0]
        handler_name = hyp.content.get("handler")
        handler = getattr(self, f"_cmd_{handler_name}", None)
        if not handler:
            return None
        return handler(query)

    def _handle_special(self, query):
        return self._handle_command(query)

    def correct_command(self, query, handler_name=None, is_command=True):
        if is_command:
            hyps = self.hypothesis_store.find_matching(
                kind="command",
                predicate=lambda c: self._command_matches(c, query),
                status=None,
            )
            if hyps:
                hyp = hyps[0]
                if handler_name:
                    new_content = {
                        **hyp.content,
                        "handler": handler_name,
                    }
                    self.hypothesis_store.update_content(
                        hyp.id, new_content
                    )
                    self.hypothesis_store.record_repair(
                        hyp.id, "replace", hyp.content, new_content,
                        "user correction of handler",
                    )
            else:
                self.hypothesis_store.add_hypothesis(
                    kind="command",
                    content={
                        "command": query,
                        "aliases": [],
                        "handler": handler_name or "unknown",
                    },
                    created_from={"source": "user_correction"},
                )
        else:
            hyps = self.hypothesis_store.find_matching(
                kind="command",
                predicate=lambda c: self._command_matches(c, query),
                status="active",
            )
            for h in hyps:
                self.hypothesis_store.update_status(h.id, "retired")
                self.hypothesis_store.record_repair(
                    h.id, "retire", h.content, None,
                    "user correction: not a command",
                )
        return {"corrected": True}

    def correct_routing(self, keyword, route, is_trigger=True):
        if is_trigger:
            hyps = self.hypothesis_store.find_matching(
                kind="routing_trigger",
                predicate=lambda c, k=keyword, r=route: (
                    c.get("keyword") == k and c.get("route") == r
                ),
                status=None,
            )
            if hyps:
                if hyps[0].status != "active":
                    self.hypothesis_store.update_status(
                        hyps[0].id, "active"
                    )
                    self.hypothesis_store.record_repair(
                        hyps[0].id, "adjust", hyps[0].content, None,
                        "user correction: is trigger",
                    )
            else:
                self.hypothesis_store.add_hypothesis(
                    kind="routing_trigger",
                    content={"route": route, "keyword": keyword},
                    created_from={"source": "user_correction"},
                )
        else:
            hyps = self.hypothesis_store.find_matching(
                kind="routing_trigger",
                predicate=lambda c, k=keyword, r=route: (
                    c.get("keyword") == k and c.get("route") == r
                ),
                status="active",
            )
            for h in hyps:
                self.hypothesis_store.update_status(h.id, "retired")
                self.hypothesis_store.record_repair(
                    h.id, "retire", h.content, None,
                    "user correction: not a trigger",
                )
        return {"corrected": True}

    def correct_answer_strategy(self, answer_type, strategy):
        hyps = self.hypothesis_store.find_matching(
            kind="answer_strategy",
            predicate=lambda c, a=answer_type: (
                c.get("answer_type") == a
            ),
            status="active",
        )
        if hyps:
            hyp = hyps[0]
            new_content = {
                "answer_type": answer_type,
                "strategy": strategy,
            }
            self.hypothesis_store.update_content(
                hyp.id, new_content
            )
            self.hypothesis_store.record_repair(
                hyp.id, "replace", hyp.content, new_content,
                "user correction of strategy",
            )
        else:
            self.hypothesis_store.add_hypothesis(
                kind="answer_strategy",
                content={
                    "answer_type": answer_type,
                    "strategy": strategy,
                },
                created_from={"source": "user_correction"},
            )
        return {"corrected": True}
            # ============================================================
    # 명령 핸들러들
    # ============================================================

    def _cmd_reflection(self, query):
        r = self.self_reflection.reflect()
        text = f"[자기 성찰] {r['summary']}"
        self._post_process(query, {"type": "reflection"}, text)
        return {"type": "reflection", "text": text, **r}

    def _cmd_sleep(self, query):
        r = self.consolidation.sleep_cycle()
        text = (
            f"[수면] 에피소드 {r['episodes_processed']}개 통합, "
            f"개념 {r['consolidated']}개 형성"
        )
        self._post_process(query, {"type": "sleep"}, text)
        return {"type": "sleep", "text": text, **r}

    def _cmd_goals(self, query):
        goals = self.goal_system.prioritize()
        text = f"[목표] {len(goals)}개 대기 중"
        self._post_process(query, {"type": "goals"}, text)
        return {"type": "goals", "text": text, "goals": goals}

    def _cmd_dream(self, query):
        r = self.dream.dream(n_dreams=3)
        if r["hypotheses"]:
            text = "[꿈] " + " / ".join(
                h["statement"] for h in r["hypotheses"][:2]
            )
        else:
            text = "[꿈] 아직 꿀 재료가 부족해."
        self._post_process(query, {"type": "dream"}, text)
        return {"type": "dream", "text": text, **r}

    def _cmd_plan(self, query):
        goals = self.goal_system.prioritize()
        if not goals:
            text = "[계획] 세울 목표가 없어."
            self._post_process(query, {"type": "plan"}, text)
            return {"type": "plan", "text": text}
        plan = self.planner.decompose(goals[0]["description"])
        text = f"[계획] '{plan['goal']}' → {len(plan['steps'])}단계"
        self._post_process(query, {"type": "plan"}, text)
        return {"type": "plan", "text": text, "plan": plan}

    def _cmd_explanation(self, query):
        if self.last_answer:
            exp = self.explanation.explain_answer(self.last_answer)
            text = exp.get("explanation", "설명할 수 없어.")
            self._post_process(query, {"type": "explanation"}, text)
            return {"type": "explanation", "text": text, **exp}
        return {"type": "explanation", "text": "이전 답변이 없어."}

    def _cmd_weak(self, query):
        weak = self.curriculum.get_weak_concepts(limit=5)
        text = "[약점] " + (
            ", ".join(w["concept"] for w in weak) if weak else "없음"
        )
        self._post_process(query, {"type": "weak"}, text)
        return {"type": "weak", "text": text, "weak": weak}

    def _cmd_next(self, query):
        nxt = self.curriculum.get_next_to_learn(limit=5)
        text = "[다음] " + (
            ", ".join(n["concept"] for n in nxt) if nxt else "없음"
        )
        self._post_process(query, {"type": "next"}, text)
        return {"type": "next", "text": text, "next": nxt}

    def _cmd_personality(self, query):
        d = self.personality.describe()
        text = f"[성격] {d}"
        self._post_process(query, {"type": "personality"}, text)
        return {
            "type": "personality", "text": text,
            "traits": self.personality.stats(),
        }

    def _cmd_relationship(self, query):
        level = self.relationship.get_relationship_level()
        text = (
            f"[관계] {level} "
            f"(친밀도: {self.relationship.ensure_user()['intimacy']:.2f})"
        )
        self._post_process(query, {"type": "relationship"}, text)
        return {"type": "relationship", "text": text, "level": level}

    def _cmd_values(self, query):
        top = self.values.get_top_values()
        text = "[가치관] " + ", ".join(
            f"{v['value']}({v['weight']})" for v in top
        )
        self._post_process(query, {"type": "values"}, text)
        return {"type": "values", "text": text, "top": top}

    def _cmd_brainstorm(self, query):
        topic = self.dialogue_state.get_topic() or "지식"
        r = self.creativity.brainstorm(topic, n_ideas=3)
        if r["ideas"]:
            text = "[아이디어] " + " / ".join(
                i["idea"] for i in r["ideas"][:2]
            )
        else:
            text = "[아이디어] 아직 재료가 부족해."
        self._post_process(query, {"type": "brainstorm"}, text)
        return {"type": "brainstorm", "text": text, **r}

    def _cmd_joke(self, query):
        contradictions = self.knowledge.find_contradictions()
        concept = None
        if contradictions:
            concept = contradictions[0]["subject"]
        else:
            rows = self.knowledge.conn.execute(
                "SELECT subject FROM facts WHERE predicate = 'is' LIMIT 5"
            ).fetchall()
            if rows:
                concept = rows[0]["subject"]
        if concept:
            pun = self.humor.generate_pun(concept)
            if pun:
                text = f"[농담] {pun['setup']}. {pun['punchline']}"
                self._post_process(query, {"type": "joke"}, text)
                return {"type": "joke", "text": text, **pun}
        text = "[농담] 아직 웃긴 걸 만들 재료가 없어."
        self._post_process(query, {"type": "joke"}, text)
        return {"type": "joke", "text": text}

    def _cmd_aesthetic(self, query):
        topic = self.dialogue_state.get_topic()
        if topic:
            j = self.aesthetic.judge(topic)
            text = (
                f"[미학] '{topic}'은 {j['verdict']} "
                f"(점수: {j['score']})"
            )
            self._post_process(query, {"type": "aesthetic"}, text)
            return {"type": "aesthetic", "text": text, **j}
        text = "[미학] 평가할 대상이 없어."
        self._post_process(query, {"type": "aesthetic"}, text)
        return {"type": "aesthetic", "text": text}

    def _cmd_advice(self, query):
        topic = self.dialogue_state.get_topic() or query
        w = self.wisdom.advise(topic)
        text = f"[조언] {w['advice']}"
        self._post_process(query, {"type": "advice"}, text)
        return {"type": "advice", "text": text, **w}

    def _cmd_working_memory(self, query):
        s = self.working_memory.stats()
        text = (
            f"[작업 기억] {s['current']}/{s['capacity']} "
            f"(집중: {s['focus']})"
        )
        self._post_process(query, {"type": "working_memory"}, text)
        return {"type": "working_memory", "text": text, **s}

    def _cmd_focus(self, query):
        active = self.working_memory.get_active()
        if active:
            top = self.attention.select_focus(active, top_n=3)
            text = "[집중] " + ", ".join(
                str(t["item"].get("content", t["item"]))[:20]
                for t in top
            )
            self._post_process(query, {"type": "focus"}, text)
            return {"type": "focus", "text": text, "top": top}
        text = "[집중] 작업 기억이 비어 있어."
        self._post_process(query, {"type": "focus"}, text)
        return {"type": "focus", "text": text}

    def _cmd_skills(self, query):
        top = self.skills.get_top_skills(limit=5)
        text = "[기술] " + (
            ", ".join(f"{s['name']}({s['level']})" for s in top)
            if top else "없음"
        )
        self._post_process(query, {"type": "skills"}, text)
        return {"type": "skills", "text": text, "top": top}

    def _cmd_procedures(self, query):
        s = self.procedural.stats()
        text = f"[절차] {s['total_procedures']}개 등록됨"
        self._post_process(query, {"type": "procedures"}, text)
        return {"type": "procedures", "text": text, **s}

    def _cmd_intuition(self, query):
        s = self.intuition.stats()
        text = f"[직관] 패턴 {s['total_patterns']}개 학습됨"
        self._post_process(query, {"type": "intuition"}, text)
        return {"type": "intuition", "text": text, **s}

    def _cmd_imagine(self, query):
        topic = self.dialogue_state.get_topic()
        if not topic:
            text = "[상상] 상상할 주제가 없어. 먼저 주제를 얘기해줘."
            self._post_process(query, {"type": "imagine"}, text)
            return {"type": "imagine", "text": text}
        scenario = self.imagination.imagine(topic, n_steps=3)
        if scenario["steps"]:
            text = f"[상상] '{topic}' → " + " → ".join(
                s["event"] for s in scenario["steps"]
            )
        else:
            text = f"[상상] '{topic}'에 대해 상상할 재료가 부족해."
        self._post_process(query, {"type": "imagine"}, text)
        return {"type": "imagine", "text": text, **scenario}

    def _cmd_consciousness(self, query):
        who = self.consciousness.who_am_i()
        text = f"[의식] {who['summary']}"
        self._post_process(query, {"type": "consciousness"}, text)
        return {"type": "consciousness", "text": text, **who}

    def _cmd_consciousness_question(self, query):
        answer = self.consciousness.am_i_conscious()
        text = f"[의식] {answer['answer']}"
        self._post_process(
            query, {"type": "consciousness_question"}, text
        )
        return {
            "type": "consciousness_question", "text": text, **answer
        }

    def _cmd_state(self, query):
        r = self.consciousness.reflect_on_state()
        text = f"[상태] {r['summary']}"
        self._post_process(query, {"type": "state"}, text)
        return {"type": "state", "text": text, **r}

    def _cmd_language(self, query):
        s = self.language_acq.stats()
        text = (
            f"[언어] 아는 단어 {s['known_words']}개, "
            f"모르는 단어 {s['unknown_words']}개"
        )
        self._post_process(query, {"type": "language"}, text)
        return {"type": "language", "text": text, **s}

    def _cmd_unknown_words(self, query):
        unknown = self.language_acq.get_unknown_words(limit=10)
        text = "[모르는 단어] " + (
            ", ".join(u["word"] for u in unknown)
            if unknown else "없음"
        )
        self._post_process(query, {"type": "unknown_words"}, text)
        return {
            "type": "unknown_words", "text": text, "unknown": unknown
        }

    def _cmd_reflection_loop(self, query):
        r = self.reflection_loop.run_cycle()
        dialogue = r.get("dialogue", {}).get("dialogue", [])
        if dialogue:
            text = "[성찰] " + " / ".join(
                f"Q: {d['question'][:30]} A: {d['answer'][:40]}"
                for d in dialogue[:2]
            )
        else:
            text = "[성찰] 성찰할 내용이 없어."
        self._post_process(query, {"type": "reflection_loop"}, text)
        return {"type": "reflection_loop", "text": text, **r}

    def _cmd_self_improvement(self, query):
        r = self.self_improvement.run_cycle(auto_apply=True)
        text = (
            f"[자기 개선] 문제 {r['issues_found']}개 발견, "
            f"개선 {r['improvements_applied']}개 적용"
        )
        eff = r.get("effectiveness", {})
        if eff:
            text += (
                f" (전 {eff['issues_before']} → 후 {eff['issues_after']}, "
                f"해결 {eff['resolved_count']}개)"
            )
        self._post_process(query, {"type": "self_improvement"}, text)
        return {"type": "self_improvement", "text": text, **r}

    def _cmd_diagnose(self, query):
        r = self.self_improvement.diagnose()
        if r["issues"]:
            text = f"[진단] {r['issue_count']}개 문제: " + ", ".join(
                i["type"] for i in r["issues"][:3]
            )
        else:
            text = "[진단] 문제 없음"
        self._post_process(query, {"type": "diagnose"}, text)
        return {"type": "diagnose", "text": text, **r}

    def _cmd_improvement_history(self, query):
        improvements = self.self_improvement.get_recent_improvements(
            limit=5
        )
        if improvements:
            text = "[개선 이력] " + " / ".join(
                i["action"] for i in improvements
            )
        else:
            text = "[개선 이력] 아직 개선한 적 없음"
        self._post_process(
            query, {"type": "improvement_history"}, text
        )
        return {
            "type": "improvement_history", "text": text,
            "improvements": improvements,
        }

    def _cmd_meta_learning(self, query):
        scores = self.meta_learner.get_all_scores()
        best = self.meta_learner.best_strategy()
        text = f"[메타 학습] 최고 전략: {best}"
        self._post_process(query, {"type": "meta_learning"}, text)
        return {
            "type": "meta_learning", "text": text,
            "scores": scores, "best": best,
        }

    def _cmd_strategy_evolution(self, query):
        r = self.strategy_evolution.evolve()
        best = r.get("best_strategy")
        text = (
            f"[전략 진화] 세대 {r['generation']}, "
            f"은퇴 {r['retired']}개, 생성 {r['spawned']}개, "
            f"최고: {best['name'] if best else '없음'}"
        )
        self._post_process(query, {"type": "strategy_evolution"}, text)
        return {"type": "strategy_evolution", "text": text, **r}

    def _cmd_strategies(self, query):
        pop = self.strategy_evolution.get_population_summary()
        text = "[전략] " + " / ".join(
            f"{s['name']}({s['fitness']})" for s in pop[:5]
        )
        self._post_process(query, {"type": "strategies"}, text)
        return {
            "type": "strategies", "text": text, "population": pop
        }

    def _cmd_best_strategy(self, query):
        best = self.strategy_evolution.get_best_strategy()
        if best:
            text = (
                f"[최고 전략] {best['name']} "
                f"(최근 성공 {best['fitness']})"
            )
        else:
            text = "[최고 전략] 아직 없음"
        self._post_process(query, {"type": "best_strategy"}, text)
        return {"type": "best_strategy", "text": text, "best": best}

    def _cmd_transfer(self, query):
        topic = self.dialogue_state.get_topic()
        if topic:
            ancestors = {
                c for c, _ in self.graph.get_ancestors(topic)
            }
            target = None
            for anc in ancestors:
                children = self.graph.get_children(anc)
                for child, _ in children:
                    if child != topic:
                        target = child
                        break
                if target:
                    break
            if target:
                r = self.transfer.transfer(topic, target)
                text = (
                    f"[전이] '{topic}' → '{target}': "
                    f"{r['transferred']}개 전이"
                )
                self._post_process(query, {"type": "transfer"}, text)
                return {"type": "transfer", "text": text, **r}
        text = "[전이] 전이할 대상이 부족해."
        self._post_process(query, {"type": "transfer"}, text)
        return {"type": "transfer", "text": text}

    def _cmd_web_learn(self, query):
        topic = self.dialogue_state.get_topic()
        if not topic:
            text = (
                "[웹 학습] 학습할 주제가 없어. "
                "먼저 주제를 얘기해줘."
            )
            self._post_process(query, {"type": "web_learn"}, text)
            return {"type": "web_learn", "text": text}
        r = self.web_learner.learn_from_query(topic, max_sources=2)
        text = (
            f"[웹 학습] '{topic}': {r['facts']}개 사실, "
            f"{r['sources']}개 소스"
        )
        self._post_process(query, {"type": "web_learn"}, text)
        return {"type": "web_learn", "text": text, **r}

    def _cmd_learn_gaps(self, query):
        r = self.web_learner.auto_learn_gaps(max_gaps=3)
        text = (
            f"[공백 학습] {r['gaps_processed']}개 공백 처리, "
            f"{r['total_facts']}개 사실 습득"
        )
        self._post_process(query, {"type": "learn_gaps"}, text)
        return {"type": "learn_gaps", "text": text, **r}

    def _cmd_deduplicate(self, query):
        r = self.merger.deduplicate_facts()
        text = f"[정리] 중복 사실 {r['removed']}개 제거"
        self._post_process(query, {"type": "deduplicate"}, text)
        return {"type": "deduplicate", "text": text, **r}

    def _cmd_compress(self, query):
        r = self.compressor.compress_all(min_facts=2)
        text = f"[압축] {r['compressed_concepts']}개 개념 압축 완료"
        self._post_process(query, {"type": "compress"}, text)
        return {"type": "compress", "text": text, **r}

    def _cmd_patterns(self, query):
        r = self.compressor.extract_patterns(min_support=3)
        if r["patterns"]:
            text = "[패턴] " + " / ".join(
                f"{p['predicate']}({p['subject_count']}개)"
                for p in r["patterns"][:3]
            )
        else:
            text = "[패턴] 아직 패턴이 없어."
        self._post_process(query, {"type": "patterns"}, text)
        return {"type": "patterns", "text": text, **r}

    def _cmd_cluster(self, query):
        clusters = self.compressor.cluster_concepts(min_common=2)
        if clusters:
            text = "[클러스터] " + " / ".join(
                f"{c['shared_parent']}: {c['concepts'][:3]}"
                for c in clusters[:2]
            )
        else:
            text = "[클러스터] 아직 클러스터가 없어."
        self._post_process(query, {"type": "cluster"}, text)
        return {"type": "cluster", "text": text, "clusters": clusters}

    def _cmd_hierarchy(self, query):
        topic = self.dialogue_state.get_topic()
        if topic:
            h = self.compressor.build_hierarchy(topic)
            if h:
                text = (
                    f"[계층] '{topic}' → "
                    f"{len(h['hierarchy'])}개 조상"
                )
                self._post_process(query, {"type": "hierarchy"}, text)
                return {"type": "hierarchy", "text": text, **h}
        text = "[계층] 계층을 만들 대상이 없어."
        self._post_process(query, {"type": "hierarchy"}, text)
        return {"type": "hierarchy", "text": text}

    def _cmd_organize(self, query):
        r = self.organizer.organize_all()
        text = (
            f"[조직화] 분류 {r['categorized']}개, "
            f"관계 {r['relations_discovered']}개 발견, "
            f"온톨로지 {r['ontology_enriched']}개 강화"
        )
        self._post_process(query, {"type": "organize"}, text)
        return {"type": "organize", "text": text, **r}

    def _cmd_categorize(self, query):
        r = self.organizer.auto_categorize()
        text = (
            f"[분류] {r['categorized']}개 개념 분류, "
            f"{r['total_categories']}개 카테고리"
        )
        self._post_process(query, {"type": "categorize"}, text)
        return {"type": "categorize", "text": text, **r}

    def _cmd_taxonomy(self, query):
        r = self.organizer.build_taxonomy()
        if "error" in r:
            text = f"[분류체계] {r['error']}"
        else:
            text = f"[분류체계] 루트: {r['root']}"
        self._post_process(query, {"type": "taxonomy"}, text)
        return {"type": "taxonomy", "text": text, **r}

    def _cmd_discover_relations(self, query):
        r = self.organizer.discover_relations()
        text = f"[관계 발견] {r['discovered']}개 새로운 관계"
        self._post_process(query, {"type": "discover_relations"}, text)
        return {"type": "discover_relations", "text": text, **r}

    def _cmd_ontology(self, query):
        r = self.organizer.enrich_ontology()
        text = f"[온톨로지] {r['enriched']}개 개념 강화"
        self._post_process(query, {"type": "ontology"}, text)
        return {"type": "ontology", "text": text, **r}

    def _cmd_cleanup_graph(self, query):
        r = self.organizer.cleanup_graph()
        text = (
            f"[그래프 정리] 중복 {r['merged_duplicates']}개 통합, "
            f"{r['reinforced']}개 강화"
        )
        self._post_process(query, {"type": "cleanup_graph"}, text)
        return {"type": "cleanup_graph", "text": text, **r}

    def _cmd_categories(self, query):
        cats = self.organizer.get_categories()
        if cats:
            text = "[카테고리] " + " / ".join(
                f"{c['category']}({c['size']})" for c in cats[:5]
            )
        else:
            text = "[카테고리] 아직 카테고리 없음"
        self._post_process(query, {"type": "categories"}, text)
        return {"type": "categories", "text": text, "categories": cats}

    def _cmd_reasoning_evolution(self, query):
        r = self.reasoning_evolution.evolve()
        best = r.get("best_strategy")
        text = (
            f"[추론 진화] 세대 {r['generation']}, "
            f"은퇴 {r['retired']}개, 생성 {r['spawned']}개, "
            f"최고: {best['name'] if best else '없음'}"
        )
        self._post_process(
            query, {"type": "reasoning_evolution"}, text
        )
        return {"type": "reasoning_evolution", "text": text, **r}

    def _cmd_reasoning_strategies(self, query):
        pop = self.reasoning_evolution.get_population_summary()
        text = "[추론 전략] " + " / ".join(
            f"{s['name']}({s['fitness']})" for s in pop[:5]
        )
        self._post_process(
            query, {"type": "reasoning_strategies"}, text
        )
        return {
            "type": "reasoning_strategies", "text": text,
            "population": pop,
        }

    def _cmd_best_reasoning(self, query):
        best = self.reasoning_evolution.get_best_strategy()
        if best:
            text = (
                f"[최고 추론] {best['name']} "
                f"(최근 성공 {best['fitness']})"
            )
        else:
            text = "[최고 추론] 아직 없음"
        self._post_process(query, {"type": "best_reasoning"}, text)
        return {"type": "best_reasoning", "text": text, "best": best}

    def _cmd_reasoning_stats(self, query):
        s = self.reasoning_evolution.stats()
        text = (
            f"[추론 통계] 세대 {s['evolution_cycles']}, "
            f"총 추론 {s['total_reasonings']}회, "
            f"쿼리 유형 {s['query_types']}개"
        )
        self._post_process(query, {"type": "reasoning_stats"}, text)
        return {"type": "reasoning_stats", "text": text, **s}

    def _cmd_capability_expand(self, query):
        r = self.capability_expansion.auto_expand(max_requests=3)
        text = (
            f"[능력 확장] 감지 {r['detected']}개, "
            f"요청 {r['requested']}개"
        )
        self._post_process(query, {"type": "capability_expand"}, text)
        return {"type": "capability_expand", "text": text, **r}

    def _cmd_capabilities(self, query):
        caps = self.capability_expansion.get_implemented_capabilities()
        text = "[능력] " + (
            ", ".join(c["name"] for c in caps[:5])
            if caps else "없음"
        )
        self._post_process(query, {"type": "capabilities"}, text)
        return {
            "type": "capabilities", "text": text,
            "capabilities": caps,
        }

    def _cmd_capability_growth(self, query):
        r = self.capability_expansion.growth_report()
        text = (
            f"[능력 성장] 구현 {r['implemented_count']}개, "
            f"요청 {r['requested_count']}개, "
            f"성공률 {r['overall_success_rate']}"
        )
        self._post_process(query, {"type": "capability_growth"}, text)
        return {"type": "capability_growth", "text": text, **r}

    def _cmd_skill_evolution(self, query):
        r = self.skill_evolution.auto_evolve(
            min_level=0.5, max_new=2
        )
        text = (
            f"[기술 진화] 발견 {r['discovered']}개, "
            f"등록 {r['registered']}개"
        )
        self._post_process(query, {"type": "skill_evolution"}, text)
        return {"type": "skill_evolution", "text": text, **r}

    def _cmd_skill_combinations(self, query):
        combos = self.skill_evolution.discover_combinations(
            min_level=0.5
        )
        if combos:
            text = "[기술 조합] " + " / ".join(
                c["name"] for c in combos[:3]
            )
        else:
            text = "[기술 조합] 아직 조합 가능한 기술 없음"
        self._post_process(
            query, {"type": "skill_combinations"}, text
        )
        return {
            "type": "skill_combinations", "text": text,
            "combinations": combos,
        }

    def _cmd_skill_hierarchy(self, query):
        h = self.skill_evolution.get_skill_hierarchy()
        text = (
            f"[기술 계층] 기본 {len(h['base_skills'])}개, "
            f"조합 {len(h['composite_skills'])}개"
        )
        self._post_process(query, {"type": "skill_hierarchy"}, text)
        return {"type": "skill_hierarchy", "text": text, **h}

    def _cmd_collaborate(self, query):
        topic = self.dialogue_state.get_topic() or query
        r = self.collaboration.collaborate(topic)
        text = (
            f"[협력] {len(r.get('responses', {}))}개 에이전트 참여"
        )
        self._post_process(query, {"type": "collaborate"}, text)
        return {"type": "collaborate", "text": text, **r}

    def _cmd_trust(self, query):
        network = self.collaboration.get_trust_network()
        trusted = self.collaboration.get_most_trusted(limit=3)
        text = "[신뢰] " + (
            ", ".join(
                f"{t['agent']}({t['avg_trust']})" for t in trusted
            ) if trusted else "없음"
        )
        self._post_process(query, {"type": "trust"}, text)
        return {
            "type": "trust", "text": text,
            "network": network, "trusted": trusted,
        }

    def _cmd_collaboration_stats(self, query):
        s = self.collaboration.stats()
        text = (
            f"[협력 통계] 에이전트 {s['total_agents']}개, "
            f"협력 {s['total_collaborations']}회, "
            f"합의 {s['total_consensuses']}회"
        )
        self._post_process(
            query, {"type": "collaboration_stats"}, text
        )
        return {"type": "collaboration_stats", "text": text, **s}

    def _cmd_goal_evolution(self, query):
        r = self.goal_evolution.auto_evolve()
        text = (
            f"[목표 진화] 새 목표 {r['new_goals']}개, "
            f"우선순위 {r['priorities_evolved']}개 조정, "
            f"포기 {r['abandoned']}개"
        )
        self._post_process(query, {"type": "goal_evolution"}, text)
        return {"type": "goal_evolution", "text": text, **r}

    def _cmd_goal_list(self, query):
        goals = self.goal_evolution.get_pending_goals(limit=5)
        text = "[목표] " + (
            ", ".join(g["description"][:30] for g in goals)
            if goals else "없음"
        )
        self._post_process(query, {"type": "goal_list"}, text)
        return {"type": "goal_list", "text": text, "goals": goals}

    def _cmd_goal_stats(self, query):
        s = self.goal_evolution.stats()
        text = (
            f"[목표 통계] 전체 {s['total_goals']}개, "
            f"대기 {s['pending']}개, "
            f"완료 {s['completed']}개, "
            f"포기 {s['abandoned']}개"
        )
        self._post_process(query, {"type": "goal_stats"}, text)
        return {"type": "goal_stats", "text": text, **s}

    def _cmd_value_evolution(self, query):
        r = self.value_evolution.auto_evolve()
        text = (
            f"[가치 진화] 대화 {r['evolved_from_dialogue']}회, "
            f"새 가치 {r['new_values_discovered']}개, "
            f"충돌 {r['conflicts_found']}개 "
            f"해결 {r['conflicts_resolved']}개"
        )
        self._post_process(query, {"type": "value_evolution"}, text)
        return {"type": "value_evolution", "text": text, **r}

    def _cmd_value_conflicts(self, query):
        r = self.value_evolution.detect_conflicts()
        if r["conflicts"]:
            text = "[가치 충돌] " + " / ".join(
                f"{c['value_a']} vs {c['value_b']}"
                for c in r["conflicts"][:3]
            )
        else:
            text = "[가치 충돌] 충돌 없음"
        self._post_process(query, {"type": "value_conflicts"}, text)
        return {"type": "value_conflicts", "text": text, **r}

    def _cmd_value_stats(self, query):
        s = self.value_evolution.stats()
        text = (
            f"[가치 통계] 전체 {s['total_values']}개, "
            f"충돌 {s['total_conflicts']}개"
        )
        self._post_process(query, {"type": "value_stats"}, text)
        return {"type": "value_stats", "text": text, **s}

    def _cmd_experiment(self, query):
        r = self.experimenter.run_experiment(max_experiments=3)
        if r["experiments_run"] == 0:
            text = "[실험] 실험할 재료가 부족해."
            self._post_process(query, {"type": "experiment"}, text)
            return {"type": "experiment", "text": text, **r}

        parts = []
        for res in r["results"]:
            outcome = res["outcome"]
            if outcome == "confirmed":
                parts.append(
                    f"확인: {res.get('property') or res.get('effect') or res.get('a')}"
                )
            elif outcome == "refuted":
                parts.append(
                    f"반증: {res.get('property') or res.get('effect') or res.get('a')}"
                )
            else:
                parts.append(f"질문: {res.get('question', '')[:30]}")
        text = f"[실험] {r['experiments_run']}개 실행 — " + " / ".join(parts)
        self._post_process(query, {"type": "experiment"}, text)
        return {"type": "experiment", "text": text, **r}

    def _cmd_pending_questions(self, query):
        questions = self.experimenter.get_pending_questions(limit=5)
        if questions:
            text = "[확인할 것] " + " / ".join(
                q["question"][:40] for q in questions
            )
        else:
            text = "[확인할 것] 없음"
        self._post_process(
            query, {"type": "pending_questions"}, text
        )
        return {
            "type": "pending_questions", "text": text,
            "questions": questions,
        }

    def _cmd_performance(self, query):
        s = self.performance_tracker.stats()
        text = (
            f"[성능] 총 답변 {s['total_answers']}개, "
            f"정확도 {s['overall_accuracy']}"
        )
        self._post_process(query, {"type": "performance"}, text)
        return {"type": "performance", "text": text, **s}

    def _cmd_weak_answers(self, query):
        weak = self.performance_tracker.get_weak_answer_types(limit=5)
        if weak:
            text = "[약한 답변] " + " / ".join(
                f"{w['answer_type']}({w['accuracy']}, {w['total']}회)"
                for w in weak
            )
        else:
            text = "[약한 답변] 없음"
        self._post_process(query, {"type": "weak_answers"}, text)
        return {"type": "weak_answers", "text": text, "weak": weak}

    def _cmd_declining_strategies(self, query):
        declining = self.performance_tracker.get_declining_strategies(
            kind="reasoning_strategy", limit=5
        )
        if declining:
            text = "[악화 전략] " + " / ".join(
                f"{d['strategy']}(trend={d['trend']})"
                for d in declining
            )
        else:
            text = "[악화 전략] 없음"
        self._post_process(
            query, {"type": "declining_strategies"}, text
        )
        return {
            "type": "declining_strategies", "text": text,
            "declining": declining,
        }

    def _cmd_improving_strategies(self, query):
        improving = self.performance_tracker.get_improving_strategies(
            kind="reasoning_strategy", limit=5
        )
        if improving:
            text = "[개선 전략] " + " / ".join(
                f"{d['strategy']}(trend={d['trend']})"
                for d in improving
            )
        else:
            text = "[개선 전략] 없음"
        self._post_process(
            query, {"type": "improving_strategies"}, text
        )
        return {
            "type": "improving_strategies", "text": text,
            "improving": improving,
        }

    def _cmd_learning_events(self, query):
        s = self.learning_scheduler.stats()
        if s["total_events"] == 0:
            text = "[학습 이벤트] 아직 이벤트 없음"
        else:
            by_type = s.get("by_type", {})
            type_str = ", ".join(
                f"{k}({v})" for k, v in by_type.items()
            )
            text = (
                f"[학습 이벤트] 총 {s['total_events']}개 "
                f"— {type_str}"
            )
        self._post_process(query, {"type": "learning_events"}, text)
        return {"type": "learning_events", "text": text, **s}

    def _cmd_blame_stats(self, query):
        s = self.blame_analyzer.stats()
        if s["total_analyses"] == 0:
            text = "[원인 분석] 아직 분석 없음"
        else:
            by_cause = s.get("by_cause", {})
            cause_str = ", ".join(
                f"{k}({v})" for k, v in by_cause.items()
            )
            text = (
                f"[원인 분석] 총 {s['total_analyses']}개 "
                f"— {cause_str}"
            )
        self._post_process(query, {"type": "blame_stats"}, text)
        return {"type": "blame_stats", "text": text, **s}

    def _cmd_semantic_questions(self, query):
        questions = self.semantic_curiosity.generate_questions(limit=5)
        if questions:
            text = "[의미 질문] " + " / ".join(
                f"{q['question'][:40]}" for q in questions[:3]
            )
        else:
            text = "[의미 질문] 없음"
        self._post_process(
            query, {"type": "semantic_questions"}, text
        )
        return {
            "type": "semantic_questions", "text": text,
            "questions": questions,
        }

    def _cmd_verify_facts(self, query):
        r = self.fact_cross_verifier.verify_low_confidence_facts(
            limit=5
        )
        verified = r.get("verified_count", 0)
        if verified > 0:
            results = r.get("results", [])
            actions = {}
            for item in results:
                a = item.get("result", {}).get("action", "unknown")
                actions[a] = actions.get(a, 0) + 1
            action_str = ", ".join(
                f"{k}({v})" for k, v in actions.items()
            )
            text = (
                f"[사실 검증] {verified}개 검증 — {action_str}"
            )
        else:
            text = "[사실 검증] 검증할 사실 없음"
        self._post_process(query, {"type": "verify_facts"}, text)
        return {"type": "verify_facts", "text": text, **r}

    def _cmd_explore_stats(self, query):
        s = self.exploration.stats()
        text = (
            f"[탐색] {'실행 중' if s['running'] else '중지'} "
            f"(유휴 {s['idle_seconds']}초, 총 {s['total_explorations']}회)"
        )
        self._post_process(query, {"type": "explore_stats"}, text)
        return {"type": "explore_stats", "text": text, **s}

    def _cmd_start_exploration(self, query):
        r = self.exploration.start()
        if r["started"]:
            text = (
                f"[탐색 시작] 주기 {r['interval_sec']}초, "
                f"유휴 임계 {r['idle_threshold_sec']}초"
            )
        else:
            text = "[탐색] 이미 실행 중"
        self._post_process(query, {"type": "start_exploration"}, text)
        return {"type": "start_exploration", "text": text, **r}

    def _cmd_stop_exploration(self, query):
        r = self.exploration.stop()
        text = "[탐색 중지]" if r["stopped"] else "[탐색] 이미 중지됨"
        self._post_process(query, {"type": "stop_exploration"}, text)
        return {"type": "stop_exploration", "text": text, **r}

    def _cmd_explore_now(self, query):
        r = self.exploration._explore_cycle()
        results = r.get("results", {})
        goals = results.get("goals", {})
        curiosity = results.get("curiosity", {})
        semantic = results.get("semantic", {})
        text = (
            f"[탐색 실행] 목표 {goals.get('attempted', 0)}개 시도 "
            f"(성공 {goals.get('successes', 0)}), "
            f"호기심 {curiosity.get('pursued', 0)}개 추구 "
            f"({curiosity.get('total_facts', 0)}개 사실), "
            f"의미질문 {semantic.get('resolved', 0)}/{semantic.get('attempted', 0)} 해결"
        )
        self._post_process(query, {"type": "explore_now"}, text)
        return {"type": "explore_now", "text": text, **r}

    def _cmd_learned_summary(self, query):
        r = self.exploration.get_learned_summary(limit=5)
        recent = r.get("recent", [])
        if recent:
            parts = []
            for item in recent[-3:]:
                t = item.get("type")
                if t == "web_learn":
                    parts.append(
                        f"웹:{item.get('query', '')[:20]}({item.get('facts', 0)}개)"
                    )
                elif t == "goal_success":
                    parts.append(f"목표성공:{item.get('count', 0)}개")
                elif t == "curiosity_pursued":
                    parts.append(f"호기심:{item.get('facts', 0)}개")
            text = "[배운 것] " + " / ".join(parts)
        else:
            text = "[배운 것] 아직 없음"
        self._post_process(query, {"type": "learned_summary"}, text)
        return {"type": "learned_summary", "text": text, **r}
            # ============================================================
    # 응답 파이프라인
    # ============================================================

    def respond(self, query):
        query = query.strip()
        if not query:
            return {"type": "empty", "text": ""}

        self.exploration.mark_activity()

        try:
            self.morphology.observe([query])
            self.morphology.learn()
            self.syntax.observe([query])
            self.syntax.learn()
        except Exception:
            pass

        if not self._in_reflection:
            self.turn_count += 1

        self.emotion.update_from_text(query)
        self.working_memory.add(
            query, kind="user_input", importance=0.6
        )
        self.language_acq.observe(query)

        sentiment = "neutral"
        if self.emotion.valence > 0.2:
            sentiment = "positive"
        elif self.emotion.valence < -0.2:
            sentiment = "negative"
        self.relationship.record_interaction(sentiment=sentiment)

        special = self._handle_command(query)
        if special:
            self.last_answer = special
            return special

        # 6단계: 대기 중인 의미 질문에 대한 답변 처리
        if self.semantic_curiosity.pending_question is not None:
            try:
                result = self.semantic_curiosity.process_answer(query)
                if result and result.get("action") != "no_action":
                    text = self._format_semantic_answer_response(result)
                    self._post_process(
                        query, {"type": "semantic_answer"}, text
                    )
                    return {
                        "type": "semantic_answer",
                        "text": text,
                        **result,
                    }
            except Exception:
                pass

        intuition = self.intuition.quick_judge(query)

        resolved_query, resolved_entity = (
            self.dialogue_state.resolve_pronoun(query)
        )
        if resolved_entity:
            query = resolved_query

        if self.active_learner.is_correction(query):
            result = self.active_learner.handle_correction(query)
            text = result.get("message", "알았어.")
            self._post_process(
                query, {"type": "correction"}, text
            )
            return {"type": "correction", "text": text, **result}

        if self.active_learner.is_statement(query):
            result = self.active_learner.learn_from_user(query)
            if result["learned"] > 0:
                facts = result["facts"]
                if facts:
                    f = facts[0]
                    if f["type"] == "causes":
                        text = (
                            f"알았어. '{f['cause']}'가 "
                            f"'{f['effect']}'를 일으키는구나."
                        )
                    else:
                        text = (
                            f"알았어. '{f['subject']}'는 "
                            f"'{f['object']}'구나."
                        )
                else:
                    text = "알았어."
                self.meta_learner.record_attempt(
                    "user_teaching", True, gain=0.3
                )
                self.strategy_evolution.record_result(
                    "user_teaching", True, gain=0.3
                )
                self._post_process(
                    query, {"type": "learned"}, text
                )
                return {"type": "learned", "text": text, **result}

        if self.question_learner.is_question(query):
            self.question_learner.observe_question(query)

        # 신규: StrategyRouter로 동적 순서 결정
        try:
            try_order, strategy_name = self.strategy_router.get_try_order(query)
        except Exception:
            try_order = [
                "_answer_from_qa",
                "_answer_from_knowledge",
                "_answer_from_causal",
                "_answer_from_multi_hop",
                "_answer_from_metaphor",
                "_answer_from_world",
                "_answer_from_curriculum",
                "_answer_from_creativity",
                "_answer_from_wisdom",
                "_answer_from_procedural",
                "_answer_from_qa_engine",
            ]
            strategy_name = "direct_fact"

        for fn_name in try_order:
            fn = getattr(self, fn_name, None)
            if fn is None:
                continue
            try:
                answer = fn(query)
            except Exception:
                answer = None
            if answer:
                return self._finalize(query, answer, intuition)

        self._collect_about(query)
        for fn_name in ("_answer_from_qa", "_answer_from_knowledge"):
            fn = getattr(self, fn_name, None)
            if fn is None:
                continue
            try:
                answer = fn(query)
            except Exception:
                answer = None
            if answer:
                self.meta_learner.record_attempt(
                    "web_search", True, gain=0.4
                )
                self.strategy_evolution.record_result(
                    "web_search", True, gain=0.4
                )
                return self._finalize(query, answer, intuition)

        semantic_q = None
        try:
            semantic_q = self.semantic_curiosity.pick_question()
        except Exception:
            pass
        if semantic_q:
            text = semantic_q["question"]
            self._post_process(
                query, {"type": "semantic_curious"}, text
            )
            return {
                "type": "semantic_curious",
                "text": text,
                "question": semantic_q,
            }

        gap = self.curiosity.pick_question()
        if gap:
            text = gap["question"]
            self._post_process(query, {"type": "curious"}, text)
            return {"type": "curious", "text": text, "gap": gap}

        text = f"'{query}'에 대해 아직 배우지 못했어. 알려줄래?"
        unknown_answer = {"type": "unknown", "query": query}
        try:
            verification = self.answer_verifier.verify(
                unknown_answer, query
            )
        except Exception as e:
            verification = {
                "correct": False,
                "confidence": 0.0,
                "method": "verifier_error",
                "evidence": {"error": str(e)},
                "needs_learning": True,
                "timestamp": 0,
            }
        try:
            self.performance_tracker.record_answer(
                query, "unknown", verification
            )
        except Exception:
            pass
        try:
            self.learning_scheduler.on_unknown(query)
        except Exception:
            pass
        self.meta_learner.record_attempt(
            "web_search", False, gain=0.0
        )
        self.strategy_evolution.record_result(
            "web_search", False, gain=0.0
        )
        self._post_process(query, {"type": "unknown"}, text)
        return {
            "type": "unknown", "query": query, "text": text,
            "verification": verification,
        }

    def _format_semantic_answer_response(self, result):
        action = result.get("action", "")
        if action == "confirm_causal":
            return (
                f"알았어. '{result['cause']}'가 "
                f"'{result['effect']}'를 일으킨다는 거구나."
            )
        if action == "weaken_causal":
            return (
                f"알았어. '{result['cause']}'가 "
                f"'{result['effect']}'를 일으키는 게 아니구나."
            )
        if action == "resolve_contradiction":
            kept = result.get("kept")
            if kept == "is":
                return (
                    f"알았어. '{result['subject']}'는 "
                    f"'{result['object']}'인 거구나."
                )
            return (
                f"알았어. '{result['subject']}'는 "
                f"'{result['object']}'가 아닌 거구나."
            )
        if action == "confirm_inheritance":
            return (
                f"알았어. '{result['child']}'도 "
                f"'{result['property']}'를 가지고 있구나."
            )
        if action == "deny_inheritance":
            return (
                f"알았어. '{result['child']}'는 "
                f"'{result['property']}'를 가지고 있지 않구나."
            )
        if action == "confirm_relation":
            return (
                f"알았어. '{result['a']}'와 "
                f"'{result['b']}'는 관련이 있구나."
            )
        if action == "deny_relation":
            return (
                f"알았어. '{result['a']}'와 "
                f"'{result['b']}'는 관련이 없구나."
            )
        return "알았어."

    def _finalize(self, query, answer, intuition=None):
        """답변 최종화. 문법 오류 수정."""
        text = self.nlg.answer_to_sentence(answer)
        text = self.emotion.affect_response(text)
        text = self.personality.style_response(text)
        text = self.relationship.style_for_user(text)
        self.last_answer = answer
        self._post_process(query, answer, text)

        answer_type = answer.get("type", "general")

        try:
            verification = self.answer_verifier.verify(answer, query)
        except Exception as e:
            verification = {
                "correct": True,
                "confidence": 0.5,
                "method": "verifier_error",
                "evidence": {"error": str(e)},
                "needs_learning": False,
                "timestamp": 0,
            }

        success = verification["correct"]
        confidence = verification["confidence"]

        try:
            self.performance_tracker.record_answer(
                query, answer_type, verification
            )
        except Exception:
            pass

        repair_result = None
        if not success:
            try:
                repair_result = self.repair_engine.repair(
                    query, answer, verification
                )
            except Exception as e:
                repair_result = {
                    "repaired": [],
                    "reason": f"repair_error: {e}",
                }
            try:
                self.learning_scheduler.on_answer_failure(
                    query, answer_type, verification
                )
            except Exception:
                pass

        self.skills.auto_practice_from_dialogue(
            query, answer_type, success=success
        )

        self._record_reasoning(
            answer_type, query,
            success=success, confidence=confidence,
        )

        words = query.split()
        if words:
            self.intuition.learn_pattern(words[0], answer_type)

        result = {
            **answer, "text": text,
            "verification": verification,
        }
        if repair_result is not None:
            result["repair"] = repair_result
        return result

    def _record_reasoning(self, answer_type, query,
                          success=True, confidence=0.7):
        strategy = self._get_answer_strategy(answer_type)

        query_type = None
        if "?" in query:
            query_type = self.qa.classify_question(query)

        self.reasoning_evolution.record_reasoning(
            strategy, success=success, confidence=confidence,
            query_type=query_type,
        )

    def _post_process(self, query, answer, text):
        """후처리.

        수정: 턴 카운트 기반 트리거 제거 → LearningScheduler 이벤트로 통합.
        """
        if text:
            self.question_learner.observe_answer(text)
        self.episodic.record(
            query,
            text or json.dumps(answer, ensure_ascii=False),
        )
        self.dialogue_state.add_turn(query, text or "")
        self.chat_history.append((query, answer))
        if self.enable_voice and text:
            voice.speak(text)

        if self._in_reflection:
            return

        # 이벤트 기반 학습 스케줄러 확인 (30초 스로틀링)
        try:
            self.learning_scheduler.check_and_run()
        except Exception:
            pass

        # 턴 카운트 기반 트리거 제거.
        # 대신 이벤트가 발생하면 LearningScheduler가 처리한다.
        # - 답변 실패 → on_answer_failure
        # - unknown → on_unknown
        # - 모순 → check_and_run 내부
        # - 낮은 정확도 → check_and_run 내부
        # - 호기심 학습 → curiosity_learned
        # - 실험 확인 → experiment_confirmed

    # ============================================================
    # 답변 함수들
    # ============================================================

    def _answer_from_qa(self, query):
        words = query.split()
        keywords = []
        for word in words:
            stem, _ = self.morphology.strip(word)
            if stem and len(stem) >= 2:
                keywords.append(stem)
        if not keywords:
            return None
        exact = self.knowledge.query_qa_pairs(
            question=query, limit=3
        )
        if exact:
            return {
                "type": "qa_answer", "match": "exact",
                "pairs": [
                    {
                        "question": p["question"],
                        "answer": p["answer"],
                        "confidence": p["confidence"],
                    }
                    for p in exact
                ],
            }
        matched = self.knowledge.find_qa_by_keywords(
            keywords, limit=3
        )
        if matched:
            return {
                "type": "qa_answer", "match": "keyword",
                "pairs": [
                    {
                        "question": p["question"],
                        "answer": p["answer"],
                        "confidence": p["confidence"],
                    }
                    for p in matched
                ],
            }
        return None

    def _answer_from_knowledge(self, query):
        """지식 답변.

        수정: subject 외 object/relation 조회 추가.
        """
        words = query.split()
        stems = []
        for word in words:
            stem, _ = self.morphology.strip(word)
            if stem and len(stem) >= 2:
                stems.append(stem)
        if not stems:
            return None

        facts, inferences, transfers = [], [], []
        seen_facts = set()

        for stem in stems:
            # subject 조회
            for f in self.knowledge.query_facts(subject=stem)[:3]:
                key = (f["subject"], f["predicate"], f["object"])
                if key not in seen_facts:
                    seen_facts.add(key)
                    facts.append({
                        "subject": f["subject"],
                        "predicate": f["predicate"],
                        "object": f["object"],
                        "confidence": f.get("confidence", 0.5),
                    })

            # 신규: object 조회
            for f in self.knowledge.query_facts(obj=stem)[:3]:
                key = (f["subject"], f["predicate"], f["object"])
                if key not in seen_facts:
                    seen_facts.add(key)
                    facts.append({
                        "subject": f["subject"],
                        "predicate": f["predicate"],
                        "object": f["object"],
                        "confidence": f.get("confidence", 0.5),
                    })

        if len(stems) >= 2:
            for i in range(len(stems)):
                for j in range(i + 1, len(stems)):
                    result, conf, reason = self.inference.is_a(
                        stems[i], stems[j]
                    )
                    if result:
                        inferences.append({
                            "subject": stems[i],
                            "object": stems[j],
                            "confidence": conf,
                            "reason": reason,
                        })
                    has, source, conf = self.graph.inherits_property(
                        stems[i], stems[j]
                    )
                    if has:
                        transfers.append({
                            "subject": stems[i],
                            "property": stems[j],
                            "source": source,
                            "confidence": conf,
                        })

        if not (facts or inferences or transfers):
            return None
        return {
            "type": "answer", "facts": facts,
            "inferences": inferences, "transfers": transfers,
        }

    def _answer_from_causal(self, query):
        words = query.split()
        stems = []
        for word in words:
            stem, _ = self.morphology.strip(word)
            if stem and len(stem) >= 2:
                stems.append(stem)
        if not stems:
            return None
        is_effect_query = self._has_routing_trigger(
            query, "causal_effect"
        )
        is_cause_query = self._has_routing_trigger(
            query, "causal_cause"
        )
        for stem in stems:
            if is_effect_query:
                effects = self.causal.get_effects(stem)
                if effects:
                    return {
                        "type": "causal", "cause": stem,
                        "effects": [
                            {
                                "effect": e["effect"],
                                "strength": e["strength"],
                            }
                            for e in effects[:3]
                        ],
                    }
            if is_cause_query:
                causes = self.causal.get_causes(stem)
                if causes:
                    return {
                        "type": "causal", "effect": stem,
                        "causes": [
                            {
                                "cause": c["cause"],
                                "strength": c["strength"],
                            }
                            for c in causes[:3]
                        ],
                    }
        return None

    def _answer_from_multi_hop(self, query):
        """다단계 추론.

        수정: O(n²) → 상위 후보만.
        """
        words = query.split()
        stems = []
        for word in words:
            stem, _ = self.morphology.strip(word)
            if stem and len(stem) >= 2:
                stems.append(stem)
        if len(stems) < 2:
            return None

        # 상위 후보만 (최대 4개)
        candidates = stems[:4]
        for i in range(len(candidates)):
            for j in range(len(candidates)):
                if i == j:
                    continue
                paths = self.multi_hop.reason(
                    candidates[i], candidates[j], max_hops=4
                )
                if paths:
                    return {
                        "type": "multi_hop",
                        "start": candidates[i],
                        "goal": candidates[j],
                        "paths": paths[:3],
                    }
        return None

    def _answer_from_metaphor(self, query):
        if not self._has_routing_trigger(query, "metaphor"):
            return None
        words = query.split()
        stems = []
        for word in words:
            stem, _ = self.morphology.strip(word)
            if stem and len(stem) >= 2:
                stems.append(stem)
        if stems:
            metaphors = self.metaphor.generate_metaphor(stems[0])
            if metaphors:
                return {
                    "type": "metaphor",
                    "concept": stems[0],
                    "metaphors": metaphors,
                }
        return None

    def _answer_from_world(self, query):
        words = query.split()
        stems = []
        for word in words:
            stem, _ = self.morphology.strip(word)
            if stem and len(stem) >= 2:
                stems.append(stem)
        if not stems:
            return None
        for stem in stems:
            physical = self.world.query_physical(stem)
            if physical:
                return {
                    "type": "world",
                    "concept": stem,
                    "physical": physical,
                }
        return None

    def _answer_from_curriculum(self, query):
        if not self._has_routing_trigger(query, "curriculum"):
            return None
        nxt = self.curriculum.get_next_to_learn(limit=3)
        if nxt:
            return {"type": "curriculum", "next": nxt}
        return None

    def _answer_from_creativity(self, query):
        if not self._has_routing_trigger(query, "creativity"):
            return None
        words = query.split()
        stems = []
        for word in words:
            stem, _ = self.morphology.strip(word)
            if stem and len(stem) >= 2:
                stems.append(stem)
        if stems:
            combo = self.creativity.combine(
                stems[0], stems[-1]
            )
            if combo:
                return {
                    "type": "creativity", "creation": combo
                }
        return None

    def _answer_from_wisdom(self, query):
        if not self._has_routing_trigger(query, "wisdom"):
            return None
        w = self.wisdom.advise(query)
        return {"type": "advice", "advice": w}

    def _answer_from_procedural(self, query):
        """절차 답변.

        수정: substring 매칭 개선.
        """
        matches = self.procedural.find_procedure(query)
        if matches:
            # 정확 매칭 우선, 없으면 첫 번째
            query_lower = query.lower()
            exact = [
                m for m in matches
                if (m.get("name") or "").lower() == query_lower
            ]
            proc = exact[0] if exact else matches[0]
            return {
                "type": "procedure",
                "name": proc["name"],
                "steps": proc["steps"],
                "description": proc.get("description"),
            }
        return None

    def _answer_from_qa_engine(self, query):
        if "?" not in query:
            return None
        result = self.qa.answer(query)
        if result.get("answer"):
            return {
                "type": "deep_qa",
                "question_type": result["question_type"],
                "answer": result["answer"],
            }
        return None

    def _collect_about(self, query):
        words = query.split()
        stems = []
        for word in words:
            stem, _ = self.morphology.strip(word)
            if stem and len(stem) >= 2:
                stems.append(stem)
        topic = stems[0] if stems else query
        self.autonomy.run_cycle(topic=topic)

    def save_question_learner(self):
        if self.question_learner_path:
            self.question_learner.save(self.question_learner_path)

    def close(self):
        try:
            self.exploration.stop()
        except Exception:
            pass

        self.save_question_learner()
        self.knowledge.close()
        self.data.close()
        self.episodic.close()
        self.causal.close()
        self.hypothesis_store.close()
        try:
            self.performance_tracker.close()
        except Exception:
            pass
        for attr in (
            "morphology", "syntax", "question_learner", "analogy",
            "active_learner", "consolidation", "nlg", "concept_former",
            "emotion", "world", "metaphor", "narrative", "personality",
            "values", "wisdom", "procedural", "skills", "intuition",
            "reading", "summarizer", "qa", "language_acq",
            "meta_learner", "strategy_evolution", "transfer",
            "compressor", "organizer", "reasoning_evolution",
            "skill_evolution", "goal_evolution", "value_evolution",
        ):
            obj = getattr(self, attr, None)
            if obj is not None and hasattr(obj, "close"):
                try:
                    if getattr(obj, "_owns_store", True):
                        obj.close()
                except Exception:
                    pass


def main():
    p = argparse.ArgumentParser(description="Jarvis")
    p.add_argument("--knowledge-db", default="knowledge.db")
    p.add_argument("--data-db", default="data.db")
    p.add_argument("--episodes-db", default="episodes.db")
    p.add_argument("--causal-db", default="causal.db")
    p.add_argument("--hypothesis-db", default="hypotheses.db")
    p.add_argument("--performance-db", default="performance.db")
    p.add_argument("--lang", required=True)
    p.add_argument(
        "--question-learner-path", default="question_learner.json"
    )
    p.add_argument("--cmd", default=None)
    p.add_argument("--exit-commands", default="exit,quit,종료,끝")
    p.add_argument("--voice", action="store_true")
    p.add_argument(
        "--explore", action="store_true",
        help="자율 탐색 백그라운드 루프 시작",
    )
    p.add_argument(
        "--explore-interval", type=int, default=60,
        help="탐색 확인 주기 (초)",
    )
    p.add_argument(
        "--explore-idle", type=int, default=60,
        help="유휴 임계 시간 (초)",
    )
    args = p.parse_args()

    jarvis = Jarvis(
        args.knowledge_db, args.data_db, lang=args.lang,
        question_learner_path=args.question_learner_path,
        episodes_db=args.episodes_db, causal_db=args.causal_db,
        enable_voice=args.voice, hypothesis_db=args.hypothesis_db,
        performance_db=args.performance_db,
    )
    exit_commands = set(
        c.strip() for c in args.exit_commands.split(",")
    )

    if args.explore:
        r = jarvis.exploration.start(
            interval_sec=args.explore_interval,
            idle_threshold_sec=args.explore_idle,
        )
        if r.get("started"):
            print(
                f"[탐색] 백그라운드 시작 "
                f"(주기 {r['interval_sec']}초, "
                f"유휴 {r['idle_threshold_sec']}초)"
            )

    if args.cmd:
        response = jarvis.respond(args.cmd)
        print(json.dumps(response, ensure_ascii=False, indent=2))
        jarvis.close()
        return

    try:
        while True:
            try:
                if args.voice:
                    line = voice.listen()
                    if line is None:
                        continue
                    print(f"> {line}")
                else:
                    line = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if line in exit_commands:
                break
            if not line:
                continue
            response = jarvis.respond(line)
            print(
                response.get(
                    "text",
                    json.dumps(response, ensure_ascii=False),
                )
            )
    finally:
        jarvis.close()


if __name__ == "__main__":
    main()
    
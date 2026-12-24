"""autonomous_ai — 스스로 학습하는 자율 AI."""

from .hypothesis import (
    Hypothesis,
    HypothesisStore,
    LearningLoop,
    Predictor,
    Verifier,
    BlameAssigner,
    DirectBlameAssigner,
    Repairer,
    ConsistencyChecker,
    verdict_priority,
    VERDICT_SOURCES,
    KEY_FIELDS,
)
from .active_experiment import ActiveExperimenter
from .knowledge import KnowledgeStore
from .knowledge_graph import KnowledgeGraph
from .morphology import MorphologyLearner
from .syntax import SyntaxLearner
from .extractor import FactExtractor
from .inference import InferenceEngine
from .question_learner import QuestionLearner
from .query_learner import QueryLearner
from .data_store import DataStore
from .data_collector import WikipediaCollector, WebCollector
from .faq_collector import FAQCollector
from .autonomy import AutonomyLoop
from .jarvis import Jarvis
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
from .multi_agent import MultiAgentSystem, Agent
from . import voice

__all__ = [
    "Hypothesis", "HypothesisStore", "LearningLoop",
    "Predictor", "Verifier", "BlameAssigner",
    "DirectBlameAssigner", "Repairer",
    "ConsistencyChecker",
    "verdict_priority", "VERDICT_SOURCES", "KEY_FIELDS",
    "ActiveExperimenter",
    "KnowledgeStore", "KnowledgeGraph", "MorphologyLearner",
    "SyntaxLearner",
    "FactExtractor", "InferenceEngine", "QuestionLearner",
    "QueryLearner",
    "DataStore", "WikipediaCollector",
    "WebCollector",
    "FAQCollector", "AutonomyLoop",
    "Jarvis",
    "EpisodicMemory", "CuriosityEngine",
    "RuleBasedNLG",
    "CausalGraph", "AnalogyEngine", "Metacognition",
    "ActiveLearner",
    "DialogueState", "ConsolidationEngine",
    "BeliefRevisionEngine",
    "ConceptFormer", "MultiHopReasoner", "ExplanationEngine",
    "GoalSystem", "EmotionState", "SelfReflection",
    "Planner", "DreamEngine", "WorldModel",
    "LearningCurriculum",
    "MetaphorEngine", "NarrativeEngine", "SocialReasoner",
    "Personality", "RelationshipManager", "ValueSystem",
    "CreativityEngine", "HumorEngine", "AestheticEngine",
    "WisdomEngine",
    "WorkingMemory", "AttentionSystem", "ProceduralMemory",
    "SkillSystem",
    "IntuitionEngine", "ImaginationEngine", "Consciousness",
    "ReadingEngine", "WritingEngine", "Summarizer",
    "QuestionAnswerer",
    "LanguageAcquisition", "TranslationEngine", "DebateEngine",
    "ReflectionLoop", "SelfImprovement", "MetaLearner",
    "StrategyEvolution",
    "TransferLearner", "KnowledgeMerger", "WebLearner",
    "KnowledgeCompressor",
    "KnowledgeOrganizer", "ReasoningEvolution",
    "CapabilityExpansion", "SkillEvolution",
    "CollaborationManager",
    "GoalEvolution", "ValueEvolution",
    "MultiAgentSystem", "Agent", "voice",
]
"""ForgeAI contracts – Pydantic v2 models for all stage I/O."""
from __future__ import annotations

import hashlib
import json
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class CoverageStatus(str, Enum):
    document_supported = "document_supported"
    tool_supported = "tool_supported"
    partial = "partial"
    missing = "missing"
    conflicting = "conflicting"


class ResponseStatus(str, Enum):
    answered = "answered"
    refused = "refused"
    insufficient_evidence = "insufficient_evidence"
    clarification_needed = "clarification_needed"


class EvalOrigin(str, Enum):
    generated = "generated"
    human = "human"


class EvalType(str, Enum):
    answerable = "answerable"
    refusal = "refusal"
    insufficient_evidence = "insufficient_evidence"
    ambiguous = "ambiguous"
    cross_document = "cross_document"


class FailureCategory(str, Enum):
    retrieval_miss = "retrieval_miss"
    prompt_defect = "prompt_defect"
    hallucination = "hallucination"
    wrong_refusal = "wrong_refusal"
    operational = "operational"


class JudgeVerdict(str, Enum):
    pass_ = "pass"
    fail = "fail"
    abstain = "abstain"
    disagreement = "judge_disagreement"


class PromotionDecision(str, Enum):
    promoted = "promoted"
    rolled_back = "rolled_back"
    inconclusive = "inconclusive"


class StopReason(str, Enum):
    gate_passed = "gate_passed"
    iterations_exhausted = "iterations_exhausted"
    no_fix_available = "no_fix_available"
    budget_exceeded = "budget_exceeded"
    paused_quota = "paused_quota"
    operational_failure = "operational_failure"


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

class SourceLocator(BaseModel):
    document_id: str
    file_path: str
    locator_type: str                      # "page", "row", "heading", "line"
    value: int | str


class EvidenceRecord(BaseModel):
    record_id: str
    document_id: str
    file_path: str
    locator: SourceLocator
    text: str
    token_count: int = 0
    chunk_index: int = 0


class IngestionManifest(BaseModel):
    schema_version: str = "1.0"
    corpus_id: str
    source_digest: str                     # hash of all source file hashes
    files: list[dict[str, Any]] = Field(default_factory=list)
    excluded_files: list[dict[str, Any]] = Field(default_factory=list)
    record_count: int = 0
    tokenizer: str = "cl100k_base"
    chunk_size_tokens: int = 180
    chunk_overlap_tokens: int = 30


# ---------------------------------------------------------------------------
# Requirements
# ---------------------------------------------------------------------------

class TopicCoverage(BaseModel):
    topic: str
    status: CoverageStatus
    evidence_spans: list[dict[str, Any]] = Field(default_factory=list)
    tool_dependency: Optional[str] = None
    notes: str = ""


class IntakeQuestion(BaseModel):
    question: str
    priority: str                          # "scope", "refusal", "tool", "tone", "other"
    answered: bool = False
    answer: str = ""
    skipped: bool = False


class Requirements(BaseModel):
    schema_version: str = "1.0"
    brief_hash: str
    scope: str
    audience: str
    tone: str
    allowed_tasks: list[str] = Field(default_factory=list)
    required_topics: list[TopicCoverage] = Field(default_factory=list)
    must_refuse: list[str] = Field(default_factory=list)
    missing_prerequisites: list[str] = Field(default_factory=list)
    questions: list[IntakeQuestion] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    unattended: bool = False


# ---------------------------------------------------------------------------
# Agent definition
# ---------------------------------------------------------------------------

class ToolConfig(BaseModel):
    tool_id: str
    rationale: str
    permissions: list[str] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)


class RetrievalConfig(BaseModel):
    lexical_weight: float = 1.0
    dense_weight: float = 0.0
    candidate_count: int = 20
    top_k: int = 6
    evidence_budget_tokens: int = 3200
    use_rank_fusion: bool = False


class AgentDefinition(BaseModel):
    schema_version: str = "1.0"
    agent_id: str
    definition_hash: str = ""
    prompt_hash: str = ""
    runtime_model: str
    provider: str = "ollama"
    reasoning_effort: Optional[str] = None
    system_prompt: str
    source_manifest: str                   # relative path to manifest
    chunking: dict[str, Any] = Field(default_factory=dict)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    tools: list[ToolConfig] = Field(default_factory=list)
    output_schema: dict[str, Any] = Field(default_factory=dict)
    capability_limits: list[str] = Field(default_factory=list)

    def compute_hashes(self) -> None:
        prompt_bytes = self.system_prompt.encode()
        self.prompt_hash = hashlib.sha256(prompt_bytes).hexdigest()[:16]
        defn = self.model_dump(exclude={"definition_hash", "prompt_hash"})
        self.definition_hash = hashlib.sha256(
            json.dumps(defn, sort_keys=True).encode()
        ).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Agent response
# ---------------------------------------------------------------------------

class Citation(BaseModel):
    document_id: str
    locator: str
    excerpt: str = ""


class AgentResponse(BaseModel):
    status: ResponseStatus
    answer: str = ""
    clarification_request: str = ""
    citations: list[Citation] = Field(default_factory=list)
    tool_traces: list[dict[str, Any]] = Field(default_factory=list)
    domain_fields: dict[str, Any] = Field(default_factory=dict)
    schema_repair_count: int = 0
    operational_error: Optional[str] = None


# ---------------------------------------------------------------------------
# Eval cases
# ---------------------------------------------------------------------------

class EvidenceAnchor(BaseModel):
    document_id: str
    locator: str
    span: str


class EvalCase(BaseModel):
    case_id: str
    origin: EvalOrigin = EvalOrigin.generated
    eval_type: EvalType
    question: str
    expected_status: ResponseStatus
    expected_facts: list[str] = Field(default_factory=list)
    accepted_variants: list[str] = Field(default_factory=list)
    evidence_anchors: list[EvidenceAnchor] = Field(default_factory=list)
    expected_tool: Optional[str] = None
    scope_boundary: str = ""               # for refusal cases
    ambiguity_followup: str = ""           # for ambiguous cases
    lexical_overlap: float = 0.0
    split: str = "development"             # "development" or "holdout"
    generation_metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Judge results
# ---------------------------------------------------------------------------

class DimensionScore(BaseModel):
    name: str
    passed: bool
    rationale: str = ""
    unsupported_claims: list[str] = Field(default_factory=list)


class CaseResult(BaseModel):
    case_id: str
    definition_hash: str
    verdict: JudgeVerdict
    dimensions: list[DimensionScore] = Field(default_factory=list)
    failure_category: Optional[FailureCategory] = None
    failure_confidence: float = 0.0
    retrieval_hit: Optional[bool] = None
    latency_s: float = 0.0
    operational_error: Optional[str] = None
    repeat_judged: bool = False
    agent_response: Optional[AgentResponse] = None


# ---------------------------------------------------------------------------
# Iteration
# ---------------------------------------------------------------------------

class PatchRecord(BaseModel):
    iteration: int
    failure_cluster: str
    failure_category: FailureCategory
    diff: str
    before_pass_count: int
    after_pass_count: int
    critical_regressions: int = 0
    decision: PromotionDecision
    time_s: float = 0.0


# ---------------------------------------------------------------------------
# Scorecard & report
# ---------------------------------------------------------------------------

class WilsonInterval(BaseModel):
    lower: float
    upper: float
    n: int
    k: int


class CategoryRate(BaseModel):
    category: str
    passed: int
    total: int
    rate: float
    wilson: WilsonInterval


class Scorecard(BaseModel):
    schema_version: str = "1.0"
    agent_id: str
    definition_hash: str
    development_pass_count: int
    development_total: int
    development_rate: float
    development_wilson: WilsonInterval
    holdout_pass_count: Optional[int] = None
    holdout_total: Optional[int] = None
    holdout_rate: Optional[float] = None
    holdout_wilson: Optional[WilsonInterval] = None
    controls_pass_count: Optional[int] = None
    controls_total: Optional[int] = None
    controls_rate: Optional[float] = None
    category_rates: list[CategoryRate] = Field(default_factory=list)
    retrieval_hit_at_k: Optional[float] = None
    unsupported_claim_count: int = 0
    wrong_refusal_count: int = 0
    judge_abstention_count: int = 0
    judge_disagreement_count: int = 0
    operational_error_count: int = 0
    mean_latency_s: float = 0.0
    stop_reason: StopReason
    iterations: int = 0
    patches: list[PatchRecord] = Field(default_factory=list)


class RunManifest(BaseModel):
    schema_version: str = "1.0"
    run_id: str
    agent_id: str = ""
    profile: str = "ollama"
    demo_mode: bool = False
    runtime_model: str
    judge_model: str
    runtime_model_digest: str = ""
    judge_model_digest: str = ""
    prompt_files: dict[str, str] = Field(default_factory=dict)   # name -> sha256
    token_usage: dict[str, int] = Field(default_factory=dict)
    repair_iterations: list[dict[str, Any]] = Field(default_factory=list)
    stop_status: StopReason
    wall_time_s: float = 0.0
    budget_s: Optional[float] = None
    known_limitations: list[str] = Field(default_factory=list)

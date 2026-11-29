"""ForgeAI agent runtime – execute queries against a loaded agent bundle."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel

from forgeai.contracts import (
    AgentDefinition,
    AgentResponse,
    Citation,
    ResponseStatus,
)
from forgeai.llm import LLMClient, SchemaValidationError
from forgeai.runtime.generator import build_runtime_system_prompt


ANSWER_SCHEMA = {
    "type": "object",
    "required": ["status", "answer", "citations"],
    "properties": {
        "status": {
            "type": "string",
            "enum": ["answered", "refused", "insufficient_evidence", "clarification_needed"],
        },
        "answer": {"type": "string"},
        "clarification_request": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["document_id", "locator"],
                "properties": {
                    "document_id": {"type": "string"},
                    "locator": {"type": "string"},
                    "excerpt": {"type": "string"},
                },
            },
        },
    },
}


class RawAnswer(BaseModel):
    status: str = "answered"
    answer: Any = ""
    clarification_request: Any = ""
    citations: Any = []


def _format_answer_text(val: Any, indent: int = 0) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        lines = []
        pad = "  " * indent
        for k, v in val.items():
            label = str(k).replace("_", " ")
            if isinstance(v, (dict, list)):
                lines.append(f"{pad}• {label}:\n{_format_answer_text(v, indent + 1)}")
            else:
                lines.append(f"{pad}• {label}: {v}")
        return "\n".join(lines)
    if isinstance(val, list):
        return "\n".join(_format_answer_text(x, indent) for x in val)
    return str(val)


class AgentRuntime:
    """Loads an agent bundle and answers questions."""

    def __init__(
        self,
        agent_def: AgentDefinition,
        retriever: Any,  # forgeai.retrieval.Retriever
        llm: LLMClient,
    ) -> None:
        self.agent_def = agent_def
        self.retriever = retriever
        self.llm = llm
        self._history: list[dict[str, str]] = []
        self._tool_dispatch_count = 0
        self._max_tool_calls = 2

    def reset_history(self) -> None:
        self._history = []

    def answer(
        self,
        question: str,
        *,
        frozen_evidence: Optional[list[dict[str, Any]]] = None,
        reset_history: bool = False,
    ) -> tuple[AgentResponse, dict[str, Any]]:
        """
        Answer a question. Returns (AgentResponse, metadata_dict).
        `frozen_evidence` pins retrieval for deterministic eval (don't use in chat).
        """
        if reset_history:
            self.reset_history()

        t0 = time.perf_counter()
        import re
        clean_q = (question or "").strip()
        if not re.search(r"[A-Za-z0-9]", clean_q):
            resp = AgentResponse(
                status=ResponseStatus.clarification_needed,
                clarification_request="Please ask a question with specific words or identifiers related to the assistant's documents.",
                answer="Please ask a question with specific words or identifiers related to the assistant's documents.",
            )
            return resp, {"latency_s": round(time.perf_counter() - t0, 4), "passages_retrieved": 0, "usage": {}}

        if len(clean_q) > 4000:
            clean_q = clean_q[:1500] + " ... " + clean_q[-2000:]

        # 1. Retrieve evidence (or use frozen)
        passages = frozen_evidence if frozen_evidence is not None else self.retriever.retrieve(clean_q)

        # 2. Build system prompt with evidence
        sys_prompt = build_runtime_system_prompt(self.agent_def, passages)

        # 3. Build messages
        messages: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        for h in self._history[-6:]:  # bounded history
            messages.append(h)
        messages.append({"role": "user", "content": clean_q})

        # 4. Call LLM with structured output
        schema_repair_count = 0
        operational_error: Optional[str] = None
        raw_answer: Optional[RawAnswer] = None
        usage: dict[str, Any] = {}

        try:
            raw_answer, usage = self.llm.chat_structured(
                messages,
                RawAnswer,
                temperature=0.0,
                max_repair_attempts=1,
            )
        except SchemaValidationError as e:
            schema_repair_count = 1
            operational_error = f"Schema repair failed: {e}"
        except Exception as e:
            operational_error = f"LLM error: {e}"

        t1 = time.perf_counter()

        # 5. Validate citations (handle list, dict-of-refs, single dict, or "[1]" index refs)
        valid_doc_ids = {p["document_id"] for p in passages}
        citations: list[Citation] = []
        seen_cits: set[tuple[str, str]] = set()

        def _resolve_doc_id(raw_did: str) -> str:
            cleaned = raw_did.strip().strip("[]")
            if cleaned in valid_doc_ids:
                return cleaned
            if cleaned.isdigit() and passages:
                idx = int(cleaned) - 1
                if 0 <= idx < len(passages):
                    return passages[idx]["document_id"]
            # Check "[N]" or known doc_id substring inside raw_did
            import re
            for vid in valid_doc_ids:
                if vid in raw_did:
                    return vid
            m = re.search(r"\[(\d+)\]", raw_did)
            if m and passages:
                idx = int(m.group(1)) - 1
                if 0 <= idx < len(passages):
                    return passages[idx]["document_id"]
            return cleaned if not cleaned else raw_did

        raw_cits = raw_answer.citations if raw_answer else []
        cit_items: list[Any] = []
        if isinstance(raw_cits, dict):
            if "document_id" in raw_cits:
                cit_items = [raw_cits]
            else:
                for k, v in raw_cits.items():
                    if isinstance(v, list):
                        for sub in v:
                            cit_items.append((sub, k) if not isinstance(sub, dict) else sub)
                    else:
                        cit_items.append((v, k) if not isinstance(v, dict) else v)
        elif isinstance(raw_cits, list):
            cit_items = raw_cits
        elif raw_cits:
            cit_items = [raw_cits]

        if raw_answer:
            for c in cit_items:
                if isinstance(c, dict):
                    did = str(c.get("document_id", ""))
                    loc = str(c.get("locator", ""))
                    exc = str(c.get("excerpt", ""))[:300]
                elif isinstance(c, (list, tuple)) and len(c) >= 1:
                    did = str(c[0])
                    loc = str(c[1]) if len(c) > 1 else ""
                    exc = ""
                else:
                    did = str(c)
                    loc = ""
                    exc = ""
                did = _resolve_doc_id(did)
                if did in valid_doc_ids and (did, loc) not in seen_cits:
                    seen_cits.add((did, loc))
                    citations.append(Citation(document_id=did, locator=loc, excerpt=exc))

        # 6. Build response
        if raw_answer:
            ans_str = _format_answer_text(raw_answer.answer)
            clar_str = _format_answer_text(raw_answer.clarification_request)
            raw_status = raw_answer.status.lower().strip()
            if raw_status in ("success", "ok"):
                raw_status = "answered"
            try:
                status = ResponseStatus(raw_status)
            except ValueError:
                status = ResponseStatus.answered if ans_str.strip() else ResponseStatus.insufficient_evidence

            response = AgentResponse(
                status=status,
                answer=ans_str,
                clarification_request=clar_str,
                citations=citations,
                schema_repair_count=schema_repair_count,
                operational_error=operational_error,
            )
        else:
            response = AgentResponse(
                status=ResponseStatus.insufficient_evidence,
                answer="",
                operational_error=operational_error,
                schema_repair_count=schema_repair_count,
            )

        # 7. Update history
        self._history.append({"role": "user", "content": question})
        self._history.append({
            "role": "assistant",
            "content": response.answer or response.clarification_request or "(no answer)",
        })

        meta = {
            "latency_s": t1 - t0,
            "passages_retrieved": len(passages),
            "usage": usage,
        }
        return response, meta

    @classmethod
    def from_bundle(
        cls,
        bundle_dir: Path,
        llm: Optional[LLMClient] = None,
    ) -> "AgentRuntime":
        """Load a bundle from disk and return a runtime instance."""
        from forgeai.ingest import ingest_folder
        from forgeai.llm.groq import GroqClient
        from forgeai.llm.ollama import OllamaClient
        from forgeai.retrieval import LexicalIndex, Retriever

        agent_path = bundle_dir / "agent.json"
        if not agent_path.exists():
            raise FileNotFoundError(f"agent.json not found in {bundle_dir}")

        agent_def = AgentDefinition.model_validate_json(agent_path.read_text())

        # Rebuild index from bundled sources
        docs_dir = bundle_dir / "docs"
        db_path = bundle_dir / "index.sqlite"

        if docs_dir.exists():
            _, records = ingest_folder(docs_dir)
            idx = LexicalIndex(db_path)
            idx.build(records)
        elif db_path.exists():
            idx = LexicalIndex(db_path)
        else:
            raise FileNotFoundError(f"No docs/ or index.sqlite in {bundle_dir}")

        retriever = Retriever(
            idx,
            top_k=agent_def.retrieval.top_k,
            evidence_budget_tokens=agent_def.retrieval.evidence_budget_tokens,
        )

        if llm is None:
            if agent_def.provider == "groq":
                llm = GroqClient(model=agent_def.runtime_model)
            else:
                llm = OllamaClient(model=agent_def.runtime_model)

        return cls(agent_def, retriever, llm)

"""Autonomous Strategic Intelligence Agent.

A fully autonomous agent that:
- Plans its own search queries dynamically
- Maintains working memory across steps
- Decides which tool to use at each step
- Self-terminates when it has enough evidence
- Never uses hardcoded query lists

Tools available to the agent:
  search      - retrieve documents from hybrid index
  summarise   - compress long document sets into key facts
  validate    - cross-check a finding against a second source
  conclude    - agent decides it has enough, writes final output

Loop:
  START → PLAN → TOOL → REASON → UPDATE MEMORY → DECIDE → (loop or CONCLUDE)
"""

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from .indexer import HybridIndex
from .llm_client import LLMClient


# ---------------------------------------------------------------------------
# Maximum steps before forced termination (safety net only)
# The agent will usually stop itself before this
# ---------------------------------------------------------------------------
MAX_STEPS = 20

# Minimum findings before agent is allowed to conclude
MIN_OPPORTUNITIES = 3
MIN_RISKS = 3
MIN_TRENDS = 2


# ---------------------------------------------------------------------------
# Working Memory
# Carries everything the agent knows between steps
# ---------------------------------------------------------------------------
@dataclass
class WorkingMemory:
    goal: str
    steps_taken: int = 0
    queries_run: list = field(default_factory=list)
    opportunities: list = field(default_factory=list)
    risks: list = field(default_factory=list)
    trends: list = field(default_factory=list)
    summaries: list = field(default_factory=list)
    last_tool_result: str = ""
    agent_notes: list = field(default_factory=list)  # agent's own reasoning log

    def findings_summary(self) -> str:
        """Returns a compact summary of what has been found so far.
        Passed into every LLM call so the agent remembers previous steps."""
        return f"""
FINDINGS SO FAR:
- Opportunities found: {len(self.opportunities)} — {[o.get('title','') for o in self.opportunities]}
- Risks found: {len(self.risks)} — {[r.get('title','') for r in self.risks]}
- Trends found: {len(self.trends)} — {[t.get('title','') for t in self.trends]}
- Queries already run: {self.queries_run}
- Steps taken: {self.steps_taken}/{MAX_STEPS}
""".strip()

    def has_enough(self) -> bool:
        """Agent's own judgement: do I have sufficient evidence to conclude?"""
        return (
            len(self.opportunities) >= MIN_OPPORTUNITIES
            and len(self.risks) >= MIN_RISKS
            and len(self.trends) >= MIN_TRENDS
        )


# ---------------------------------------------------------------------------
# Tool definitions
# The agent picks one of these at each step
# ---------------------------------------------------------------------------
TOOLS = {
    "search": "Retrieve documents from the knowledge base using a specific query string.",
    "summarise": "Compress and distil the last retrieved documents into structured key facts.",
    "validate": "Cross-check a specific finding by searching for corroborating or contradicting evidence.",
    "conclude": "Signal that enough evidence has been gathered and produce the final structured output.",
}


def _tool_descriptions() -> str:
    return "\n".join([f"  {name}: {desc}" for name, desc in TOOLS.items()])


# ---------------------------------------------------------------------------
# Helpers (reused from original strategic_engine.py)
# ---------------------------------------------------------------------------
def _format_docs(docs: list) -> str:
    lines = []
    for i, d in enumerate(docs):
        src = f"{d.get('source')}/{d.get('source_detail', '')}"
        title = (d.get("title") or "").strip()[:200]
        text = (d.get("text") or "").strip()[:900]
        lines.append(f"[Doc {i+1} | {src}] {title}\n{text}")
    return "\n\n".join(lines)


def _confidence(docs: list) -> float:
    if not docs:
        return 0.0
    n = min(len(docs), 6) / 6.0
    src_div = len({d.get("source") for d in docs}) / 6.0
    score_strength = min(
        sum(d.get("score", 0) for d in docs) / max(len(docs), 1) * 30, 1.0
    )
    return round(0.5 * n + 0.3 * src_div + 0.2 * score_strength, 2)


def _attach_evidence(items: list, docs: list, idx_key: str) -> list:
    for item in items:
        evidence = []
        for idx in item.get(idx_key, []):
            if isinstance(idx, int) and 1 <= idx <= len(docs):
                d = docs[idx - 1]
                evidence.append({
                    "title": d.get("title", "")[:200],
                    "source": d.get("source"),
                    "source_detail": d.get("source_detail"),
                    "url": d.get("url"),
                    "snippet": d.get("text", "")[:300],
                })
        item["evidence"] = evidence or [
            {
                "title": d.get("title", "")[:200],
                "source": d.get("source"),
                "source_detail": d.get("source_detail"),
                "url": d.get("url"),
                "snippet": d.get("text", "")[:300],
            }
            for d in docs[:3]
        ]
        item["confidence"] = _confidence(docs)
    return items


def _extract_json_object(text: str) -> dict:
    """Extract first JSON object from LLM response."""
    text = text.replace("```json", "").replace("```", "").strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group())
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# The Agent
# ---------------------------------------------------------------------------
class AutonomousStrategicAgent:
    """
    Fully autonomous agent for strategic intelligence extraction.

    The agent plans its own queries, picks its own tools,
    maintains memory across steps, and self-terminates.
    """

    def __init__(self, index: HybridIndex, llm: LLMClient, cfg: dict):
        self.index = index
        self.llm = llm
        self.cfg = cfg

    # -----------------------------------------------------------------------
    # MAIN ENTRY POINT
    # -----------------------------------------------------------------------
    def run(self, goal: str = "Perform a full strategic analysis of BMW Group: extract opportunities, risks, and trends.") -> dict:
        """
        Run the autonomous agent loop.
        Returns the final structured output when the agent decides it is done.
        """
        memory = WorkingMemory(goal=goal)

        print(f"\n[AGENT] Starting autonomous run.")
        print(f"[AGENT] Goal: {goal}")
        print(f"[AGENT] Will self-terminate when satisfied or after {MAX_STEPS} steps.\n")

        while memory.steps_taken < MAX_STEPS:
            memory.steps_taken += 1
            print(f"\n{'='*60}")
            print(f"[AGENT] Step {memory.steps_taken}/{MAX_STEPS}")

            # STEP 1: PLAN — agent decides what to do next
            plan = self._plan(memory)
            tool = plan.get("tool")
            argument = plan.get("argument", "")
            reasoning = plan.get("reasoning", "")

            print(f"[AGENT] Tool chosen: {tool}")
            print(f"[AGENT] Argument: {argument}")
            print(f"[AGENT] Reasoning: {reasoning}")

            memory.agent_notes.append({
                "step": memory.steps_taken,
                "tool": tool,
                "argument": argument,
                "reasoning": reasoning,
            })

            # STEP 2: EXECUTE the chosen tool
            if tool == "search":
                docs = self._tool_search(argument, memory)
                if docs:
                    result = self._tool_reason(argument, docs, memory)
                    self._update_memory(result, docs, memory)
                    memory.last_tool_result = f"Search for '{argument}' returned {len(docs)} docs. Extracted findings."
                else:
                    memory.last_tool_result = f"Search for '{argument}' returned no results."

            elif tool == "summarise":
                summary = self._tool_summarise(argument, memory)
                memory.summaries.append(summary)
                memory.last_tool_result = f"Summarised: {summary[:200]}"

            elif tool == "validate":
                validation = self._tool_validate(argument, memory)
                memory.last_tool_result = f"Validation result: {validation}"

            elif tool == "conclude":
                print(f"\n[AGENT] Deciding to conclude at step {memory.steps_taken}.")
                print(f"[AGENT] Final counts — Opportunities: {len(memory.opportunities)}, Risks: {len(memory.risks)}, Trends: {len(memory.trends)}")
                return self._conclude(memory)

            else:
                print(f"[AGENT] Unknown tool '{tool}', skipping.")
                memory.last_tool_result = "Unknown tool."

            # STEP 3: CHECK — should we force conclude due to having enough?
            if memory.has_enough():
                print(f"\n[AGENT] Memory check: sufficient findings reached. Triggering conclude.")
                return self._conclude(memory)

        # Safety net: max steps reached
        print(f"\n[AGENT] Max steps ({MAX_STEPS}) reached. Forcing conclude.")
        return self._conclude(memory)

    # -----------------------------------------------------------------------
    # PLANNING — agent decides tool + argument at each step
    # -----------------------------------------------------------------------
    def _plan(self, memory: WorkingMemory) -> dict:
        """
        Ask the LLM to plan the next action based on current memory state.
        Returns: { tool, argument, reasoning }
        """
        system = """You are an autonomous strategic research agent.
At each step you decide: which tool to use and what argument to pass.
Your goal is to gather enough strategic intelligence about a company.
Base your decision on what you already know and what gaps remain.
Be specific. Never repeat a query you have already run.
Return ONLY valid JSON with no explanation."""

        user = f"""
GOAL: {memory.goal}

{memory.findings_summary()}

LAST TOOL RESULT: {memory.last_tool_result}

AVAILABLE TOOLS:
{_tool_descriptions()}

RULES:
- If you have {MIN_OPPORTUNITIES}+ opportunities, {MIN_RISKS}+ risks, {MIN_TRENDS}+ trends: use "conclude"
- If findings are weak or thin: use "search" with a NEW specific query not in your history
- If you have too much raw text and need to distil: use "summarise"  
- If a specific finding needs verification: use "validate" with the claim to check
- Never repeat a query from your history
- Be specific in your queries — not generic

Return JSON:
{{
  "tool": "search|summarise|validate|conclude",
  "argument": "specific query string or claim to validate or empty string for conclude",
  "reasoning": "one sentence explaining why you chose this"
}}
"""
        try:
            parsed = self.llm.chat_json(system, user)
            if isinstance(parsed, dict) and "tool" in parsed:
                return parsed
        except Exception as e:
            print(f"[AGENT] Planning error: {e}")

        # Fallback: if planning fails, search with a generic query
        return {
            "tool": "search",
            "argument": f"{memory.goal} strategic analysis",
            "reasoning": "Fallback: planning failed, running generic search."
        }

    # -----------------------------------------------------------------------
    # TOOL: SEARCH
    # -----------------------------------------------------------------------
    def _tool_search(self, query: str, memory: WorkingMemory) -> list:
        """Run hybrid search and return documents."""
        if query in memory.queries_run:
            print(f"[AGENT] Query already run, skipping: {query}")
            return []
        memory.queries_run.append(query)
        docs = self.index.search(query, top_k=5)
        print(f"[AGENT] Search '{query}' returned {len(docs)} docs.")
        return docs

    # -----------------------------------------------------------------------
    # TOOL: REASON — extract findings from retrieved docs
    # -----------------------------------------------------------------------
    def _tool_reason(self, query: str, docs: list, memory: WorkingMemory) -> dict:
        """
        Given retrieved documents, extract opportunities/risks/trends.
        The agent decides what category the findings belong to.
        """
        system = """You are a senior strategy analyst.
Extract strategic intelligence from the provided documents.
Return ONLY valid JSON with no explanation or markdown."""

        user = f"""
QUERY CONTEXT: {query}

CURRENT FINDINGS SUMMARY:
{memory.findings_summary()}

DOCUMENTS:
{_format_docs(docs)}

Based on these documents, extract any NEW findings not already in your memory.
Focus on what is missing from current findings.

Return JSON:
{{
  "opportunities": [
    {{
      "title": "short name",
      "description": "2-3 sentences",
      "impact_level": "High|Medium|Low",
      "expected_impact": "revenue growth | market differentiation | customer acquisition | cost reduction",
      "evidence_doc_indices": [1, 2]
    }}
  ],
  "risks": [
    {{
      "title": "short name", 
      "description": "2-3 sentences",
      "category": "competitive|regulatory|operational|financial|reputational|geopolitical",
      "severity": "High|Medium|Low",
      "evidence_doc_indices": [1, 2]
    }}
  ],
  "trends": [
    {{
      "title": "short name",
      "description": "2-3 sentences",
      "category": "technology|customer_behavior|industry_dynamics|regulatory",
      "evidence_doc_indices": [1, 2]
    }}
  ]
}}

Return empty lists if no new findings. Do not duplicate existing findings.
"""
        try:
            parsed = self.llm.chat_json(system, user)
            if isinstance(parsed, dict):
                return parsed
        except Exception as e:
            print(f"[AGENT] Reasoning error: {e}")
        return {"opportunities": [], "risks": [], "trends": []}

    # -----------------------------------------------------------------------
    # TOOL: SUMMARISE
    # -----------------------------------------------------------------------
    def _tool_summarise(self, topic: str, memory: WorkingMemory) -> str:
        """Compress current findings into a concise summary."""
        system = "You are a strategic analyst. Summarise findings concisely."
        user = f"""
Summarise the current findings about: {topic}

{memory.findings_summary()}

Write a 3-5 sentence executive summary of what has been found so far.
"""
        try:
            response = self.llm.chat(system, user)
            return response
        except Exception as e:
            print(f"[AGENT] Summarise error: {e}")
            return "Summarisation failed."

    # -----------------------------------------------------------------------
    # TOOL: VALIDATE
    # -----------------------------------------------------------------------
    def _tool_validate(self, claim: str, memory: WorkingMemory) -> str:
        """Cross-check a specific claim against a second source."""
        docs = self.index.search(claim, top_k=3)
        if not docs:
            return f"No corroborating evidence found for: {claim}"

        system = "You are a fact-checker. Validate claims against evidence."
        user = f"""
CLAIM TO VALIDATE: {claim}

DOCUMENTS:
{_format_docs(docs)}

Does the evidence support, contradict, or partially support this claim?
Reply in 2 sentences.
"""
        try:
            response = self.llm.chat(system, user)
            return response
        except Exception as e:
            print(f"[AGENT] Validate error: {e}")
            return "Validation failed."

    # -----------------------------------------------------------------------
    # UPDATE MEMORY — store extracted findings
    # -----------------------------------------------------------------------
    def _update_memory(self, result: dict, docs: list, memory: WorkingMemory):
        """Attach evidence to findings and store in memory."""
        opps = result.get("opportunities", [])
        risks = result.get("risks", [])
        trends = result.get("trends", [])

        opps = _attach_evidence(opps, docs, "evidence_doc_indices")
        risks = _attach_evidence(risks, docs, "evidence_doc_indices")
        trends = _attach_evidence(trends, docs, "evidence_doc_indices")

        memory.opportunities.extend(opps)
        memory.risks.extend(risks)
        memory.trends.extend(trends)

        print(f"[AGENT] Memory updated: +{len(opps)} opps, +{len(risks)} risks, +{len(trends)} trends")
        print(f"[AGENT] Totals: {len(memory.opportunities)} opps, {len(memory.risks)} risks, {len(memory.trends)} trends")

    # -----------------------------------------------------------------------
    # CONCLUDE — produce final structured output
    # -----------------------------------------------------------------------
    def _conclude(self, memory: WorkingMemory) -> dict:
        """
        Agent has decided it has enough evidence.
        Produce the final structured output — same format as original StrategicEngine.
        """
        print(f"\n[AGENT] Generating final output...")

        return {
            "opportunities": memory.opportunities,
            "risks": memory.risks,
            "trends": memory.trends,
            "agent_log": {
                "total_steps": memory.steps_taken,
                "queries_run": memory.queries_run,
                "self_terminated": memory.has_enough(),
                "reasoning_log": memory.agent_notes,
                "summaries": memory.summaries,
            }
        }

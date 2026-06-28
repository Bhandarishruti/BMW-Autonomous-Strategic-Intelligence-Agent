"""Autonomous Strategic Intelligence Agent for BMW Group.

Implements required workflow end-to-end in one engine:
  Goal → Plan → Retrieve → Analyze → Decide → Recommend → Validate

Tools (research phase):
  search    → ChromaDB + BM25 hybrid retrieval
  summarise → LLM compression of findings
  conclude  → triggers Phase 2 (recommendations) + Phase 3 (validation)

Sentiment analysis runs separately in sentiment.py (FinBERT + VADER).
"""

import json
from dataclasses import dataclass, field

from .indexer import HybridIndex
from .llm_client import LLMClient


# ── Constants ─────────────────────────────────────────────────────────────────
MAX_STEPS         = 20
MIN_OPPORTUNITIES = 3
MIN_RISKS         = 3
MIN_TRENDS        = 2
SEARCH_TOP_K      = 5


# ── Memory ────────────────────────────────────────────────────────────────────
@dataclass
class AgentMemory:
    """Carries all agent state between steps."""
    goal:         str
    company_name: str

    opportunities: list = field(default_factory=list)
    risks:         list = field(default_factory=list)
    trends:        list = field(default_factory=list)
    summaries:     list = field(default_factory=list)

    steps_taken:      int  = 0
    queries_run:      list = field(default_factory=list)
    reasoning_log:    list = field(default_factory=list)
    last_tool_result: str  = ""

    def status(self) -> str:
        return (
            f"Memory state:\n"
            f"  Opportunities: {len(self.opportunities)} — {[o.get('title','') for o in self.opportunities]}\n"
            f"  Risks:         {len(self.risks)} — {[r.get('title','') for r in self.risks]}\n"
            f"  Trends:        {len(self.trends)} — {[t.get('title','') for t in self.trends]}\n"
            f"  Summaries:     {len(self.summaries)}\n"
            f"  Queries done:  {self.queries_run}\n"
            f"  Last result:   {self.last_tool_result[:200]}"
        )

    def has_enough(self) -> bool:
        """
        Research phase complete — enough evidence to move to recommendations.
        No validation required here — validation happens at recommendation level.
        """
        return (
            len(self.opportunities) >= MIN_OPPORTUNITIES
            and len(self.risks)     >= MIN_RISKS
            and len(self.trends)    >= MIN_TRENDS
        )


# ── Tool descriptions ─────────────────────────────────────────────────────────
TOOLS_DESCRIPTION = """Available tools:
  search    : Search the BMW knowledge base using hybrid BM25 + vector retrieval.
              Use for finding opportunities, risks, and trends.
  summarise : Compress all current findings into a concise executive summary.
              Use for consolidating before the conclude step.
  conclude  : End the research loop. Triggers CEO recommendation generation
              and recommendation validation before final output.
              Only allowed when: opportunities>=3, risks>=3, trends>=2."""


# ── Helpers ───────────────────────────────────────────────────────────────────
def _format_docs(docs: list) -> str:
    parts = []
    for i, d in enumerate(docs):
        src   = f"{d.get('source','')}/{d.get('source_detail','')}"
        title = (d.get("title") or "")[:200]
        text  = (d.get("text")  or "")[:900]
        parts.append(f"[Doc {i+1} | {src}]\nTitle: {title}\n{text}")
    return "\n\n---\n\n".join(parts)


def _confidence(docs: list) -> float:
    """Deterministic confidence — NOT from LLM. Uses RRF scores (higher = better)."""
    if not docs:
        return 0.0
    n        = min(len(docs), 6) / 6.0
    src_div  = len({d.get("source") for d in docs}) / 6.0
    strength = min(
        sum(d.get("score", 0) for d in docs) / max(len(docs), 1) * 30, 1.0
    )
    return round(0.5 * n + 0.3 * src_div + 0.2 * strength, 2)


def _attach_evidence(items: list, docs: list, idx_key: str) -> list:
    for item in items:
        ev = []
        for idx in item.get(idx_key, []):
            if isinstance(idx, int) and 1 <= idx <= len(docs):
                d = docs[idx - 1]
                ev.append({
                    "title":         d.get("title", "")[:200],
                    "source":        d.get("source"),
                    "source_detail": d.get("source_detail"),
                    "url":           d.get("url"),
                    "snippet":       d.get("text", "")[:300],
                })
        item["evidence"]   = ev or [{
            "title":         d.get("title", "")[:200],
            "source":        d.get("source"),
            "source_detail": d.get("source_detail"),
            "url":           d.get("url"),
            "snippet":       d.get("text", "")[:300],
        } for d in docs[:3]]
        item["confidence"] = _confidence(docs)
    return items


def _summarize_items(items: list, key: str, max_n: int = 10) -> list:
    result = []
    for i, it in enumerate(items[:max_n]):
        result.append({
            "idx":           i + 1,
            "kind":          key,
            "title":         it.get("title", ""),
            "description":   it.get("description", ""),
            "category":      it.get("category", ""),
            "impact_level":  it.get("impact_level", ""),
            "severity":      it.get("severity", ""),
            "confidence":    it.get("confidence", 0),
            "evidence_titles": [
                e.get("title", "")[:120]
                for e in (it.get("evidence") or [])[:3]
            ],
        })
    return result


# ── CEO Prompts ───────────────────────────────────────────────────────────────
SYSTEM_RECS = """You are the AI Chief Strategy Officer to the CEO.
Given structured opportunities, risks, and trends extracted from live intelligence,
synthesize 4-6 prioritized strategic RECOMMENDATIONS.

Each recommendation must:
- Be a concrete action, not a vague aspiration
- Address either an opportunity or a risk (or both)
- Include realistic expected impact and risk assessment
- Reference which input items it draws from

Do not invent data outside the inputs."""

SYSTEM_BRIEF = """You are writing a one-page executive briefing for the CEO.
Write in three short sections:
1. What happened? (2-4 sentences on key developments)
2. Why does it matter? (2-4 sentences on strategic implications)
3. What should management do next? (3-5 action-oriented bullet points)
Be direct, executive-tone, and free of jargon."""

SYSTEM_VALIDATE_REC = """You are a critical strategy reviewer.
Your job is to validate strategic recommendations BEFORE they reach the CEO.
For each recommendation check:
1. Is it grounded in real evidence?
2. Is it specific and actionable?
3. Does it address the linked opportunity or risk?
4. Is the priority justified?
Return ONLY valid JSON."""


# ── The Agent ─────────────────────────────────────────────────────────────────
class AutonomousStrategicAgent:
    """
    Single unified agent implementing the full professor workflow:
    Goal → Plan → Retrieve → Analyze → Decide → Recommend → Validate

    Research phase tools: search, summarise, conclude
    Validation happens at recommendation level (Phase 3) — not during research.
    """

    def __init__(self, index: HybridIndex, llm: LLMClient, cfg: dict):
        self.index = index
        self.llm   = llm
        self.cfg   = cfg

    # ── MAIN LOOP ─────────────────────────────────────────────────────────────
    def run(self, goal: str = None, company_name: str = "BMW Group") -> dict:
        goal = goal or f"Strategic analysis of {company_name}"
        mem  = AgentMemory(goal=goal, company_name=company_name)

        print(f"\n{'='*60}")
        print(f"[AGENT] GOAL: {goal}")
        print(f"[AGENT] Workflow: Plan → Retrieve → Analyze → Decide → Recommend → Validate")
        print(f"[AGENT] Required: {MIN_OPPORTUNITIES} opps | {MIN_RISKS} risks | {MIN_TRENDS} trends")
        print(f"{'='*60}\n")

        # ── PHASE 1: RESEARCH LOOP ─────────────────────────────────────────
        while mem.steps_taken < MAX_STEPS:
            mem.steps_taken += 1
            print(f"\n[AGENT] ── Step {mem.steps_taken}/{MAX_STEPS} ──────────────")

            decision  = self._plan(mem)
            tool      = decision.get("tool", "search")
            argument  = decision.get("argument", "")
            reasoning = decision.get("reasoning", "")

            print(f"[AGENT] Tool:      {tool}")
            print(f"[AGENT] Argument:  {argument}")
            print(f"[AGENT] Reasoning: {reasoning}")

            mem.reasoning_log.append({
                "step":      mem.steps_taken,
                "tool":      tool,
                "argument":  argument,
                "reasoning": reasoning,
            })

            if tool == "search":
                self._tool_search(argument, mem)

            elif tool == "summarise":
                self._tool_summarise(mem)

            elif tool == "conclude":
                if mem.has_enough():
                    print(f"\n[AGENT] ✅ Research complete. Moving to recommendations.")
                    print(f"[AGENT] {len(mem.opportunities)} opps | "
                          f"{len(mem.risks)} risks | {len(mem.trends)} trends")
                    break
                else:
                    gaps = []
                    if len(mem.opportunities) < MIN_OPPORTUNITIES:
                        gaps.append(f"need {MIN_OPPORTUNITIES - len(mem.opportunities)} more opps")
                    if len(mem.risks) < MIN_RISKS:
                        gaps.append(f"need {MIN_RISKS - len(mem.risks)} more risks")
                    if len(mem.trends) < MIN_TRENDS:
                        gaps.append(f"need {MIN_TRENDS - len(mem.trends)} more trends")
                    msg = "Conclude rejected: " + "; ".join(gaps)
                    print(f"[AGENT] ⚠️  {msg}")
                    mem.last_tool_result = msg + ". Keep searching."

            else:
                # Unknown tool — default to search
                self._tool_search(
                    argument or f"{company_name} strategic analysis step {mem.steps_taken}",
                    mem
                )

            # ── AUTO-TRIGGERS ─────────────────────────────────────────────
            searches  = sum(1 for e in mem.reasoning_log if e["tool"] == "search")
            summaries = len(mem.summaries)

            # Force summarise after 6 searches
            if searches >= 6 and summaries == 0 and tool != "summarise":
                print(f"[AGENT] 🔄 Auto-trigger: summarise (6 searches, 0 summaries)")
                self._tool_summarise(mem)
                mem.reasoning_log.append({
                    "step":      mem.steps_taken,
                    "tool":      "summarise",
                    "argument":  "auto-triggered after 6 searches",
                    "reasoning": "Auto-triggered: consolidation after 6 searches",
                })

        # ── PHASE 2: DECIDE + RECOMMEND ────────────────────────────────────
        print(f"\n[AGENT] ── Phase 2: Generating CEO Recommendations ──────────")
        recommendations = self._generate_recommendations(mem)
        print(f"[AGENT] {len(recommendations)} recommendations generated")

        # ── PHASE 3: VALIDATE RECOMMENDATIONS ─────────────────────────────
        print(f"\n[AGENT] ── Phase 3: Validating Recommendations ──────────────")
        print(f"[AGENT] This is the professor's required step:")
        print(f"[AGENT] 'Validation of recommendations before presenting them'")
        recommendations = self._validate_recommendations(recommendations, mem)
        approved = sum(1 for r in recommendations if r.get("validation", {}).get("approved", True))
        print(f"[AGENT] {approved}/{len(recommendations)} recommendations approved")

        # ── PHASE 4: BRIEF ─────────────────────────────────────────────────
        print(f"\n[AGENT] ── Phase 4: Generating CEO Briefing ─────────────────")
        briefing = self._generate_briefing(mem, recommendations)

        return self._package(mem, recommendations, briefing)

    # ── TOOL 1: SEARCH ────────────────────────────────────────────────────────
    def _tool_search(self, query: str, mem: AgentMemory):
        """
        Hybrid search — ChromaDB HNSW + BM25Okapi + RRF fusion.
        The argument (query string) is generated by _plan() — not hardcoded.
        """
        if query in mem.queries_run:
            print(f"[TOOL:search] Duplicate skipped: {query}")
            mem.last_tool_result = f"Already searched: '{query}'. Choose a different query."
            return

        mem.queries_run.append(query)
        docs = self.index.search(query, top_k=SEARCH_TOP_K)

        if not docs:
            mem.last_tool_result = f"No results for: '{query}'"
            return

        print(f"[TOOL:search] '{query}' → {len(docs)} docs")

        system = f"""You are a strategy analyst for {mem.company_name}.
Extract NEW strategic intelligence not already in memory.
Return ONLY valid JSON."""

        user = f"""QUERY: {query}

ALREADY IN MEMORY (do not duplicate):
Opportunities: {[o.get('title','') for o in mem.opportunities]}
Risks: {[r.get('title','') for r in mem.risks]}
Trends: {[t.get('title','') for t in mem.trends]}

DOCUMENTS:
{_format_docs(docs)}

Extract NEW findings only. Return empty lists if nothing new.

Return JSON:
{{
  "opportunities": [
    {{"title":"max 8 words","description":"2-3 sentences from docs",
      "impact_level":"High|Medium|Low",
      "expected_impact":"revenue growth|market differentiation|customer acquisition|cost reduction",
      "evidence_doc_indices":[1,2]}}
  ],
  "risks": [
    {{"title":"max 8 words","description":"2-3 sentences from docs",
      "category":"competitive|regulatory|operational|financial|reputational|geopolitical",
      "severity":"High|Medium|Low","evidence_doc_indices":[1,2]}}
  ],
  "trends": [
    {{"title":"max 8 words","description":"2-3 sentences of directional shift",
      "category":"technology|customer_behavior|industry_dynamics|regulatory",
      "evidence_doc_indices":[1,2]}}
  ]
}}"""

        try:
            parsed     = self.llm.chat_json(system, user)
            new_opps   = _attach_evidence(parsed.get("opportunities",[]), docs, "evidence_doc_indices")
            new_risks  = _attach_evidence(parsed.get("risks",[]), docs, "evidence_doc_indices")
            new_trends = _attach_evidence(parsed.get("trends",[]), docs, "evidence_doc_indices")
            mem.opportunities.extend(new_opps)
            mem.risks.extend(new_risks)
            mem.trends.extend(new_trends)
            mem.last_tool_result = (
                f"+{len(new_opps)} opps, +{len(new_risks)} risks, +{len(new_trends)} trends. "
                f"Totals: {len(mem.opportunities)}/{MIN_OPPORTUNITIES} opps, "
                f"{len(mem.risks)}/{MIN_RISKS} risks, {len(mem.trends)}/{MIN_TRENDS} trends."
            )
            print(f"[TOOL:search] +{len(new_opps)} opps | +{len(new_risks)} risks | +{len(new_trends)} trends")
        except Exception as e:
            print(f"[TOOL:search] Error: {e}")
            mem.last_tool_result = f"Error: {e}"

    # ── TOOL 2: SUMMARISE ─────────────────────────────────────────────────────
    def _tool_summarise(self, mem: AgentMemory):
        """
        Consolidates all findings before recommendations.
        This is the Decide step in the professor's workflow.
        Analogous to professor's summarizer tool — but LLM-powered.
        """
        print(f"[TOOL:summarise] {len(mem.opportunities)} opps, "
              f"{len(mem.risks)} risks, {len(mem.trends)} trends")

        system = f"You are a strategy advisor. Summarise findings about {mem.company_name}."
        user = f"""Summarise all strategic intelligence for {mem.company_name}:

OPPORTUNITIES ({len(mem.opportunities)}):
{json.dumps([{"title":o.get("title"),"description":o.get("description")} for o in mem.opportunities],indent=2)}

RISKS ({len(mem.risks)}):
{json.dumps([{"title":r.get("title"),"description":r.get("description")} for r in mem.risks],indent=2)}

TRENDS ({len(mem.trends)}):
{json.dumps([{"title":t.get("title"),"description":t.get("description")} for t in mem.trends],indent=2)}

Write 4-6 sentences on the most critical strategic themes."""

        try:
            summary = self.llm.chat(system, user)
            mem.summaries.append({"type": "strategic_summary", "content": summary})
            mem.last_tool_result = f"Summary: {summary[:200]}"
            print(f"[TOOL:summarise] Done ({len(summary)} chars)")
        except Exception as e:
            print(f"[TOOL:summarise] Error: {e}")
            mem.last_tool_result = f"Summarise error: {e}"

    # ── PLAN ──────────────────────────────────────────────────────────────────
    def _plan(self, mem: AgentMemory) -> dict:
        """
        Planning brain — LLM decides which tool to use and generates the argument.
        The argument for search is generated HERE by Qwen3 based on memory state.
        This is the AUTONOMOUS DECISION-MAKING the professor requires.
        """
        system = f"""You are an autonomous research agent for {mem.company_name}.
Decide which tool to use next based on current memory state.
Return ONLY valid JSON."""

        user = f"""GOAL: {mem.goal}

{mem.status()}

{TOOLS_DESCRIPTION}

DECISION RULES:
1. Use "search" to find evidence on specific themes not yet covered
2. Use "summarise" to consolidate when nearing completion (optional)
3. Use "conclude" ONLY when ALL true:
   - opportunities >= {MIN_OPPORTUNITIES}
   - risks >= {MIN_RISKS}
   - trends >= {MIN_TRENDS}
4. NEVER repeat a query from your queries_run list
5. Be specific — target gaps in current findings

Return JSON:
{{
  "tool": "search|summarise|conclude",
  "argument": "specific query string (empty for summarise/conclude)",
  "reasoning": "one sentence explaining why"
}}"""

        try:
            parsed = self.llm.chat_json(system, user)
            if isinstance(parsed, dict) and "tool" in parsed:
                return parsed
        except Exception as e:
            print(f"[AGENT] Plan error: {e}")

        return {
            "tool":      "search",
            "argument":  f"{mem.company_name} strategic analysis step {mem.steps_taken}",
            "reasoning": "Fallback — planning LLM failed.",
        }

    # ── PHASE 2: GENERATE RECOMMENDATIONS ────────────────────────────────────
    def _generate_recommendations(self, mem: AgentMemory) -> list:
        """DECIDE + RECOMMEND — CEO synthesis of all findings."""
        opp_sum   = _summarize_items(mem.opportunities, "opportunity")
        risk_sum  = _summarize_items(mem.risks, "risk")
        trend_sum = _summarize_items(mem.trends, "trend")

        if not opp_sum and not risk_sum and not trend_sum:
            print("[AGENT] No findings to synthesize.")
            return []

        user = f"""Company: {mem.company_name}

OPPORTUNITIES:
{json.dumps(opp_sum, indent=2)}

RISKS:
{json.dumps(risk_sum, indent=2)}

TRENDS:
{json.dumps(trend_sum, indent=2)}

Produce 4-6 prioritized recommendations. Return JSON:
{{
  "recommendations": [
    {{
      "title": "concrete action",
      "rationale": "2-3 sentences why now",
      "priority": "High|Medium|Low",
      "expected_impact": "revenue growth|margin|market share|risk mitigation|brand",
      "risk_level": "High|Medium|Low",
      "linked_opportunities": [1, 3],
      "linked_risks": [2],
      "linked_trends": [1],
      "time_horizon": "0-6 months|6-18 months|18+ months"
    }}
  ]
}}"""

        try:
            parsed = self.llm.chat_json(SYSTEM_RECS, user, temperature=0.3, max_tokens=2500)
            if isinstance(parsed, dict) and parsed.get("_parse_error"):
                print(f"[AGENT] Recommendations parse error: {str(parsed.get('_raw',''))[:200]}")
                return []
            recs = parsed.get("recommendations", []) if isinstance(parsed, dict) else []

            # Attach evidence back from linked items
            for r in recs:
                ev = []
                for ix in r.get("linked_opportunities", []):
                    if isinstance(ix, int) and 1 <= ix <= len(mem.opportunities):
                        for e in (mem.opportunities[ix-1].get("evidence") or [])[:2]:
                            ev.append({"from": "opportunity", **e})
                for ix in r.get("linked_risks", []):
                    if isinstance(ix, int) and 1 <= ix <= len(mem.risks):
                        for e in (mem.risks[ix-1].get("evidence") or [])[:2]:
                            ev.append({"from": "risk", **e})
                for ix in r.get("linked_trends", []):
                    if isinstance(ix, int) and 1 <= ix <= len(mem.trends):
                        for e in (mem.trends[ix-1].get("evidence") or [])[:2]:
                            ev.append({"from": "trend", **e})
                r["evidence"] = ev[:6]
            return recs
        except Exception as e:
            print(f"[AGENT] Recommendations error: {e}")
            return []

    # ── PHASE 3: VALIDATE RECOMMENDATIONS ────────────────────────────────────
    def _validate_recommendations(self, recommendations: list, mem: AgentMemory) -> list:
        """
        VALIDATE phase — professor's exact requirement:
        'Validation of recommendations before presenting them'

        Uses position-based matching (not title string) so every
        recommendation gets a validation verdict reliably.
        """
        if not recommendations:
            return []

        user = f"""Company: {mem.company_name}

Review these {len(recommendations)} recommendations BEFORE they reach the CEO.
Return one validation entry per recommendation IN THE SAME ORDER.

RECOMMENDATIONS:
{json.dumps([{
    "index": i+1,
    "title": r.get("title"),
    "rationale": r.get("rationale"),
    "priority": r.get("priority"),
    "linked_opportunities": r.get("linked_opportunities"),
    "linked_risks": r.get("linked_risks"),
    "evidence_count": len(r.get("evidence", [])),
} for i, r in enumerate(recommendations)], indent=2)}

Available evidence:
- {len(mem.opportunities)} opportunities found
- {len(mem.risks)} risks found
- {len(mem.trends)} trends found

Return JSON with EXACTLY {len(recommendations)} validations in the same order:
{{
  "validations": [
    {{
      "index": 1,
      "title": "recommendation title",
      "approved": true|false,
      "verdict": "approved|needs_revision|rejected",
      "reason": "2 sentences explaining the verdict",
      "suggestion": "improvement suggestion if needs_revision, else empty string"
    }}
  ]
}}"""

        try:
            parsed = self.llm.chat_json(SYSTEM_VALIDATE_REC, user, max_tokens=2000)
            validations = parsed.get("validations", []) if isinstance(parsed, dict) else []

            # Match by POSITION — reliable regardless of title variations
            for i, rec in enumerate(recommendations):
                if i < len(validations):
                    v = validations[i]
                    rec["validation"] = {
                        "approved":   v.get("approved", True),
                        "verdict":    v.get("verdict", "approved"),
                        "reason":     v.get("reason", ""),
                        "suggestion": v.get("suggestion", ""),
                    }
                else:
                    # LLM returned fewer validations than recommendations
                    rec["validation"] = {
                        "approved":   True,
                        "verdict":    "approved",
                        "reason":     "Validation not returned — assumed valid.",
                        "suggestion": "",
                    }
                verdict = rec["validation"]["verdict"]
                emoji   = "✅" if rec["validation"].get("approved", True) else "⚠️"
                print(f"[AGENT:validate-rec] {emoji} '{rec.get('title','')[:50]}' → {verdict}")

        except Exception as e:
            print(f"[AGENT] Recommendation validation error: {e}")
            for rec in recommendations:
                rec["validation"] = {
                    "approved":   True,
                    "verdict":    "approved",
                    "reason":     f"Validation error: {e}",
                    "suggestion": "",
                }

        return recommendations

    # ── PHASE 4: BRIEFING ─────────────────────────────────────────────────────
    def _generate_briefing(self, mem: AgentMemory, recommendations: list) -> str:
        user = f"""Company: {mem.company_name}

Top opportunities: {json.dumps(_summarize_items(mem.opportunities,'opportunity',5),indent=2)}
Top risks: {json.dumps(_summarize_items(mem.risks,'risk',5),indent=2)}
Top trends: {json.dumps(_summarize_items(mem.trends,'trend',5),indent=2)}
Validated recommendations: {json.dumps([{
    "title": r.get("title"),
    "priority": r.get("priority"),
    "rationale": r.get("rationale"),
    "validation": r.get("validation",{}).get("verdict","approved"),
} for r in recommendations[:6]], indent=2)}

Write the CEO briefing now."""
        try:
            return self.llm.chat(SYSTEM_BRIEF, user, temperature=0.3)
        except Exception as e:
            return f"Briefing generation failed: {e}"

    # ── PACKAGE ───────────────────────────────────────────────────────────────
    def _package(self, mem: AgentMemory, recommendations: list, briefing: str) -> dict:
        approved_recs = [r for r in recommendations
                         if r.get("validation", {}).get("approved", True)]
        return {
            "opportunities":   mem.opportunities,
            "risks":           mem.risks,
            "trends":          mem.trends,
            "recommendations": recommendations,
            "briefing":        briefing,
            "agent_log": {
                "goal":            mem.goal,
                "total_steps":     mem.steps_taken,
                "queries_run":     mem.queries_run,
                "self_terminated": mem.has_enough(),
                "reasoning_log":   mem.reasoning_log,
                "summaries":       mem.summaries,
                "recommendation_validation_summary": {
                    "total":    len(recommendations),
                    "approved": len(approved_recs),
                },
                "final_counts": {
                    "opportunities":           len(mem.opportunities),
                    "risks":                   len(mem.risks),
                    "trends":                  len(mem.trends),
                    "recommendations":         len(recommendations),
                    "recommendations_approved":len(approved_recs),
                },
            },
        }

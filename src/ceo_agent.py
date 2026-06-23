"""The AI CEO Agent.

Synthesis layer — receives structured opportunities, risks, and trends
from the AutonomousStrategicAgent and produces:

1. Prioritized recommendations — each with rationale, expected impact,
   risk level, and supporting evidence already attached.
2. An executive briefing answering: What happened? Why does it matter?
   What should management do next?

Design rationale:
- We DON'T let the LLM re-fetch evidence. Evidence comes from the agent,
  which traced it back to actual indexed documents. This makes hallucination
  much harder — the LLM is reasoning over already-grounded inputs.
- We give the LLM ALL extracted items at once for prioritization, not in
  batches. The whole point of CEO-level reasoning is cross-cutting trade-offs
  (e.g. "this opportunity addresses that risk"). Batching would destroy that.
- max_tokens is set to 2500 for the recommendations call because it sends
  all opportunities + risks + trends at once — the largest prompt in the
  pipeline. 1500 was too short and caused empty/truncated JSON responses.
"""
import json
from .llm_client import LLMClient


SYSTEM_RECS = """You are the AI Chief Strategy Officer to the CEO. You will
be given structured opportunities, risks, and trends already extracted from
recent news, press releases, and market discussions. Your job is to synthesize
them into 4-6 prioritized strategic RECOMMENDATIONS for the CEO.

Each recommendation must:
- Be a concrete action, not a vague aspiration
- Address either an opportunity or a risk (or both)
- Reference which input items it draws from
- Include realistic expected impact and risk assessment
- Take into account second-order effects and trade-offs

Do not invent data points outside the inputs. Reason like a McKinsey partner,
not a marketing brochure."""


SYSTEM_BRIEF = """You are writing a one-page executive briefing for the CEO,
based on the recent opportunities, risks, and trends, plus the strategic
recommendations you produced. Write in three short sections:
1. What happened? (2-4 sentences on the most important developments)
2. Why does it matter? (2-4 sentences on strategic implications)
3. What should management do next? (3-5 bullet points, action-oriented)

Be direct, executive-tone, and free of jargon."""


def _summarize(items: list, key: str, max_n: int = 10) -> list:
    """Trim heavy fields before sending to the LLM so we fit context."""
    summaries = []
    for i, it in enumerate(items[:max_n]):
        summaries.append({
            "idx": i + 1,
            "kind": key,
            "title": it.get("title", ""),
            "description": it.get("description", ""),
            "category": it.get("category", ""),
            "impact_level": it.get("impact_level", ""),
            "severity": it.get("severity", ""),
            "confidence": it.get("confidence", 0),
            "evidence_titles": [
                e.get("title", "")[:120]
                for e in (it.get("evidence") or [])[:3]
            ],
        })
    return summaries


class CEOAgent:
    def __init__(self, llm: LLMClient, company_name: str):
        self.llm = llm
        self.company = company_name

    def generate_recommendations(
        self,
        opportunities: list,
        risks: list,
        trends: list,
    ) -> list:
        opp_sum   = _summarize(opportunities, "opportunity")
        risk_sum  = _summarize(risks, "risk")
        trend_sum = _summarize(trends, "trend")

        # Guard — if all three lists are empty the LLM has nothing to work with
        if not opp_sum and not risk_sum and not trend_sum:
            print("  [CEO] no opportunities/risks/trends to synthesize — skipping recommendations")
            return []

        user = f"""Company: {self.company}

OPPORTUNITIES (from autonomous agent):
{json.dumps(opp_sum, indent=2)}

RISKS (from autonomous agent):
{json.dumps(risk_sum, indent=2)}

TRENDS (from autonomous agent):
{json.dumps(trend_sum, indent=2)}

Produce 4-6 prioritized recommendations. Return JSON:
{{
  "recommendations": [
    {{
      "title": "concrete recommendation",
      "rationale": "2-3 sentences explaining why now",
      "priority": "High|Medium|Low",
      "expected_impact": "revenue growth | margin | market share | risk mitigation | brand | other (describe)",
      "risk_level": "High|Medium|Low",
      "linked_opportunities": [1, 3],
      "linked_risks": [2],
      "linked_trends": [1],
      "time_horizon": "0-6 months | 6-18 months | 18+ months"
    }}
  ]
}}"""

        # Use higher max_tokens for this call — it's the largest prompt
        # in the pipeline (all opportunities + risks + trends at once)
        parsed = self.llm.chat_json(
            SYSTEM_RECS, user, temperature=0.3, max_tokens=2500
        )

        # Debug — print what the LLM returned so failures are visible
        if isinstance(parsed, dict) and parsed.get("_parse_error"):
            print(
                f"  [CEO] JSON parse error. Raw output snippet: "
                f"{str(parsed.get('_raw', ''))[:300]}"
            )
            return []

        recs = parsed.get("recommendations", []) if isinstance(parsed, dict) else []
        print(f"  [CEO] raw recommendations count: {len(recs)}")

        if not recs:
            print("  [CEO] WARNING: LLM returned empty recommendations list")
            return []

        # Attach back the actual evidence so the dashboard can show it
        for r in recs:
            ev = []
            for ix in r.get("linked_opportunities", []):
                if isinstance(ix, int) and 1 <= ix <= len(opportunities):
                    for e in (opportunities[ix - 1].get("evidence") or [])[:2]:
                        ev.append({"from": "opportunity", **e})
            for ix in r.get("linked_risks", []):
                if isinstance(ix, int) and 1 <= ix <= len(risks):
                    for e in (risks[ix - 1].get("evidence") or [])[:2]:
                        ev.append({"from": "risk", **e})
            for ix in r.get("linked_trends", []):
                if isinstance(ix, int) and 1 <= ix <= len(trends):
                    for e in (trends[ix - 1].get("evidence") or [])[:2]:
                        ev.append({"from": "trend", **e})
            r["evidence"] = ev[:6]

        return recs

    def generate_briefing(
        self,
        opportunities: list,
        risks: list,
        trends: list,
        recommendations: list,
    ) -> str:
        user = f"""Company: {self.company}

Top opportunities: {json.dumps(_summarize(opportunities, 'opportunity', 5), indent=2)}
Top risks: {json.dumps(_summarize(risks, 'risk', 5), indent=2)}
Top trends: {json.dumps(_summarize(trends, 'trend', 5), indent=2)}
Recommendations: {json.dumps([{
    'title': r.get('title'),
    'priority': r.get('priority'),
    'rationale': r.get('rationale'),
} for r in recommendations[:6]], indent=2)}

Write the briefing now."""

        return self.llm.chat(SYSTEM_BRIEF, user, temperature=0.3)

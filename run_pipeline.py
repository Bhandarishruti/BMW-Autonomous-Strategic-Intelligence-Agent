"""End-to-end pipeline with Autonomous Agent.

Full workflow implemented in one engine (autonomous_agent.py):
  Goal → Plan → Retrieve → Analyze → Decide → Recommend → Validate

Steps:
  1. Collect    — 6 sources
  2. Index      — ChromaDB + BM25
  3. Sentiment  — FinBERT + VADER (separate from agent)
  4. LLM init   — Qwen3 8B via Ollama
  5. Agent run  — autonomous research + recommendations + validation
  6. Persist    — save report + agent log
"""
import json
from pathlib import Path
from dotenv import load_dotenv

from src.utils import load_config, save_jsonl, iso_now
from src.collectors import (
    collect_pressclub, collect_rss, collect_wikipedia,
    collect_yahoo_finance, collect_newsapi, collect_hackernews, deduplicate,
)
from src.indexer import HybridIndex
from src.sentiment import SentimentAnalyzer
from src.llm_client import LLMClient
from src.autonomous_agent import AutonomousStrategicAgent


def main():
    load_dotenv()
    cfg     = load_config("config/config.yaml")
    company = cfg["company"]

    print(f"=== Autonomous Strategic Intelligence Agent: {company['name']} ===")
    print(f"=== Run started at {iso_now()} ===\n")

    # ── Step 1: Collect ────────────────────────────────────────────────────
    print("[1/5] Collecting documents from sources...")
    docs = []
    docs += collect_pressclub(
        cfg["sources"]["pressclub_url"],
        pages=cfg["collection"]["pressclub_pages_to_scrape"],
        max_docs=cfg["collection"]["max_docs_per_source"],
    )
    docs += collect_rss(
        cfg["sources"]["rss_feeds"],
        cfg["company"]["keywords"],
        max_per_feed=cfg["collection"]["max_docs_per_source"] // 2,
    )
    docs += collect_wikipedia(
        cfg["sources"]["wikipedia_topics"],
        max_docs=cfg["collection"]["max_docs_per_source"],
    )
    docs += collect_yahoo_finance(
        cfg["company"]["ticker"],
        max_docs=cfg["collection"]["max_docs_per_source"] // 2,
    )
    docs += collect_newsapi(
        cfg["sources"]["newsapi_query"],
        max_docs=cfg["sources"]["newsapi_max"],
    )
    docs += collect_hackernews(
        cfg["sources"]["hackernews_query"],
        max_docs=cfg["sources"]["hackernews_max"],
    )

    docs = deduplicate(docs)
    print(f"  -> {len(docs)} unique documents")
    if len(docs) < cfg["collection"]["min_documents"]:
        print(f"  WARNING: only {len(docs)} docs. Continuing anyway.")

    raw_path = Path(cfg["storage"]["raw_path"]) / "documents.jsonl"
    save_jsonl(docs, raw_path)
    print(f"  -> saved to {raw_path}")

    # ── Step 2: Index ──────────────────────────────────────────────────────
    print("\n[2/5] Indexing into ChromaDB + BM25...")
    index    = HybridIndex(cfg)
    index.index_documents(docs)
    all_docs = index.all_documents()
    print(f"  -> total docs in index: {index.count()}")

    # ── Step 3: Sentiment ──────────────────────────────────────────────────
    print("\n[3/5] Scoring sentiment (FinBERT + VADER)...")
    sa          = SentimentAnalyzer()
    sent_scores = sa.score_corpus(all_docs)
    sent_path   = Path(cfg["storage"]["processed_path"]) / "sentiment.json"
    sent_path.parent.mkdir(parents=True, exist_ok=True)
    with open(sent_path, "w", encoding="utf-8") as f:
        json.dump(sent_scores, f, indent=2)
    print(f"  -> {len(sent_scores)} sentiment scores written")

    # ── Step 4: LLM ───────────────────────────────────────────────────────
    print("\n[4/5] Initialising LLM client (Qwen3 8B via Ollama)...")
    llm = LLMClient(
        temperature=cfg["llm"]["temperature"],
        max_tokens=cfg["llm"]["max_tokens"],
    )

    # ── Step 5: Autonomous Agent ──────────────────────────────────────────
    print("\n[5/5] Running Autonomous Strategic Intelligence Agent...")
    print("  Workflow: Plan → Retrieve → Analyze → Decide → Recommend → Validate\n")

    agent = AutonomousStrategicAgent(index=index, llm=llm, cfg=cfg)

    goal = (
        f"You are a strategic intelligence agent for {company['name']}. "
        f"Your goal is to identify strategic opportunities, risks, and trends "
        f"from the collected documents. Plan your research, search the knowledge "
        f"base, validate your key findings, summarise your intelligence, then "
        f"conclude. After concluding, generate CEO recommendations and validate "
        f"each recommendation before presenting it."
    )

    results = agent.run(goal=goal, company_name=company["name"])

    opportunities   = results.get("opportunities", [])
    risks           = results.get("risks", [])
    trends          = results.get("trends", [])
    recommendations = results.get("recommendations", [])
    briefing        = results.get("briefing", "")
    agent_log       = results.get("agent_log", {})

    fc = agent_log.get("final_counts", {})
    print(f"\n  -> Agent completed in {agent_log.get('total_steps','?')} steps")
    print(f"  -> Self-terminated: {agent_log.get('self_terminated', False)}")
    print(f"  -> Queries run: {len(agent_log.get('queries_run', []))}")
    print(f"  -> Finding validations: {fc.get('validations_total',0)} "
          f"({fc.get('validations_supported',0)} supported)")
    print(f"  -> {fc.get('opportunities',0)} opportunities")
    print(f"  -> {fc.get('risks',0)} risks")
    print(f"  -> {fc.get('trends',0)} trends")
    print(f"  -> {fc.get('recommendations',0)} recommendations "
          f"({fc.get('recommendations_approved',0)} approved after validation)")

    # ── Persist ────────────────────────────────────────────────────────────
    out = {
        "generated_at": iso_now(),
        "company":      company,
        "stats": {
            "n_documents": index.count(),
            "n_sources":   len(set(d["source"] for d in all_docs)),
            "sources":     sorted(list(set(d["source"] for d in all_docs))),
            "source_breakdown": {
                src: len([d for d in all_docs if d.get("source") == src])
                for src in sorted(set(d["source"] for d in all_docs))
            },
        },
        "agent_log":       agent_log,
        "opportunities":   opportunities,
        "risks":           risks,
        "trends":          trends,
        "recommendations": recommendations,
        "briefing":        briefing,
    }

    out_path = Path(cfg["storage"]["processed_path"]) / "intelligence_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    log_path = Path(cfg["storage"]["processed_path"]) / "agent_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(agent_log, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"=== Done. Report: {out_path} ===")
    print(f"=== Agent log:    {log_path} ===")
    print(f"=== Documents:    {index.count()} ===")
    print(f"{'='*60}")
    print("Now run:  python -m streamlit run dashboard.py")


if __name__ == "__main__":
    main()

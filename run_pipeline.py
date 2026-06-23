"""End-to-end pipeline. Run with: python run_pipeline.py

Sources: PressClub | RSS | Wikipedia | Yahoo Finance | NewsAPI | HackerNews
"""
import os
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
from src.ceo_agent import CEOAgent


def main():
    load_dotenv()
    cfg = load_config("config/config.yaml")
    company = cfg["company"]
    print(f"=== Autonomous Strategic Intelligence Agent: {company['name']} ===")
    print(f"=== Run started at {iso_now()} ===\n")

    # --- Step 1: Collect ---
    print("[1/7] Collecting documents from sources...")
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
    print(f"  -> saved raw to {raw_path}")

    # --- Step 2: Index ---
    print("\n[2/7] Indexing into ChromaDB + BM25...")
    index = HybridIndex(cfg)
    index.index_documents(docs)
    print(f"  -> total docs in index: {index.count()}")

    # --- Step 3: Sentiment ---
    print("\n[3/7] Scoring sentiment...")
    sa = SentimentAnalyzer()
    all_docs = index.all_documents()
    sent_scores = sa.score_corpus(all_docs)
    sent_path = Path(cfg["storage"]["processed_path"]) / "sentiment.json"
    sent_path.parent.mkdir(parents=True, exist_ok=True)
    with open(sent_path, "w", encoding="utf-8") as f:
        json.dump(sent_scores, f, indent=2)
    print(f"  -> {len(sent_scores)} sentiment scores written")

    # --- Step 4: LLM ---
    print("\n[4/7] Initialising LLM client...")
    llm = LLMClient(
        temperature=cfg["llm"]["temperature"],
        max_tokens=cfg["llm"]["max_tokens"],
    )

    # --- Step 5: Autonomous Agent ---
    print("\n[5/7] Running Autonomous Strategic Intelligence Agent...")
    print("  -> Agent will plan its own queries, use tools, and self-terminate")

    agent = AutonomousStrategicAgent(index=index, llm=llm, cfg=cfg)
    agent_results = agent.run(
        goal=f"Perform a full strategic analysis of {company['name']}: extract opportunities, risks, and trends from the collected documents."
    )

    opportunities = agent_results.get("opportunities", [])
    risks = agent_results.get("risks", [])
    trends = agent_results.get("trends", [])
    agent_log = agent_results.get("agent_log", {})

    print(f"  -> Agent completed in {agent_log.get('total_steps', '?')} steps")
    print(f"  -> Queries run by agent: {len(agent_log.get('queries_run', []))}")
    print(f"  -> Self-terminated: {agent_log.get('self_terminated', False)}")
    print(f"  -> {len(opportunities)} opportunities")
    print(f"  -> {len(risks)} risks")
    print(f"  -> {len(trends)} trends")

    # --- Step 6: CEO ---
    print("\n[6/7] Generating CEO recommendations + briefing...")
    ceo = CEOAgent(llm, company_name=company["name"])
    recommendations = ceo.generate_recommendations(opportunities, risks, trends)
    print(f"  -> {len(recommendations)} recommendations")
    briefing = ceo.generate_briefing(opportunities, risks, trends, recommendations)
    print("  -> briefing generated")

    # --- Step 7: Persist ---
    print("\n[7/7] Saving intelligence report...")
    out = {
        "generated_at": iso_now(),
        "company": company,
        "stats": {
            "n_documents": index.count(),
            "n_sources": len(set(d["source"] for d in all_docs)),
            "sources": sorted(list(set(d["source"] for d in all_docs))),
            "source_breakdown": {
                src: len([d for d in all_docs if d.get("source") == src])
                for src in sorted(set(d["source"] for d in all_docs))
            },
        },
        "agent_log": agent_log,
        "opportunities": opportunities,
        "risks": risks,
        "trends": trends,
        "recommendations": recommendations,
        "briefing": briefing,
    }

    out_path = Path(cfg["storage"]["processed_path"]) / "intelligence_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    # Also save agent log separately for inspection
    log_path = Path(cfg["storage"]["processed_path"]) / "agent_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(agent_log, f, indent=2, ensure_ascii=False)

    print(f"\n=== Done. Report saved to {out_path} ===")
    print(f"=== Agent log saved to {log_path} ===")
    print(f"=== Total documents indexed: {index.count()} ===")
    print("Now run:  python -m streamlit run dashboard.py")


if __name__ == "__main__":
    main()
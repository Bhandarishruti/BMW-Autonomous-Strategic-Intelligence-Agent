"""Executive Intelligence Dashboard — Streamlit app.

Sections:
  1. Company Overview
  🤖 Agent Reasoning Trace
  2. Market Intelligence
  3. Opportunity Monitor
  4. Risk Monitor
  4b. Trend Monitor
  5. Sentiment Analysis
  6. Strategic Recommendations  ← shows validation verdict per recommendation
  7. CEO Briefing
  + Ask the Agent (live RAG Q&A)
"""
from dotenv import load_dotenv
load_dotenv()

import json
import subprocess
import sys
import time
from pathlib import Path
from collections import Counter
from datetime import datetime

import streamlit as st
import pandas as pd
import plotly.express as px

from src.utils import load_config
from src.indexer import HybridIndex
from src.llm_client import LLMClient

st.set_page_config(
    page_title="BMW Strategic Intelligence Agent",
    page_icon="🧭",
    layout="wide",
)

CFG = load_config("config/config.yaml")
REPORT_PATH = Path(CFG["storage"]["processed_path"]) / "intelligence_report.json"
SENT_PATH   = Path(CFG["storage"]["processed_path"]) / "sentiment.json"


# ── cached loaders ──────────────────────────────────────────────────────────
@st.cache_data(ttl=60)
def load_report():
    if not REPORT_PATH.exists():
        return None
    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(ttl=60)
def load_sentiment():
    if not SENT_PATH.exists():
        return []
    with open(SENT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_index():
    return HybridIndex(CFG)


@st.cache_resource
def load_llm():
    return LLMClient(
        temperature=CFG["llm"]["temperature"],
        max_tokens=CFG["llm"]["max_tokens"],
    )


# ── SIDEBAR ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔄 Live Data Refresh")
    st.markdown(
        "Click **Refresh Now** to re-collect live data from all sources "
        "and regenerate the full intelligence report."
    )

    st.markdown("**Sources monitored:**")
    st.markdown("- 🏢 BMW Group PressClub")
    st.markdown("- 📰 RSS Feeds (Reuters, Electrek, InsideEVs, AutoNews…)")
    st.markdown("- 📖 Wikipedia (BMW, competitors, industry topics)")
    st.markdown("- 💰 Yahoo Finance (BMW.DE)")
    st.markdown("- 🗞️ NewsAPI (if key configured in .env)")
    st.markdown("- 💬 HackerNews (public sentiment)")

    st.divider()

    refresh_clicked = st.button("🚀 Refresh Now", type="primary", use_container_width=True)
    if refresh_clicked:
        st.session_state["refreshing"] = True

    if st.session_state.get("refreshing", False):
        st.warning("⏳ Pipeline running… autonomous agent will plan its own queries. ~8–10 min.")
        log_box      = st.empty()
        progress_bar = st.sidebar.progress(0, text="Starting…")

        PROGRESS_MAP = {
            "[1/5]":           (10, "Collecting documents…"),
            "[2/5]":           (25, "Indexing into ChromaDB…"),
            "[3/5]":           (40, "Scoring sentiment…"),
            "[4/5]":           (50, "Initialising LLM…"),
            "[5/5]":           (60, "Running autonomous agent…"),
            "[AGENT] ── Step": (65, "Agent researching…"),
            "Phase 2":         (80, "Generating recommendations…"),
            "Phase 3":         (88, "Validating recommendations…"),
            "Phase 4":         (93, "Generating CEO briefing…"),
            "Done.":           (100, "✅ Complete!"),
        }
        SKIP_TOKENS = [
            "telemetry", "tokenizers:", "To disable", "Avoid using",
            "Explicitly set", "huggingface/", "it/s]", "Batches:",
            "WARNING:", "UserWarning",
        ]

        process = subprocess.Popen(
            [sys.executable, "run_pipeline.py"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        log_lines = []
        for line in iter(process.stdout.readline, ""):
            line = line.rstrip()
            if not line or any(t in line for t in SKIP_TOKENS):
                continue
            log_lines.append(line)
            log_box.code("\n".join(log_lines[-18:]), language=None)
            for key, (pct, label) in PROGRESS_MAP.items():
                if key in line:
                    progress_bar.progress(pct, text=label)
                    break

        process.wait()
        progress_bar.progress(100, text="✅ Complete!")

        st.session_state["refreshing"] = False
        if process.returncode == 0:
            st.success("✅ Data refreshed successfully!")
            st.cache_data.clear()
            time.sleep(1)
            st.rerun()
        else:
            st.error("❌ Pipeline failed — check log above.")

    st.divider()
    st.markdown("**Auto-refresh**")
    auto_refresh = st.toggle("Reload dashboard every 60s", value=False)
    if auto_refresh:
        st.caption("Reloads data from disk every 60 seconds.")
        time.sleep(60)
        st.cache_data.clear()
        st.rerun()

    if REPORT_PATH.exists():
        mtime = datetime.fromtimestamp(REPORT_PATH.stat().st_mtime)
        st.caption(f"Last report: {mtime.strftime('%Y-%m-%d %H:%M')}")


# ── Load data ────────────────────────────────────────────────────────────────
report            = load_report()
sentiment_records = load_sentiment()

if report is None:
    st.title("🧭 BMW Strategic Intelligence Agent")
    st.warning(
        "No intelligence report found yet.  \n"
        "Click **🚀 Refresh Now** in the sidebar to run the autonomous agent and generate the report."
    )
    st.stop()

company = report["company"]
stats   = report["stats"]


# ── HEADER ───────────────────────────────────────────────────────────────────
col_title, col_badge = st.columns([4, 1])
with col_title:
    st.title(f"🧭 Strategic Intelligence Agent — {company['name']}")
    st.caption(f"Report generated: {report['generated_at']} · Industry: {company['industry']}")
with col_badge:
    st.markdown("<br>", unsafe_allow_html=True)
    try:
        age_mins = (
            datetime.utcnow()
            - datetime.fromisoformat(report["generated_at"].replace("Z", ""))
        ).total_seconds() / 60
        if age_mins < 60:
            st.success(f"🟢 Fresh ({int(age_mins)}m ago)")
        elif age_mins < 1440:
            st.warning(f"🟡 {int(age_mins/60)}h ago")
        else:
            st.error(f"🔴 {int(age_mins/1440)}d ago — refresh recommended")
    except Exception:
        pass


# ── SECTION 1: Company Overview ──────────────────────────────────────────────
st.header("1. Company Overview")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Company",     company["short_name"])
c2.metric("Industry",    company["industry"])
c3.metric("Documents",   stats["n_documents"])
c4.metric("Sources",     stats["n_sources"])
c5.metric("Last Update", report["generated_at"][:10])
st.caption("Sources used: " + ", ".join(stats["sources"]))

breakdown = stats.get("source_breakdown", {})
if breakdown:
    df_src = pd.DataFrame(list(breakdown.items()), columns=["source", "docs"])
    fig_src = px.bar(
        df_src, x="source", y="docs", text="docs",
        title="Documents collected per source",
        color="source",
    )
    fig_src.update_layout(showlegend=False, height=300)
    st.plotly_chart(fig_src, use_container_width=True)

st.divider()


# ── AGENT REASONING TRACE ────────────────────────────────────────────────────
agent_log = report.get("agent_log", {})
if agent_log:
    st.header("🤖 Agent Reasoning Trace")
    st.caption(
        "The autonomous agent followed: "
        "**Goal → Plan → Retrieve → Analyze → Decide → Recommend → Validate**. "
        "Every decision below was made autonomously — not hardcoded."
    )

    fc      = agent_log.get("final_counts", {})
    rec_val = agent_log.get("recommendation_validation_summary", {})

    # 5 metrics — Finding Validations removed
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Steps Taken",     agent_log.get("total_steps", 0))
    m2.metric("Queries Run",     len(agent_log.get("queries_run", [])))
    m3.metric("Self-Terminated", "✅ Yes" if agent_log.get("self_terminated") else "⚠️ Forced")
    m4.metric("Recs Generated",  rec_val.get("total", fc.get("recommendations", 0)))
    m5.metric("Recs Approved",   rec_val.get("approved", "—"))

    # Step-by-step reasoning
    with st.expander("📋 Step-by-step agent decisions (research phase)", expanded=False):
        reasoning_log = agent_log.get("reasoning_log", [])
        if not reasoning_log:
            st.info("No step-by-step log captured.")
        else:
            tool_emoji = {
                "search":    "🔍",
                "summarise": "📝",
                "validate":  "✅",
                "conclude":  "🏁",
            }
            for entry in reasoning_log:
                emoji = tool_emoji.get(entry.get("tool", ""), "•")
                with st.container(border=True):
                    cols = st.columns([1, 8])
                    cols[0].markdown(f"### {emoji}")
                    cols[1].markdown(
                        f"**Step {entry.get('step','?')} — Tool: `{entry.get('tool','')}`**"
                    )
                    arg = entry.get("argument", "")
                    if arg:
                        cols[1].markdown(f"**Argument:** _{arg}_")
                    reasoning = entry.get("reasoning", "")
                    if reasoning:
                        cols[1].caption(f"💭 Reasoning: {reasoning}")

    # Queries chosen by agent
    queries = agent_log.get("queries_run", [])
    if queries:
        with st.expander("🔎 Queries the agent autonomously chose", expanded=False):
            st.caption("NOT hardcoded — generated dynamically by the planner LLM.")
            for i, qry in enumerate(queries, 1):
                st.markdown(f"{i}. `{qry}`")

    # Summaries
    summaries = agent_log.get("summaries", [])
    if summaries:
        with st.expander("📝 Agent-generated summaries", expanded=False):
            for i, s in enumerate(summaries, 1):
                if isinstance(s, dict):
                    st.write(s.get("content", str(s)))
                else:
                    st.write(s)
                if i < len(summaries):
                    st.divider()

    st.divider()


# ── SECTION 2: Market Intelligence ──────────────────────────────────────────
st.header("2. Market Intelligence")
st.caption("Live documents from all monitored sources, sorted newest first.")

try:
    idx             = load_index()
    all_docs        = idx.all_documents()
    all_docs_sorted = sorted(all_docs, key=lambda x: x.get("collected_at", ""), reverse=True)

    COMPETITORS = [c.lower() for c in company.get("competitors", [])]
    competitor_docs = [
        d for d in all_docs_sorted
        if d.get("source") == "wikipedia"
        and any(c in (d.get("title","") + d.get("text","")).lower() for c in COMPETITORS)
        and "bmw" not in d.get("title","").lower()
    ]

    tabs = st.tabs([
        "📰 News (RSS + Yahoo)",
        "🗞️ NewsAPI",
        "🏢 BMW PressClub",
        "📖 Wikipedia",
        "🏎️ Competitors",
        "💬 Public Sentiment",
        "📊 Source Mix",
    ])

    def _doc_card(d):
        with st.container(border=True):
            st.markdown(f"**{d.get('title','(no title)')}**")
            st.caption(
                f"{d.get('source_detail','')}  ·  "
                f"{(d.get('published') or d.get('collected_at',''))[:10]}"
            )
            st.write((d.get("text") or "")[:400] + "…")
            if d.get("url"):
                st.markdown(f"[Source ↗]({d['url']})")

    with tabs[0]:
        news = [d for d in all_docs_sorted if d.get("source") in ("rss", "yahoo")][:25]
        if not news:
            st.info("No RSS/Yahoo articles yet.")
        for d in news:
            _doc_card(d)

    with tabs[1]:
        na = [d for d in all_docs_sorted if d.get("source") == "newsapi"][:25]
        if not na:
            st.info("No NewsAPI items yet. Add NEWSAPI_KEY to .env and re-run the pipeline.")
        for d in na:
            _doc_card(d)

    with tabs[2]:
        pr = [d for d in all_docs_sorted if d.get("source") == "pressclub"][:20]
        if not pr:
            st.info("No PressClub items captured this run.")
        for d in pr:
            _doc_card(d)

    with tabs[3]:
        wiki = [d for d in all_docs_sorted if d.get("source") == "wikipedia"][:20]
        if not wiki:
            st.info("No Wikipedia articles yet.")
        for d in wiki:
            with st.container(border=True):
                st.markdown(f"**{d.get('title','(no title)')}**")
                st.caption(f"{d.get('source_detail','')}  ·  Wikipedia")
                st.write((d.get("text") or "")[:400] + "…")
                if d.get("url"):
                    st.markdown(f"[Read on Wikipedia ↗]({d['url']})")

    with tabs[4]:
        st.caption(f"Wikipedia articles covering: {', '.join(company.get('competitors', []))}")
        if not competitor_docs:
            st.info("No competitor articles found.")
        for d in competitor_docs[:15]:
            _doc_card(d)

    with tabs[5]:
        hn = [d for d in all_docs_sorted if d.get("source") == "hackernews"][:20]
        st.caption("Tech community public opinions on BMW from HackerNews.")
        if not hn:
            st.info("No HackerNews items yet.")
        for d in hn:
            _doc_card(d)

    with tabs[6]:
        src_counts = Counter([d.get("source") for d in all_docs])
        df_mix = pd.DataFrame({
            "source":    list(src_counts.keys()),
            "documents": list(src_counts.values()),
        })
        fig_mix = px.bar(
            df_mix, x="source", y="documents", text="documents",
            title="Total documents per source", color="source",
        )
        fig_mix.update_layout(showlegend=False)
        st.plotly_chart(fig_mix, use_container_width=True)

except Exception as e:
    st.error(f"Could not load index for Market Intelligence: {e}")

st.divider()


# ── SECTION 3: Opportunity Monitor ──────────────────────────────────────────
st.header("3. Opportunity Monitor")
opps = report.get("opportunities", [])
if not opps:
    st.info("No opportunities extracted yet.")
else:
    impact_rank = {"High": 3, "Medium": 2, "Low": 1}
    opps_sorted = sorted(
        opps,
        key=lambda o: (-impact_rank.get(o.get("impact_level", ""), 0), -o.get("confidence", 0)),
    )
    for o in opps_sorted:
        with st.container(border=True):
            cols = st.columns([3, 1, 1])
            cols[0].markdown(f"### 🚀 {o.get('title', '(untitled)')}")
            cols[1].metric("Impact",     o.get("impact_level", "—"))
            cols[2].metric("Confidence", o.get("confidence", 0))
            st.write(o.get("description", ""))
            if o.get("expected_impact"):
                st.caption(f"**Expected impact:** {o['expected_impact']}")
            with st.expander("Evidence"):
                for e in o.get("evidence", [])[:5]:
                    st.markdown(
                        f"- **{e.get('title','(no title)')}** "
                        f"· _{e.get('source_detail','') or e.get('source','')}_"
                    )
                    if e.get("url"):
                        st.markdown(f"  [Source ↗]({e['url']})")
                    if e.get("snippet"):
                        st.caption(e["snippet"][:200] + "…")

st.divider()


# ── SECTION 4: Risk Monitor ──────────────────────────────────────────────────
st.header("4. Risk Monitor")
risks = report.get("risks", [])
if not risks:
    st.info("No risks extracted yet.")
else:
    sev_rank     = {"High": 3, "Medium": 2, "Low": 1}
    risks_sorted = sorted(
        risks,
        key=lambda r: (-sev_rank.get(r.get("severity", ""), 0), -r.get("confidence", 0)),
    )
    for r in risks_sorted:
        with st.container(border=True):
            cols = st.columns([3, 1, 1, 1])
            cols[0].markdown(f"### ⚠️ {r.get('title', '(untitled)')}")
            cols[1].metric("Severity",   r.get("severity", "—"))
            cols[2].metric("Category",   r.get("category", "—"))
            cols[3].metric("Confidence", r.get("confidence", 0))
            st.write(r.get("description", ""))
            with st.expander("Evidence"):
                for e in r.get("evidence", [])[:5]:
                    st.markdown(
                        f"- **{e.get('title','(no title)')}** "
                        f"· _{e.get('source_detail','') or e.get('source','')}_"
                    )
                    if e.get("url"):
                        st.markdown(f"  [Source ↗]({e['url']})")
                    if e.get("snippet"):
                        st.caption(e["snippet"][:200] + "…")

st.divider()


# ── SECTION 4b: Trend Monitor ────────────────────────────────────────────────
st.header("4b. Trend Monitor")
trends_data = report.get("trends", [])
if not trends_data:
    st.info("No trends extracted yet.")
else:
    for t in trends_data:
        cat = t.get("category", "")
        with st.container(border=True):
            cols = st.columns([3, 1, 1])
            cols[0].markdown(f"### 📈 {t.get('title', '(untitled)')}")
            cols[1].metric("Category",   cat.replace("_", " ").title())
            cols[2].metric("Confidence", t.get("confidence", 0))
            st.write(t.get("description", ""))
            with st.expander("Evidence"):
                for e in t.get("evidence", [])[:5]:
                    st.markdown(
                        f"- **{e.get('title','(no title)')}** "
                        f"· _{e.get('source_detail','') or e.get('source','')}_"
                    )
                    if e.get("url"):
                        st.markdown(f"  [Source ↗]({e['url']})")
                    if e.get("snippet"):
                        st.caption(e["snippet"][:200] + "…")

st.divider()


# ── SECTION 5: Sentiment Analysis ───────────────────────────────────────────
st.header("5. Sentiment Analysis")
if not sentiment_records:
    st.info("No sentiment data found.")
else:
    df_sent = pd.DataFrame(sentiment_records)
    df_sent["date"] = pd.to_datetime(
        df_sent.apply(
            lambda r: (r.get("published") or r.get("collected_at") or "")[:10], axis=1
        ),
        errors="coerce",
    )

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("📰 News Sentiment (FinBERT)")
        news_df = df_sent[df_sent["source"].isin(["rss", "yahoo", "pressclub", "newsapi"])]
        if len(news_df) > 0:
            counts = news_df["label"].value_counts().reset_index()
            counts.columns = ["label", "count"]
            fig = px.pie(
                counts, names="label", values="count", color="label",
                color_discrete_map={"positive": "#2ca02c", "negative": "#d62728", "neutral": "#7f7f7f"},
            )
            st.plotly_chart(fig, use_container_width=True)
            st.metric("Avg news sentiment score", f"{news_df['score'].mean():.3f}")
        else:
            st.info("No news sentiment data yet.")

    with col_b:
        st.subheader("💬 Public Sentiment (HackerNews)")
        hn_df = df_sent[df_sent["source"] == "hackernews"]
        if len(hn_df) > 0:
            counts_hn = hn_df["label"].value_counts().reset_index()
            counts_hn.columns = ["label", "count"]
            fig_hn = px.pie(
                counts_hn, names="label", values="count", color="label",
                color_discrete_map={"positive": "#2ca02c", "negative": "#d62728", "neutral": "#7f7f7f"},
            )
            st.plotly_chart(fig_hn, use_container_width=True)
            st.metric("Avg public sentiment score", f"{hn_df['score'].mean():.3f}")
        else:
            st.info("No HackerNews sentiment yet.")

    st.subheader("Sentiment trend over time")
    df_trend = df_sent.dropna(subset=["date"]).copy()
    if len(df_trend) > 5:
        df_trend["week"] = df_trend["date"].dt.to_period("W").dt.start_time
        weekly = df_trend.groupby(["week", "source"], as_index=False)["score"].mean()
        fig3 = px.line(
            weekly, x="week", y="score", color="source", markers=True,
            title="Weekly average sentiment by source",
        )
        fig3.add_hline(y=0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("Not enough dated documents for a trend line yet.")

    st.subheader("Average sentiment score by source")
    src_sent = df_sent.groupby("source")["score"].mean().reset_index()
    src_sent.columns = ["source", "avg_score"]
    fig4 = px.bar(
        src_sent, x="source", y="avg_score", text=src_sent["avg_score"].round(3),
        color="avg_score", color_continuous_scale="RdYlGn",
        title="Average sentiment score per source",
    )
    st.plotly_chart(fig4, use_container_width=True)

st.divider()


# ── SECTION 6: Strategic Recommendations ────────────────────────────────────
st.header("6. Strategic Recommendations")
st.caption(
    "Each recommendation was **validated by the agent** before being presented. "
    "The validation verdict is shown on each card."
)
recs = report.get("recommendations", [])
if not recs:
    st.info("No recommendations generated yet.")
else:
    pri_rank    = {"High": 3, "Medium": 2, "Low": 1}
    recs_sorted = sorted(recs, key=lambda r: -pri_rank.get(r.get("priority", ""), 0))
    for r in recs_sorted:
        priority = r.get("priority", "Medium")
        emoji    = "🔴" if priority == "High" else "🟡" if priority == "Medium" else "🟢"

        validation = r.get("validation", {})
        verdict    = validation.get("verdict", "approved")
        approved   = validation.get("approved", True)
        val_reason = validation.get("reason", "")
        suggestion = validation.get("suggestion", "")

        with st.container(border=True):
            cols = st.columns([4, 1, 1, 1])
            cols[0].markdown(f"### {emoji} {r.get('title','(untitled)')}")
            cols[1].metric("Priority", priority)
            cols[2].metric("Risk",     r.get("risk_level", "—"))
            cols[3].metric("Horizon",  r.get("time_horizon", "—"))

            st.write(r.get("rationale", ""))
            st.caption(f"**Expected impact:** {r.get('expected_impact','—')}")

            # Validation badge
            if verdict == "approved":
                st.success(f"✅ Agent validation: **Approved** — {val_reason}")
            elif verdict == "needs_revision":
                st.warning(f"⚠️ Agent validation: **Needs revision** — {val_reason}")
                if suggestion:
                    st.caption(f"💡 Suggestion: {suggestion}")
            elif verdict == "rejected":
                st.error(f"❌ Agent validation: **Rejected** — {val_reason}")
            else:
                st.info(f"ℹ️ Agent validation: {verdict}")

            with st.expander("Supporting evidence"):
                for e in r.get("evidence", [])[:6]:
                    src = e.get("source_detail") or e.get("source", "")
                    st.markdown(
                        f"- _[{e.get('from','')}]_ "
                        f"**{e.get('title','(no title)')}** · {src}"
                    )
                    if e.get("url"):
                        st.markdown(f"  [Source ↗]({e['url']})")

st.divider()


# ── SECTION 7: CEO Briefing ──────────────────────────────────────────────────
st.header("7. CEO Briefing")
briefing = report.get("briefing", "")
if briefing:
    st.markdown(briefing)
else:
    st.info("No briefing generated yet.")

st.divider()


# ── BONUS: Ask the Agent (live RAG) ─────────────────────────────────────────
st.header("🤖 Ask the Agent  —  Live RAG Q&A")
st.caption(
    "Type any strategic question. The agent retrieves the most relevant "
    "documents from the live index and answers with citations."
)
q = st.text_input(
    f"Ask a strategic question about {company['short_name']}",
    placeholder="e.g. What is BMW's biggest threat in China?",
)
if q:
    try:
        idx  = load_index()
        llm  = load_llm()
        docs = idx.search(q, top_k=6)
        if not docs:
            st.warning("No relevant documents found for that query.")
        else:
            context = "\n\n".join([
                f"[Doc {i+1} | {d.get('source_detail','')}] {d.get('title','')}\n"
                f"{d.get('text','')[:800]}"
                for i, d in enumerate(docs)
            ])
            system_prompt = (
                "You are a strategic advisor to the BMW CEO. "
                "Answer only from the provided documents. "
                "Cite [Doc N] for every claim you make."
            )
            user_prompt = (
                f"Question: {q}\n\nDocuments:\n{context}\n\n"
                "Answer concisely with citations."
            )
            with st.spinner("Reasoning over retrieved documents…"):
                answer = llm.chat(system_prompt, user_prompt)
            st.markdown(answer)
            with st.expander("📄 Retrieved source documents"):
                for i, d in enumerate(docs):
                    st.markdown(
                        f"**[Doc {i+1}] {d.get('title','(no title)')}** "
                        f"· _{d.get('source_detail','')}_"
                    )
                    st.caption((d.get("text") or "")[:300] + "…")
                    if d.get("url"):
                        st.markdown(f"[Source ↗]({d['url']})")
    except Exception as e:
        st.error(f"Live RAG failed: {e}")

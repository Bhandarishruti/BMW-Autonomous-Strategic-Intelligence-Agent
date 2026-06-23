# BMW Strategic Intelligence Agent

> NLP Final Project — Autonomous AI CEO Strategic Intelligence Agent  
> Target company: **BMW Group**

An AI-powered **Autonomous Strategic Intelligence Agent** that continuously collects live information about BMW Group from **6 independent public sources**, autonomously plans its own research queries, analyzes opportunities, risks, and trends, and generates evidence-based CEO-level strategic recommendations.

> **The goal is not information retrieval — it is autonomous strategic decision-making with supporting evidence.**

---

## 1. System Architecture

```
          ┌────────────────────────────────────────────────────────────────────┐
          │                        DATA SOURCES (6)                           │
          │                                                                    │
          │  PressClub   RSS Feeds   Wikipedia   Yahoo Fin.  NewsAPI  HackerNews│
          │  (official)  (industry)  (knowledge) (financial) (broad)  (public) │
          └──────┬──────────┬───────────┬───────────┬─────────┬──────────┬────┘
                 │          │           │           │         │          │
                 ▼          ▼           ▼           ▼         ▼          ▼
          ┌────────────────────────────────────────────────────────────────────┐
          │  COLLECTORS (collectors.py)                                        │
          │  · Unified document schema  · Keyword filtering  · Two-stage dedup │
          └──────────────────────────────┬─────────────────────────────────────┘
                                          │
                                          ▼
          ┌────────────────────────────────────────────────────────────────────┐
          │  KNOWLEDGE REPOSITORY                                              │
          │  ┌─────────────────────┐          ┌─────────────────────┐         │
          │  │  ChromaDB (dense)   │          │  BM25Okapi (sparse) │         │
          │  │  bge-small-en-v1.5  │          │  tokenized corpus   │         │
          │  │  384-dim HNSW cosine│          │                     │         │
          │  └──────────┬──────────┘          └──────────┬──────────┘         │
          │             └────────── RRF (k=60) ───────────┘                   │
          └──────────────────────────────┬─────────────────────────────────────┘
                                          │
                     ┌────────────────────┴────────────────────┐
                     ▼                                         ▼
     ┌───────────────────────────────┐       ┌───────────────────────────────┐
     │  AUTONOMOUS STRATEGIC AGENT   │       │  SENTIMENT ANALYSIS           │
     │  Dynamic planning loop        │       │  FinBERT  → news/finance      │
     │  4 tools: search/summarise/   │       │  VADER    → community text    │
     │  validate/conclude            │       │                               │
     │  Working memory across steps  │       │                               │
     │  Self-terminating when done   │       │                               │
     └──────────────┬────────────────┘       └───────────────────────────────┘
                    │
                    ▼
     ┌───────────────────────────────┐
     │  AI CEO AGENT                 │
     │  Cross-cutting synthesis      │
     │  4-6 prioritized recs         │
     │  Linked evidence + briefing   │
     └──────────────┬────────────────┘
                    │
                    ▼
     ┌───────────────────────────────┐
     │  STREAMLIT DASHBOARD          │
     │  BMW-themed professional UI   │
     │  7 sections + live RAG Q&A    │
     │  Live refresh sidebar         │
     └───────────────────────────────┘
```

---

## 2. Data Flow

```
[6 collectors] → [normalize + dedup] → [data/raw/documents.jsonl]
                                                │
                                                ▼
                              [bge-small embed] → [ChromaDB HNSW]
                              [tokenize]        → [BM25 pickle]
                                                │
                                                ▼
                                  Hybrid Search (RRF fusion)
                                  ┌─────────────┴──────────────┐
                                  ▼                            ▼
                    Autonomous Strategic Agent          Sentiment Analysis
                    PLAN → SEARCH → REASON →           (FinBERT + VADER)
                    UPDATE MEMORY → DECIDE →
                    (loop or CONCLUDE)
                                  │                            │
                                  ▼                            │
                          CEO Agent (LLM synthesis)            │
                                  │                            │
                                  ▼                            ▼
                    data/processed/intelligence_report.json + sentiment.json
                                  │
                                  ▼
                         Streamlit dashboard.py
```

---

## 3. Technology Stack

| Layer | Choice | Why |
|---|---|---|
| LLM | **Qwen3 8B** via Ollama | Open-weights, strong reasoning, JSON-friendly, free |
| LLM serving | **Ollama** (OpenAI-compatible API) | One-binary install, quantization handled, backend-swappable |
| Speed | **`/no_think` flag** | Disables Qwen3 chain-of-thought → 60s→10s per call |
| Embeddings | **BAAI/bge-small-en-v1.5** | Top MTEB at 384 dims, fast on CPU |
| Vector DB | **ChromaDB** (persistent) | Metadata filtering, single-file, no server needed |
| Sparse retrieval | **rank_bm25 (BM25Okapi)** | Exact-match for "Neue Klasse", "iX", "BMW.DE" |
| Fusion | **Reciprocal Rank Fusion** | Parameter-light, no score calibration between BM25+dense |
| Sentiment | **FinBERT + VADER** | FinBERT for financial news, VADER for community text |
| Scraping | requests + BeautifulSoup + feedparser + yfinance | Standard, free, no auth |
| Dashboard | **Streamlit + Plotly** | BMW-themed professional UI, live refresh built-in |

---

## 4. Data Sources

| # | Source | Type | What it provides | Approx docs |
|---|---|---|---|---|
| 1 | BMW Group PressClub | Company | Official press releases, product launches | 20-40 |
| 2 | RSS Feeds | News | Reuters, Electrek, InsideEVs, AutoNews, Google News, Bing News | 30-50 |
| 3 | Wikipedia | Research | BMW, competitors (BYD/Tesla/Mercedes), EV industry, Neue Klasse | 30-50 |
| 4 | Yahoo Finance | Financial | Financial news for BMW.DE ticker | 10-25 |
| 5 | NewsAPI | News | 500+ outlets aggregated: AP, Handelsblatt, FT, etc. | 40-50 |
| 6 | HackerNews | Community | Tech community **public sentiment** on BMW EV/software strategy | 20-30 |

**Total: 150-245 documents per run** — well above the 100-document minimum.

---

## 5. Autonomous Agent Design

### 5.1 Agent Loop

The core of the system is a fully autonomous planning loop. Unlike a fixed pipeline, the agent decides at every step what to do next based on what it already knows:

```
START with goal only
      ↓
PLAN: LLM decides which tool to use and what query to run
      ↓
EXECUTE: run chosen tool (search / summarise / validate / conclude)
      ↓
REASON: extract findings from tool output
      ↓
UPDATE MEMORY: store findings + mark query as done
      ↓
DECIDE: do I have enough?
      → NO: back to PLAN with updated memory
      → YES: CONCLUDE and produce final output
```

### 5.2 Four Agent Tools

| Tool | What it does |
|---|---|
| `search` | Runs a hybrid search query and retrieves top-5 documents |
| `summarise` | Compresses current findings into a concise executive summary |
| `validate` | Cross-checks a specific finding against a second source |
| `conclude` | Agent signals it has enough evidence and produces final output |

### 5.3 Working Memory

The agent maintains a `WorkingMemory` object across all steps containing:
- All opportunities, risks, and trends found so far
- All queries already run (prevents repetition)
- A running `findings_summary()` injected into every LLM planning call
- A full `reasoning_log` of every decision made (saved to `agent_log.json`)

### 5.4 Self-Termination

The agent self-terminates when it judges it has sufficient evidence:
- Minimum 3 opportunities
- Minimum 3 risks
- Minimum 2 trends

`MAX_STEPS = 12` acts as a safety net only — the agent typically concludes before reaching it.

### 5.5 Agent Log

Every run produces `data/processed/agent_log.json` containing:
- Total steps taken
- Every query the agent chose to run
- The tool and reasoning behind each decision
- Whether the agent self-terminated or hit the safety limit

---

## 6. Design Decisions

### 6.1 Why hybrid retrieval (BM25 + dense)?
Dense embeddings blur exact product names ("i7" vs "i4", "BMW.DE"). BM25 catches exact matches. RRF combines both without score calibration. Formula: `score(d) = Σ 1/(k + rank(d))` where k=60.

### 6.2 Why an autonomous agent instead of fixed queries?
Fixed queries (e.g. hardcoded "BMW China BYD competition") are brittle — they always run regardless of what has already been found. The autonomous agent dynamically decides what to search for next based on gaps in its current findings. This produces more complete and non-redundant intelligence.

### 6.3 Why RAG per query rather than full corpus to LLM?
Qwen3 8B can't hold 200 documents in context. Each agent search retrieves the 5 most relevant docs per query. Each LLM call is focused, fast, and grounded in real documents — not hallucinated from training data.

### 6.4 Why Wikipedia as a source?
Provides background knowledge on BMW products, competitors, and industry. Enriches the index so queries like "what is Neue Klasse" have grounding context. MediaWiki API is free, no credentials needed.

### 6.5 Why HackerNews for public sentiment?
Reddit's API requires paid access and blocks public JSON. HackerNews Algolia API is completely free, no auth, no rate limits. Tech community opinions on BMW's software strategy and EV roadmap qualify as public/community sentiment.

### 6.6 Why deterministic confidence scoring?
LLM-reported confidence is noisy across runs. Score = `0.5×(doc_count/6) + 0.3×(source_diversity/6) + 0.2×(retrieval_strength)`. Same inputs → same score. Reproducible and examinable.

### 6.7 Why FinBERT for news + VADER for community text?
FinBERT (ProsusAI/finbert) is fine-tuned on financial corpora — it knows "miss earnings" is negative. VADER handles slang, capitalization, and informal writing well. Right tool per domain.

### 6.8 Why ChromaDB over FAISS?
FAISS lacks metadata filtering. ChromaDB supports `where={"source": "newsapi"}` filtering needed for dashboard tabs. At 200 docs, HNSW is more than fast enough.

### 6.9 Why `/no_think` on Qwen3?
Qwen3 8B chain-of-thought reasoning takes ~60s/call. For structured JSON extraction tasks it adds no quality benefit. `/no_think` in the system prompt cuts each call to ~10s, reducing full pipeline time significantly.

### 6.10 Why self-termination over fixed step count?
A fixed step count runs the same number of queries every time regardless of what was found. Self-termination means the agent stops as soon as it has sufficient evidence — no wasted LLM calls, no redundant findings.

---

## 7. AI Pipeline (per run)

1. **Collect** — 6 collectors: PressClub, RSS (9 feeds), Wikipedia (12 topics), Yahoo Finance, NewsAPI, HackerNews
2. **Deduplicate** — SHA-256 on normalized text + title-prefix near-dup check
3. **Embed** — `bge-small-en-v1.5`, L2-normalized, batch_size=32
4. **Index** — ChromaDB upsert (cosine HNSW); BM25Okapi rebuilt over full corpus
5. **Sentiment** — FinBERT for news/finance/wikipedia/newsapi; VADER for hackernews
6. **Autonomous agent loop** — dynamically planned steps:
   - PLAN: LLM chooses tool + query based on working memory
   - SEARCH: hybrid retrieve top-5 docs
   - REASON: Qwen3 8B JSON extraction → confidence scoring → evidence attachment
   - UPDATE MEMORY: store findings, log reasoning
   - DECIDE: self-terminate or continue
7. **CEO synthesis** — single LLM call → 4-6 prioritized recommendations with cross-links
8. **Briefing** — second LLM call → executive summary (What happened / Why it matters / What next)
9. **Persist** — `data/processed/intelligence_report.json` + `sentiment.json` + `agent_log.json`
10. **Serve** — `python -m streamlit run dashboard.py`

---

## 8. Dashboard Sections

| Section | What it shows |
|---|---|
| 1. Company Overview | Metrics + source breakdown bar chart |
| 2. Market Intelligence | 8 tabs: News · NewsAPI · PressClub · Wikipedia · **Competitors** · **Public Sentiment** · **Trends** · Source Mix |
| 3. Opportunity Monitor | Title · impact level · confidence · description · evidence with URLs |
| 4. Risk Monitor | Title · severity · category · confidence · evidence with URLs |
| 5. Sentiment Analysis | **News sentiment (FinBERT)** + **Public sentiment (HackerNews/VADER)** + trend line + per-source bar |
| 6. Strategic Recommendations | Priority · risk level · horizon · rationale · expected impact · evidence |
| 7. CEO Briefing | What happened / Why it matters / What should management do next |
| Ask the Agent | Live RAG Q&A with quick-question dropdown + cited answers |

---

## 9. Installation & Running

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com) installed

### Setup

```bash
# 1. Enter project
cd bmw_agent

# 2. Virtual environment
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Pull the LLM (one-time, ~5 GB)
ollama pull qwen3:8b
# Ollama auto-starts on Mac; if not: ollama serve

# 5. Configure
cp .env.example .env
# Set in .env:
#   OLLAMA_MODEL=qwen3:8b
#   NEWSAPI_KEY=your_free_key_from_newsapi.org

# 6. Run pipeline (~20-25 min with autonomous agent)
python run_pipeline.py

# 7. Launch dashboard
python -m streamlit run dashboard.py
```

### Re-running
ChromaDB deduplicates on document ID — re-runs only add new documents. Run daily for fresh intelligence.

### Live refresh from dashboard
Click **Refresh Now** in the sidebar. Streams live pipeline progress and auto-reloads when done.

---

## 10. Project Structure

```
bmw_agent/
├── config/
│   └── config.yaml              # All settings — sources, model, retrieval params
├── src/
│   ├── __init__.py
│   ├── utils.py                 # Config loader, hashing, text cleaning
│   ├── collectors.py            # 6 collectors + deduplicate
│   ├── indexer.py               # ChromaDB + BM25 + RRF hybrid search
│   ├── sentiment.py             # FinBERT (news) + VADER (community)
│   ├── llm_client.py            # Ollama wrapper + /no_think + JSON extraction
│   ├── autonomous_agent.py      # Autonomous agent: plan/search/reason/memory/conclude
│   └── ceo_agent.py             # Recommendation synthesis + executive briefing
├── data/
│   ├── raw/                     # documents.jsonl
│   ├── processed/               # intelligence_report.json, sentiment.json, agent_log.json
│   └── chroma/                  # Persistent vector store + BM25 pickle
├── run_pipeline.py              # End-to-end orchestration
├── dashboard.py                 # Streamlit BMW-themed dashboard
├── requirements.txt
├── .env.example
└── README.md
```

---

## 11. Requirements Coverage

| Requirement | Implementation |
|---|---|
| 3+ public sources | ✅ 6 sources (PressClub, RSS, Wikipedia, Yahoo, NewsAPI, HackerNews) |
| 100+ documents | ✅ 150-245 per run |
| Knowledge repository | ✅ ChromaDB + BM25 |
| Clean/dedup/embed/index | ✅ utils.py + collectors.py + indexer.py |
| Identify opportunities | ✅ Autonomous agent dynamically extracts via RAG |
| Identify risks | ✅ Autonomous agent dynamically extracts via RAG |
| Identify trends | ✅ Autonomous agent dynamically extracts, shown in dashboard |
| **Autonomous agent** | ✅ autonomous_agent.py — planning, tool use, memory, self-termination |
| **Tool usage** | ✅ search / summarise / validate / conclude |
| **Working memory** | ✅ WorkingMemory carries all findings + query history across steps |
| **Self-termination** | ✅ Agent concludes when evidence thresholds met |
| **Agent reasoning log** | ✅ agent_log.json records every decision made |
| AI CEO agent | ✅ ceo_agent.py — synthesis + prioritization + briefing |
| Evidence-based recs | ✅ Every rec links to indexed documents with URLs |
| Open-source LLM only | ✅ Qwen3 8B via Ollama |
| All 7 dashboard sections | ✅ Including trends tab + competitor tab + public sentiment |
| README with arch + data flow + tech stack + design decisions + AI pipeline | ✅ This file |

---

## 12. Limitations

- **Scrapers are fragile** — if PressClub HTML changes, RSS + Wikipedia + NewsAPI maintain 100+ docs
- **Non-determinism** — temperature=0.2 minimises variance but agent query choices differ slightly across runs
- **Confidence is heuristic** — scores are relative, not calibrated probabilities
- **HackerNews = tech community** — not general public; stated honestly in dashboard
- **No financial advice** — all outputs are educational NLP system results
- **Agent runtime** — autonomous loop takes ~20-25 min vs ~8 min for fixed queries; use MAX_STEPS=12 for demo

---

## 13. License

Educational / coursework use only. Third-party content remains property of original publishers.

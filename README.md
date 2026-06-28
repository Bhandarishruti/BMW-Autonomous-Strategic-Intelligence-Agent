# BMW Strategic Intelligence Agent

> NLP Final Project — Autonomous AI CEO Strategic Intelligence Agent
> Target company: **BMW Group**

An AI-powered **Autonomous Strategic Intelligence Agent** that continuously collects live information about BMW Group from **6 independent public sources**, autonomously plans its own research queries, analyzes opportunities, risks, and trends, validates recommendations, and generates evidence-based CEO-level strategic output.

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
     │  (autonomous_agent.py)        │       │  FinBERT  → news/finance      │
     │                               │       │  VADER    → community text    │
     │  Phase 1: Research loop       │       │  (sentiment.py)               │
     │    Plan → Search → Reason     │       │                               │
     │    → Update Memory → Decide   │       │                               │
     │  Phase 2: Recommendations     │       │                               │
     │  Phase 3: Validate recs       │       │                               │
     │  Phase 4: CEO briefing        │       │                               │
     └──────────────┬────────────────┘       └───────────────────────────────┘
                    │
                    ▼
     ┌───────────────────────────────┐
     │  STREAMLIT DASHBOARD          │
     │  7 sections + Agent Trace     │
     │  + Live RAG Q&A               │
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
                    ┌───────────────────────────┴───────────────────────────┐
                    ▼                                                       ▼
       Autonomous Strategic Agent                                 Sentiment Analysis
       Phase 1: PLAN → SEARCH → REASON                          (FinBERT + VADER)
              → UPDATE MEMORY → DECIDE                                      │
              → (loop until has_enough())                                   │
       Phase 2: CEO Recommendations                                         │
       Phase 3: Validate recommendations                                    │
       Phase 4: CEO briefing                                                │
                    │                                                       │
                    ▼                                                       ▼
          data/processed/intelligence_report.json            sentiment.json
                    │
                    ▼
             Streamlit dashboard.py
```

---

## 3. Technology Stack

| Layer | Choice | Why |
|---|---|---|
| LLM | **Qwen3 8B** via Ollama | Open-weights, strong reasoning, JSON-friendly, free — on the brief's recommended list |
| LLM serving | **Ollama** (OpenAI-compatible API) | One-binary install, quantization handled, backend-swappable |
| Speed | **`/no_think` flag** | Disables Qwen3 chain-of-thought → 60s→10s per call |
| Embeddings | **BAAI/bge-small-en-v1.5** | Top MTEB at 384 dims, fast on CPU — on the brief's recommended list |
| Vector DB | **ChromaDB** (persistent) | Metadata filtering, single-file, no server needed |
| Sparse retrieval | **rank_bm25 (BM25Okapi)** | Exact-match for "Neue Klasse", "iX", "BMW.DE" |
| Fusion | **Reciprocal Rank Fusion** | Parameter-light, no score calibration between BM25+dense |
| Sentiment (news) | **FinBERT** (ProsusAI/finbert) | BERT fine-tuned on financial corpora — understands domain language |
| Sentiment (community) | **VADER** | Rule-based, handles slang and informal writing — right tool for HackerNews |
| Scraping | requests + BeautifulSoup + feedparser + yfinance | Standard, free, no auth |
| Dashboard | **Streamlit + Plotly** | Professional UI, live refresh built-in |

---

## 4. Data Sources

| # | Source | Type | What it provides | Approx docs |
|---|---|---|---|---|
| 1 | BMW Group PressClub | Company | Official press releases, product launches, corporate announcements | 20–40 |
| 2 | RSS Feeds (9 feeds) | News | Reuters, Electrek, InsideEVs, AutoNews, MotorTrend, Car and Driver, TechCrunch, Google News, Bing News | 30–50 |
| 3 | Wikipedia (12 topics) | Research | BMW, competitors (BYD/Tesla/Mercedes), EV industry, Neue Klasse, autonomous driving | 30–50 |
| 4 | Yahoo Finance | Financial | Financial news for BMW.DE ticker | 10–25 |
| 5 | NewsAPI | News | 500+ outlets aggregated: AP, Handelsblatt, FT, Reuters, etc. | 40–50 |
| 6 | HackerNews | Community | Tech community **public sentiment** on BMW EV and software strategy — free, no auth | 20–30 |

**Total: 150–245 documents per run** — well above the 100-document minimum requirement.

---

## 5. Autonomous Agent Design

The core of the system is a fully autonomous 4-phase engine in `autonomous_agent.py`. Unlike a fixed pipeline with hardcoded queries, the agent decides at every step what to do next based on what it already knows.

### 5.1 Full Workflow

```
Goal → Plan → Retrieve → Analyze → Decide → Recommend → Validate
```

### 5.2 Phase 1: Research Loop

```
START with goal only
      ↓
PLAN: Qwen3 decides which tool to use and writes the query
      ↓
EXECUTE: run chosen tool (search / summarise / conclude)
      ↓
REASON: Qwen3 reads retrieved docs → extracts findings as JSON
      ↓
UPDATE MEMORY: store findings, mark query as done
      ↓
DECIDE: has_enough()? → NO: back to PLAN / YES: break to Phase 2
```

### 5.3 Phase 2: CEO Recommendations

After the research loop concludes, all findings are sent to Qwen3 in one call — cross-cutting synthesis that can identify when a single recommendation addresses both an opportunity and a risk simultaneously.

### 5.4 Phase 3: Recommendation Validation

Every recommendation is reviewed by a second LLM call **before the CEO sees it**. Checks:
1. Is it grounded in real evidence?
2. Is it specific and actionable?
3. Does it address the linked opportunity or risk?
4. Is the priority justified?

Each recommendation receives a verdict: `approved`, `needs_revision`, or `rejected`, shown in the dashboard with colour-coded badges.

### 5.5 Phase 4: CEO Briefing

Executive summary generated from validated recommendations only. Three sections: What happened / Why it matters / What should management do next.

### 5.6 Agent Tools (Research Phase)

| Tool | What it does | Type |
|---|---|---|
| `search` | Hybrid BM25 + ChromaDB retrieval → Qwen3 extracts findings | Non-LLM retrieval + LLM reasoning |
| `summarise` | Compresses all current findings into executive summary | LLM |
| `conclude` | Agent signals sufficient evidence → triggers Phase 2 | Logic gate |

### 5.7 Working Memory

`AgentMemory` dataclass carries ALL state between steps:
- Opportunities, risks, and trends found so far
- All queries already run (prevents repetition)
- `status()` snapshot injected into every planning call
- Full `reasoning_log` of every decision made

### 5.8 Self-Termination

The agent terminates when it has sufficient evidence:

```python
def has_enough(self) -> bool:
    return (
        len(self.opportunities) >= 3
        and len(self.risks)     >= 3
        and len(self.trends)    >= 2
    )
```

`MAX_STEPS = 20` acts as a safety net only — the agent typically concludes before reaching it.

---

## 6. Key Design Decisions

### 6.1 Why autonomous agent instead of fixed queries?
Fixed queries always run regardless of what was already found. The autonomous agent dynamically decides what to search for based on gaps in working memory. No hardcoded query lists — every query is generated by Qwen3 reading the current memory state.

### 6.2 Why hybrid retrieval (BM25 + dense)?
Dense embeddings blur exact product names ("i7" vs "i4", "BMW.DE"). BM25 catches exact matches. RRF combines both without score calibration. Formula: `score(d) = Σ 1/(k + rank(d))` where k=60 from Cormack et al. 2009.

### 6.3 Why RAG per query rather than full corpus to LLM?
Qwen3 8B cannot hold 200+ documents in context. Each agent search retrieves the top 5 most relevant documents. Each LLM call is focused, fast (~10s), and grounded in real documents — not hallucinated from training data.

### 6.4 Why validation at recommendation level only?
The professor's requirement is "Validation of recommendations before presenting them" — not validation of intermediate findings. Recommendation validation in Phase 3 directly satisfies this requirement: a second LLM call critically reviews each recommendation before the CEO sees it.

### 6.5 Why deterministic confidence scoring?
LLM-reported confidence is noisy across runs. Deterministic formula: `0.5×(doc_count/6) + 0.3×(source_diversity/6) + 0.2×(RRF_strength)`. Score uses RRF scores (higher = better match) — NOT raw ChromaDB L2 distances. Same inputs always produce the same score.

### 6.6 Why FinBERT for news + VADER for HackerNews?
FinBERT (ProsusAI/finbert) is BERT fine-tuned on financial corpora — it knows "miss earnings" is negative. VADER handles slang, capitalisation, and informal writing (HackerNews posts). Right tool per domain. Both run in Step 3 before the agent starts — separate from the agent pipeline.

### 6.7 Why ChromaDB over FAISS?
FAISS lacks metadata filtering. ChromaDB supports `where={"source": "newsapi"}` filtering needed for dashboard tabs. At 200–300 docs, HNSW is more than fast enough. FAISS's speed advantage only matters at millions of documents.

### 6.8 Why HackerNews for public sentiment?
Reddit's API now requires paid access and blocks public JSON. HackerNews uses the Algolia API — completely free, no authentication, no rate limits. The tech community on HackerNews actively discusses BMW's software-defined vehicle strategy.

### 6.9 Why `/no_think` on Qwen3?
Qwen3 8B chain-of-thought reasoning takes ~60s per call. For structured JSON extraction tasks it adds no quality benefit. Appending `/no_think` to the system prompt cuts each call to ~10s. For non-Qwen models this token is silently ignored.

### 6.10 Why merge CEO agent into autonomous_agent.py?
The professor's workflow is Goal → Plan → Retrieve → Analyze → Decide → Recommend → Validate. Having everything in one engine makes the complete workflow visible and traceable. Recommendation validation (Phase 3) is architecturally co-located with the research that produced the findings.

---

## 7. LLM Client Design

`llm_client.py` is the single communication bridge between all Python code and Qwen3 running in Ollama.

```python
# Every LLM call in the project goes through one of these:
llm.chat(system, user)           # free prose — briefing, summaries
llm.chat_json(system, user)      # structured JSON — planning, extraction, validation
```

Key features:
- **OpenAI-compatible endpoint** — points at `localhost:11434/v1` (Ollama). Swapping to vLLM or LM Studio is a one-line `base_url` change.
- **`/no_think` flag** — appended to every system prompt, disables Qwen3 chain-of-thought.
- **Robust JSON extraction** — `_extract_json()` strips markdown fences, tries direct parse, then searches for largest balanced `{}` block. Handles all noisy LLM outputs.
- **Per-call `max_tokens` override** — recommendation generation uses `max_tokens=2500` (largest prompt in the pipeline).
- **`httpx.Client()` explicit** — avoids the `proxies` kwarg conflict between newer OpenAI SDK versions and older httpx versions.

---

## 8. Sentiment Analysis Design

`sentiment.py` runs as a dedicated pipeline step (Step 3) before the agent starts — separate from the agent, not a tool.

| Source type | Model | Why |
|---|---|---|
| RSS, Yahoo Finance, PressClub, NewsAPI, Wikipedia | **FinBERT** | Fine-tuned on financial corpora — understands domain language |
| HackerNews | **VADER** | Rule-based — handles informal writing, capitalisation, sarcasm |

FinBERT outputs positive/negative/neutral with probability scores. VADER outputs a compound score in [-1, 1] thresholded at ±0.05. Both are faster and more reproducible than calling Qwen3 per document.

---

## 9. AI Pipeline (per run)

```
Step 1: Collect    — 6 collectors in sequence; SHA-256 deduplication
Step 2: Index      — bge-small-en-v1.5 embeddings → ChromaDB HNSW; BM25Okapi rebuilt
Step 3: Sentiment  — FinBERT for news/finance; VADER for HackerNews → sentiment.json
Step 4: LLM init   — LLMClient connects to Ollama (Qwen3 8B)
Step 5: Agent run  — 4 phases:
  Phase 1: Research loop (search + summarise + conclude)
  Phase 2: CEO recommendations (cross-cutting synthesis)
  Phase 3: Recommendation validation (before CEO sees them)
  Phase 4: CEO briefing
  → intelligence_report.json + agent_log.json
```

---

## 10. Dashboard Sections

| Section | What it shows |
|---|---|
| 1. Company Overview | Company metrics + source breakdown bar chart |
| 🤖 Agent Reasoning Trace | Steps taken · Queries run · Self-terminated · Recs generated · Recs approved · Step-by-step decisions · Autonomously chosen queries · Agent summaries |
| 2. Market Intelligence | 7 tabs: News · NewsAPI · BMW PressClub · Wikipedia · Competitors · Public Sentiment (HackerNews) · Source Mix |
| 3. Opportunity Monitor | Title · impact level · confidence · description · evidence with URLs |
| 4. Risk Monitor | Title · severity · category · confidence · evidence with URLs |
| 4b. Trend Monitor | Title · category · confidence · description · evidence with URLs |
| 5. Sentiment Analysis | News sentiment pie (FinBERT) + Public sentiment pie (HackerNews/VADER) + weekly trend line + per-source bar |
| 6. Strategic Recommendations | Priority · risk level · horizon · rationale · expected impact · **validation verdict badge** (✅ approved / ⚠️ needs revision / ❌ rejected) · supporting evidence |
| 7. CEO Briefing | What happened / Why it matters / What should management do next |
| Ask the Agent | Live RAG Q&A — hybrid search + Qwen3 answers with [Doc N] citations |

---

## 11. Installation & Running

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

# 4. Pull the LLM (one-time download, ~5 GB)
ollama pull qwen3:8b
# Ollama auto-starts on Mac after install. If not running: ollama serve

# 5. Configure environment
cp .env.example .env
# Edit .env — set:
#   OLLAMA_MODEL=qwen3:8b
#   NEWSAPI_KEY=your_free_key_from_newsapi.org

# 6. Run pipeline (~8-10 min)
python run_pipeline.py

# 7. Launch dashboard
python -m streamlit run dashboard.py
# Opens at http://localhost:8501
```

### Re-running
ChromaDB deduplicates on document ID — re-runs only embed new documents. Run daily for fresh intelligence.

### Live refresh from dashboard
Click **🚀 Refresh Now** in the sidebar. Streams live pipeline progress and auto-reloads when done.

---

## 12. Project Structure

```
bmw_agent/
├── config/
│   └── config.yaml              # All settings — sources, model, retrieval params
├── src/
│   ├── __init__.py
│   ├── utils.py                 # Config loader, SHA-256 hashing, text cleaning
│   ├── collectors.py            # 6 collectors + two-stage deduplication
│   ├── indexer.py               # ChromaDB (dense) + BM25 (sparse) + RRF hybrid search
│   ├── sentiment.py             # FinBERT (news) + VADER (HackerNews)
│   ├── llm_client.py            # Ollama wrapper + /no_think + robust JSON extraction
│   └── autonomous_agent.py      # Full agent: research + recommendations + validation + briefing
├── data/
│   ├── raw/                     # documents.jsonl — all collected documents
│   ├── processed/               # intelligence_report.json + sentiment.json + agent_log.json
│   └── chroma/                  # ChromaDB vector store + BM25 pickle
├── run_pipeline.py              # 5-step end-to-end orchestration
├── dashboard.py                 # Streamlit dashboard (7 sections + Agent Trace + RAG Q&A)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 13. Requirements Coverage

| Requirement | Status | Implementation |
|---|---|---|
| ≥3 independent public sources | ✅ **6 sources** | PressClub, RSS, Wikipedia, Yahoo Finance, NewsAPI, HackerNews |
| ≥100 collected documents | ✅ **150–245 per run** | All 6 collectors combined |
| Knowledge repository with efficient retrieval | ✅ | ChromaDB HNSW + BM25Okapi + RRF fusion |
| Clean / dedup / embed / index | ✅ | utils.py + collectors.py + indexer.py |
| **Planning before execution** | ✅ | `_plan()` called before every tool — Qwen3 decides tool + query from memory state |
| **Autonomous decision-making** | ✅ | Agent chooses tools dynamically; rejects early conclude if evidence insufficient |
| **Tool usage beyond LLM** | ✅ | `search` uses ChromaDB + BM25 (non-LLM); `summarise` uses LLM as compression tool |
| **Retrieval and use of evidence** | ✅ | `_attach_evidence()` links every finding to real indexed documents with clickable URLs |
| **Analysis of risks, opportunities, trends** | ✅ | `_tool_search()` extracts all 3 categories; minimum thresholds enforced |
| **Validation of recommendations** | ✅ | Phase 3 `_validate_recommendations()` — second LLM reviews each rec before CEO sees it |
| **Goal → Plan → Retrieve → Analyze → Decide → Recommend → Validate** | ✅ | Complete 4-phase agent loop in autonomous_agent.py |
| Open-source LLM only | ✅ | Qwen3 8B via Ollama — no paid API |
| All 7 dashboard sections | ✅ | Sections 1–7 + Trend Monitor + Agent Reasoning Trace |
| README: arch + data flow + tech stack + design decisions + AI pipeline | ✅ | This document |

---

## 14. Limitations

- **Scrapers are fragile** — if PressClub HTML layout changes, RSS + Wikipedia + NewsAPI maintain 100+ docs
- **LLM non-determinism** — temperature=0.2 minimises variance but agent query choices differ slightly across runs
- **Confidence is heuristic** — scores are relative rankings, not calibrated probabilities
- **HackerNews = tech community** — proxy for public sentiment, not representative of all demographics
- **`/no_think` trades depth for speed** — removing it enables deeper reasoning at the cost of ~5x longer pipeline
- **No financial advice** — all outputs are educational NLP system results

---

## 15. License

Educational / coursework use only. Third-party content (press releases, news articles, Wikipedia) remains the property of its original publishers.

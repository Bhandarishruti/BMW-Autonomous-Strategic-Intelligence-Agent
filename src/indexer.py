"""Embedding generation, ChromaDB indexing, and BM25 sparse index.

1. Why ChromaDB? Persistent on disk, single-process, no server. Supports
   metadata filtering (source, date) which we need for the dashboard slices.

2. Why bge-small-en-v1.5? 384 dims, MTEB top performer in its size class,
   CPU-friendly. Bigger models add latency without proportional retrieval gains
   on a ~500-doc corpus.

3. Why also BM25? Dense embeddings can blur exact product names ("i7" vs
   "i4") and tickers. BM25 is exact-match. Combining both via Reciprocal Rank
   Fusion gives the best of both worlds.

4. Why chunk at the document level instead of splitting? Our documents are
   already short (press releases ~500-2000 words). At
   this size, document-level retrieval preserves context. Splitting helps
   when docs are large (books, papers).
"""
import pickle
from pathlib import Path
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import re


def _tokenize(text: str):
    """Simple lowercased word tokens for BM25. No stemming on purpose — we
    want 'BMW' to match 'BMW', not get folded to a stem that loses signal."""
    return re.findall(r"[a-z0-9]+", (text or "").lower())


class HybridIndex:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.chroma_path = cfg["storage"]["chroma_path"]
        self.collection_name = cfg["storage"]["collection_name"]
        self.embed_model_name = cfg["embeddings"]["model"]
        self.batch_size = cfg["embeddings"]["batch_size"]

        Path(self.chroma_path).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=self.chroma_path,
            settings=Settings(anonymized_telemetry=False),
        )
        self.embed_model = SentenceTransformer(self.embed_model_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},  # cosine matches bge's training
        )
        self.bm25_path = Path(self.chroma_path) / "bm25.pkl"
        self.bm25 = None
        self.bm25_doc_ids = []
        self.bm25_corpus = []

    def index_documents(self, docs: list):
        if not docs:
            print("[index] no docs to index")
            return

        # Filter out docs already in the collection by ID
        existing = set(self.collection.get()["ids"])
        new_docs = [d for d in docs if d["id"] not in existing]
        print(f"[index] {len(new_docs)} new docs (skipping {len(docs) - len(new_docs)} existing)")

        if new_docs:
            texts = [self._doc_for_embedding(d) for d in new_docs]
            embeddings = self.embed_model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
            ).tolist()
            self.collection.add(
                ids=[d["id"] for d in new_docs],
                embeddings=embeddings,
                documents=texts,
                metadatas=[{
                    "source": d["source"],
                    "source_detail": d["source_detail"],
                    "title": d["title"][:200],
                    "url": d["url"],
                    "published": d["published"],
                    "collected_at": d["collected_at"],
                } for d in new_docs],
            )

        # Rebuild BM25 over the full collection (fast for our size)
        self._rebuild_bm25()

    def _doc_for_embedding(self, d: dict) -> str:
        # Prepend title so embeddings capture it strongly; bge handles this well
        return (d.get("title", "") + ". " + d.get("text", "")).strip()

    def _rebuild_bm25(self):
        all_data = self.collection.get()
        self.bm25_doc_ids = all_data["ids"]
        self.bm25_corpus = [_tokenize(doc) for doc in all_data["documents"]]
        if self.bm25_corpus:
            self.bm25 = BM25Okapi(self.bm25_corpus)
            with open(self.bm25_path, "wb") as f:
                pickle.dump({
                    "ids": self.bm25_doc_ids,
                    "corpus": self.bm25_corpus,
                }, f)
        print(f"[index] BM25 rebuilt over {len(self.bm25_doc_ids)} docs")

    def _load_bm25(self):
        if self.bm25 is not None:
            return
        if self.bm25_path.exists():
            with open(self.bm25_path, "rb") as f:
                data = pickle.load(f)
            self.bm25_doc_ids = data["ids"]
            self.bm25_corpus = data["corpus"]
            self.bm25 = BM25Okapi(self.bm25_corpus)
        else:
            self._rebuild_bm25()

    def search(self, query: str, top_k: int = None, source_filter: str = None) -> list:
        """Hybrid search with Reciprocal Rank Fusion.

        RRF formula: score(d) = sum over rankers of 1 / (k + rank(d))
        It's parameter-light (only k) and doesn't require score calibration
        between BM25 (unbounded) and cosine (bounded) — a clean choice that's
        easy to defend.
        """
        cfg = self.cfg["retrieval"]
        top_k = top_k or cfg["top_k_final"]
        k_dense = cfg["top_k_dense"]
        k_bm25 = cfg["top_k_bm25"]
        rrf_k = cfg["rrf_k"]

        self._load_bm25()

        # Dense retrieval
        q_emb = self.embed_model.encode([query], normalize_embeddings=True).tolist()
        where = {"source": source_filter} if source_filter else None
        dense_res = self.collection.query(
            query_embeddings=q_emb,
            n_results=min(k_dense, max(self.collection.count(), 1)),
            where=where,
        )
        dense_ids = dense_res["ids"][0] if dense_res["ids"] else []

        # BM25 retrieval
        bm25_ids = []
        if self.bm25 and self.bm25_corpus:
            scores = self.bm25.get_scores(_tokenize(query))
            ranked = sorted(zip(self.bm25_doc_ids, scores), key=lambda x: -x[1])
            bm25_ids = [doc_id for doc_id, _ in ranked[:k_bm25]]

        # RRF fusion
        rrf_scores = {}
        for rank, doc_id in enumerate(dense_ids):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (rrf_k + rank)
        for rank, doc_id in enumerate(bm25_ids):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (rrf_k + rank)

        fused = sorted(rrf_scores.items(), key=lambda x: -x[1])[:top_k]
        final_ids = [doc_id for doc_id, _ in fused]

        if not final_ids:
            return []
        result = self.collection.get(ids=final_ids)
        out = []
        for i, doc_id in enumerate(result["ids"]):
            md = result["metadatas"][i]
            out.append({
                "id": doc_id,
                "text": result["documents"][i],
                "score": rrf_scores.get(doc_id, 0),
                **md,
            })
        out.sort(key=lambda x: -x["score"])
        return out

    def count(self) -> int:
        return self.collection.count()

    def all_documents(self) -> list:
        data = self.collection.get()
        out = []
        for i, doc_id in enumerate(data["ids"]):
            md = data["metadatas"][i]
            out.append({
                "id": doc_id,
                "text": data["documents"][i],
                **md,
            })
        return out

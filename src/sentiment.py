"""Sentiment analysis. Two models because they're trained for different domains.

FinBERT: BERT fine-tuned on financial text. Best for news, press releases,
financial coverage. ProsusAI/finbert outputs positive/neutral/negative.

VADER: rule-based, handles informal writing, slang, abbreviations.
Best for community/social text like HackerNews.

Why not use the LLM? At ~200 docs, calling Qwen for each is slow and the LLM's
sentiment outputs are inconsistent across runs. Dedicated sentiment models are
faster, more reproducible, and easier to defend ("right tool for the job").
"""
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np


class SentimentAnalyzer:
    def __init__(self):
        self.vader = SentimentIntensityAnalyzer()
        self._finbert_tok = None
        self._finbert_model = None

    def _load_finbert(self):
        if self._finbert_model is None:
            self._finbert_tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
            self._finbert_model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
            self._finbert_model.eval()

    def score_vader(self, text: str) -> dict:
        """Returns compound score in [-1, 1] and label."""
        s = self.vader.polarity_scores(text or "")
        label = "positive" if s["compound"] >= 0.05 else "negative" if s["compound"] <= -0.05 else "neutral"
        return {"score": s["compound"], "label": label}

    def score_finbert(self, text: str) -> dict:
        self._load_finbert()
        inputs = self._finbert_tok(
            text or "", return_tensors="pt", truncation=True, max_length=512
        )
        with torch.no_grad():
            logits = self._finbert_model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).numpy()[0]
        # FinBERT label order: positive, negative, neutral
        labels = ["positive", "negative", "neutral"]
        idx = int(np.argmax(probs))
        signed = float(probs[0] - probs[1])
        return {"score": signed, "label": labels[idx], "probs": probs.tolist()}

    def score_document(self, doc: dict) -> dict:
        """Pick the right model per source.

        HackerNews → VADER: informal tech community writing, sarcasm,
        abbreviations. VADER's rule-based approach handles this better than
        FinBERT which is trained on formal financial prose.

        Everything else → FinBERT: news, press releases, financial coverage
        all use formal language where FinBERT's domain training shines.
        """
        text = (doc.get("title", "") + ". " + doc.get("text", ""))[:2000]
        if doc.get("source") == "hackernews":
            return {"engine": "vader", **self.score_vader(text)}
        else:
            return {"engine": "finbert", **self.score_finbert(text)}

    def score_corpus(self, docs: list) -> list:
        out = []
        for d in docs:
            try:
                s = self.score_document(d)
            except Exception as e:
                s = {"engine": "error", "score": 0.0, "label": "neutral"}
            out.append({
                "id": d["id"],
                "source": d.get("source"),
                "published": d.get("published"),
                "collected_at": d.get("collected_at"),
                "title": d.get("title", "")[:200],
                **s,
            })
        return out

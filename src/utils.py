"""Shared utilities: config loading, deduplication hashing, text cleaning."""
import hashlib
import json
import re
from pathlib import Path
from datetime import datetime
import yaml


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def doc_hash(text: str) -> str:
    """Stable ID for deduplication. Strip whitespace + lowercase before hashing
    so trivial reformatting doesn't create false uniques."""
    norm = re.sub(r"\s+", " ", text or "").strip().lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def clean_text(text: str) -> str:
    """Remove boilerplate and normalize whitespace. Conservative — we don't
    want to strip actual content."""
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)              # stray HTML
    text = re.sub(r"http\S+", " ", text)              # URLs
    text = re.sub(r"\S+@\S+", " ", text)              # emails
    text = re.sub(r"\s+", " ", text)                  # whitespace
    return text.strip()


def save_jsonl(records, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path):
    if not Path(path).exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def iso_now() -> str:
    return datetime.utcnow().isoformat() + "Z"

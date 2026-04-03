from __future__ import annotations

from dataclasses import dataclass
import random
import re
from typing import Dict, List

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
  text: str
  source: str
  api_name: str


class MiniRAGEngine:
  def __init__(self) -> None:
    self._chunks: List[Chunk] = []
    self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    self._matrix = None
    self._has_model = False
    self._rf = RandomForestClassifier(
      n_estimators=120,
      max_depth=14,
      min_samples_leaf=2,
      random_state=42,
      n_jobs=-1,
    )
    self._rf_trained = False
    self._rf_train_samples = 0

  @staticmethod
  def chunk_text(text: str, size: int = 700, overlap: int = 120) -> List[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
      return []
    out: List[str] = []
    i = 0
    while i < len(clean):
      out.append(clean[i : i + size])
      i += max(1, size - overlap)
    return out

  def add_document(self, content: str, source: str, api_name: str) -> int:
    parts = self.chunk_text(content)
    for part in parts:
      self._chunks.append(Chunk(text=part, source=source, api_name=api_name))
    self._rebuild_index()
    return len(parts)

  def _rebuild_index(self) -> None:
    if not self._chunks:
      self._matrix = None
      self._has_model = False
      self._rf_trained = False
      self._rf_train_samples = 0
      return
    corpus = [c.text for c in self._chunks]
    self._matrix = self._vectorizer.fit_transform(corpus)
    self._has_model = True
    self._train_random_forest()

  def _query_from_chunk(self, text: str) -> str:
    # Weak-supervision query: short phrase from the chunk.
    words = re.findall(r"[A-Za-z0-9_]+", text)
    if not words:
      return "api documentation"
    return " ".join(words[: min(14, len(words))])

  def _pair_features(self, query: str, chunk_text: str) -> List[float]:
    q_words = set(re.findall(r"[A-Za-z0-9_]+", query.lower()))
    c_words = set(re.findall(r"[A-Za-z0-9_]+", chunk_text.lower()))
    overlap = len(q_words & c_words)
    union = max(1, len(q_words | c_words))
    jaccard = overlap / union

    qv = self._vectorizer.transform([query])
    cv = self._vectorizer.transform([chunk_text])
    cos = float(cosine_similarity(qv, cv)[0][0])

    q_len = max(1, len(query))
    c_len = max(1, len(chunk_text))
    len_ratio = min(q_len, c_len) / max(q_len, c_len)

    return [cos, jaccard, float(overlap), len_ratio]

  def _train_random_forest(self) -> None:
    n = len(self._chunks)
    if n < 2:
      self._rf_trained = False
      self._rf_train_samples = 0
      return

    rng = random.Random(42)
    x_train: List[List[float]] = []
    y_train: List[int] = []

    for i, chunk in enumerate(self._chunks):
      query = self._query_from_chunk(chunk.text)
      x_train.append(self._pair_features(query, chunk.text))
      y_train.append(1)

      neg_candidates = [j for j in range(n) if j != i]
      if not neg_candidates:
        continue
      neg_idx = rng.choice(neg_candidates)
      x_train.append(self._pair_features(query, self._chunks[neg_idx].text))
      y_train.append(0)

    classes = set(y_train)
    if len(classes) < 2:
      self._rf_trained = False
      self._rf_train_samples = len(y_train)
      return

    self._rf.fit(x_train, y_train)
    self._rf_trained = True
    self._rf_train_samples = len(y_train)

  def search(self, query: str, api_name: str, top_k: int = 4) -> List[Dict[str, str]]:
    if not self._has_model or self._matrix is None:
      return []

    filtered_idx = [i for i, c in enumerate(self._chunks) if c.api_name == api_name]
    if not filtered_idx:
      filtered_idx = list(range(len(self._chunks)))

    qv = self._vectorizer.transform([query])
    sims = cosine_similarity(qv, self._matrix[filtered_idx]).ravel()

    ranked_pairs = []
    for idx, base_sim in zip(filtered_idx, sims):
      score = float(base_sim)
      if self._rf_trained:
        feat = self._pair_features(query, self._chunks[idx].text)
        rf_prob = float(self._rf.predict_proba([feat])[0][1])
        # Blend lexical cosine score with RF relevance probability.
        score = 0.55 * float(base_sim) + 0.45 * rf_prob
      ranked_pairs.append((idx, score))

    ranked_sorted = sorted(ranked_pairs, key=lambda x: x[1], reverse=True)
    ranked = []
    seen_signatures = set()
    for idx, score in ranked_sorted:
      sig = self._text_signature(self._chunks[idx].text)
      if sig in seen_signatures:
        continue
      seen_signatures.add(sig)
      ranked.append((idx, score))
      if len(ranked) >= top_k:
        break

    results: List[Dict[str, str]] = []
    for idx, score in ranked:
      c = self._chunks[idx]
      results.append({"text": c.text, "source": c.source, "score": f"{score:.3f}"})
    return results

  def answer(self, query: str, api_name: str, language: str, response_format: str) -> str:
    hits = self.search(query=query, api_name=api_name, top_k=3)
    if not hits:
      return (
        "I do not have indexed documentation yet for this API.\n"
        "Upload docs first, then ask again."
      )

    best_score = float(hits[0]["score"])
    if best_score < 0.06:
      return (
        "I could not find a confident answer for this question in indexed documentation.\n"
        "Try rephrasing your question or upload more specific docs for this API."
      )

    evidence = self._extract_evidence(query=query, hits=hits, max_points=3)
    context = "\n".join([f"- {point}" for point in evidence]) if evidence else "- No specific lines matched strongly."

    code = self._code_stub(language, query, api_name)
    if response_format == "Code Only":
      return code
    if response_format == "Explanation Only":
      return f"Most relevant points from docs:\n{context}"

    return (
      f"Answer based on indexed {api_name} docs:\n\n"
      f"{context}\n\n"
      f"Example in {language}:\n{code}"
    )

  @staticmethod
  def _text_signature(text: str) -> str:
    # Deduplicate highly overlapping chunks by first stable content tokens.
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    return " ".join(tokens[:30])

  @staticmethod
  def _sentence_split(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p and len(p.strip()) >= 25]

  def _extract_evidence(self, query: str, hits: List[Dict[str, str]], max_points: int = 3) -> List[str]:
    q_tokens = set(re.findall(r"[a-z0-9_]+", query.lower()))
    scored: List[tuple[float, str, str]] = []

    for h in hits:
      sentences = self._sentence_split(h["text"])
      src = h["source"]
      for s in sentences:
        s_tokens = set(re.findall(r"[a-z0-9_]+", s.lower()))
        if not s_tokens:
          continue
        overlap = len(q_tokens & s_tokens)
        jaccard = overlap / max(1, len(q_tokens | s_tokens))
        length_penalty = max(0.6, min(1.0, 180 / max(60, len(s))))
        score = (1.8 * overlap + 4.0 * jaccard) * length_penalty
        if score > 0:
          scored.append((score, s, src))

    scored.sort(key=lambda x: x[0], reverse=True)
    out: List[str] = []
    used = set()
    for _, sentence, src in scored:
      sig = self._text_signature(sentence)
      if sig in used:
        continue
      used.add(sig)
      out.append(f"{sentence} (source: {src})")
      if len(out) >= max_points:
        break

    return out

  @staticmethod
  def _code_stub(language: str, query: str, api_name: str) -> str:
    lang = language.lower()
    prompt = query.replace('"', "'")
    if lang in {"javascript", "typescript"}:
      return (
        f"```{lang}\n"
        f"// {api_name} example for: {prompt}\n"
        "async function run() {\n"
        "  try {\n"
        "    // TODO: add SDK call here\n"
        "    console.log('Request sent');\n"
        "  } catch (err) {\n"
        "    console.error(err);\n"
        "  }\n"
        "}\n"
        "run();\n"
        "```"
      )
    return (
      "```python\n"
      f"# {api_name} example for: {prompt}\n"
      "def run():\n"
      "    try:\n"
      "        # TODO: add SDK call here\n"
      "        print('Request sent')\n"
      "    except Exception as exc:\n"
      "        print(exc)\n\n"
      "run()\n"
      "```"
    )

  def stats(self) -> Dict[str, int]:
    return {
      "chunks": len(self._chunks),
      "rf_trained": int(self._rf_trained),
      "rf_train_samples": self._rf_train_samples,
    }

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import sqrt


EmbeddingFunction = Callable[[str], Sequence[float]]
GenerateFunction = Callable[[str], str]


@dataclass(frozen=True)
class CacheResult:
    answer: str
    source: str
    similarity: float | None = None


@dataclass(frozen=True)
class _CacheEntry:
    prompt: str
    model: str
    answer: str
    embedding: tuple[float, ...]


class ModelResponseCache:
    def __init__(
        self,
        embed: EmbeddingFunction,
        similarity_threshold: float = 0.88,
    ) -> None:
        if not 0 <= similarity_threshold <= 1:
            raise ValueError("similarity_threshold must be between 0 and 1")
        self.embed = embed
        self.similarity_threshold = similarity_threshold
        self._exact: dict[tuple[str, str], _CacheEntry] = {}
        self._entries: list[_CacheEntry] = []
        self._stats = {"exact_hits": 0, "semantic_hits": 0, "misses": 0}

    def get_or_generate(
        self,
        prompt: str,
        model: str,
        generate: GenerateFunction,
        use_semantic: bool = True,
    ) -> CacheResult:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")

        exact_entry = self._exact.get((model, prompt))
        if exact_entry is not None:
            self._stats["exact_hits"] += 1
            return CacheResult(exact_entry.answer, "exact")

        query_embedding: tuple[float, ...] | None = None
        best_entry: _CacheEntry | None = None
        best_similarity: float | None = None

        if use_semantic and self._entries:
            query_embedding = tuple(float(value) for value in self.embed(prompt))
            for entry in self._entries:
                if entry.model != model:
                    continue
                similarity = self._cosine_similarity(query_embedding, entry.embedding)
                if best_similarity is None or similarity > best_similarity:
                    best_entry = entry
                    best_similarity = similarity

            if best_entry is not None and best_similarity is not None:
                if best_similarity >= self.similarity_threshold:
                    self._stats["semantic_hits"] += 1
                    return CacheResult(best_entry.answer, "semantic", best_similarity)

        answer = generate(prompt)
        if query_embedding is None:
            query_embedding = tuple(float(value) for value in self.embed(prompt))

        entry = _CacheEntry(prompt, model, answer, query_embedding)
        self._exact[(model, prompt)] = entry
        self._entries.append(entry)
        self._stats["misses"] += 1
        return CacheResult(answer, "miss", best_similarity)

    @property
    def stats(self) -> dict[str, int]:
        return self._stats.copy()

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._exact.clear()
        self._entries.clear()
        for key in self._stats:
            self._stats[key] = 0

    @staticmethod
    def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
        if len(left) != len(right):
            raise ValueError("Embedding vectors must have the same dimensions")
        left_norm = sqrt(sum(value * value for value in left))
        right_norm = sqrt(sum(value * value for value in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        dot_product = sum(a * b for a, b in zip(left, right, strict=True))
        return dot_product / (left_norm * right_norm)

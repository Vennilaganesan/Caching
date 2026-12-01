import unittest

from cache_engine import ModelResponseCache


class ModelResponseCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vectors = {
            "What is caching?": (1.0, 0.0),
            "Explain caching": (0.99, 0.01),
            "What is a database?": (0.0, 1.0),
            "What is caching? ": (1.0, 0.0),
        }
        self.embed_calls = 0

        def embed(prompt: str) -> tuple[float, ...]:
            self.embed_calls += 1
            return self.vectors[prompt]

        self.cache = ModelResponseCache(embed, similarity_threshold=0.9)
        self.generate_calls = 0

    def generate(self, prompt: str) -> str:
        self.generate_calls += 1
        return f"answer to {prompt}"

    def test_exact_hit_skips_embedding_and_generation(self) -> None:
        original = self.cache.get_or_generate(
            "What is caching?", "gemini-test", self.generate
        )
        repeated = self.cache.get_or_generate(
            "What is caching?", "gemini-test", self.generate
        )

        self.assertEqual(original.source, "miss")
        self.assertEqual(repeated.source, "exact")
        self.assertEqual(self.generate_calls, 1)
        self.assertEqual(self.embed_calls, 1)

    def test_semantically_similar_prompt_reuses_answer(self) -> None:
        self.cache.get_or_generate("What is caching?", "gemini-test", self.generate)
        result = self.cache.get_or_generate(
            "Explain caching", "gemini-test", self.generate
        )

        self.assertEqual(result.source, "semantic")
        self.assertEqual(result.answer, "answer to What is caching?")
        self.assertGreaterEqual(result.similarity or 0, 0.9)
        self.assertEqual(self.generate_calls, 1)

    def test_low_similarity_and_different_models_generate_new_answers(self) -> None:
        self.cache.get_or_generate("What is caching?", "gemini-test", self.generate)
        unrelated = self.cache.get_or_generate(
            "What is a database?", "gemini-test", self.generate
        )
        other_model = self.cache.get_or_generate(
            "What is caching?", "another-model", self.generate
        )

        self.assertEqual(unrelated.source, "miss")
        self.assertEqual(other_model.source, "miss")
        self.assertEqual(self.generate_calls, 3)

    def test_disabling_semantic_cache_still_checks_exact_matches(self) -> None:
        self.cache.get_or_generate("What is caching?", "gemini-test", self.generate)
        result = self.cache.get_or_generate(
            "Explain caching",
            "gemini-test",
            self.generate,
            use_semantic=False,
        )

        self.assertEqual(result.source, "miss")
        self.assertEqual(self.generate_calls, 2)

    def test_clear_removes_entries_and_resets_counters(self) -> None:
        self.cache.get_or_generate("What is caching?", "gemini-test", self.generate)
        self.cache.get_or_generate("What is caching?", "gemini-test", self.generate)

        self.cache.clear()

        self.assertEqual(self.cache.entry_count, 0)
        self.assertEqual(
            self.cache.stats,
            {"exact_hits": 0, "semantic_hits": 0, "misses": 0},
        )


if __name__ == "__main__":
    unittest.main()

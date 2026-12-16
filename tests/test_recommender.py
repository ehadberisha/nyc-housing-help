import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from recommender import DEFAULT_DATA, ROOT, HousingRecommender, load_resources
from evaluate import evaluate


class RecommenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = load_resources()
        cls.model = HousingRecommender(cls.resources)

    def test_collection_has_20_distinct_resources(self):
        self.assertEqual(len(self.resources), 20)
        self.assertEqual(len({r.official_url for r in self.resources}), 20)

    def test_empty_query_is_not_ranked(self):
        result = self.model.recommend("   ")
        self.assertEqual(result.status, "empty")
        self.assertEqual(result.matches, ())

    def test_unknown_words_do_not_generate_random_results(self):
        result = self.model.recommend("quasar zyxwvut")
        self.assertEqual(result.status, "no_match")
        self.assertEqual(result.matches, ())

    def test_unrelated_query_is_rejected(self):
        self.assertEqual(self.model.recommend("pizza lasagna tiramisu").matches, ())

    def test_unrelated_query_with_generic_housing_words(self):
        self.assertFalse(self.model.recommend("I need pizza delivery in my apartment").matches)

    def test_generic_description_asks_for_more_detail(self):
        self.assertFalse(self.model.recommend("my apartment needs help").matches)

    def test_punctuation_only_is_rejected(self):
        self.assertFalse(self.model.recommend("!!! ... ???").matches)

    def test_result_limit_and_order(self):
        matches = self.model.recommend("mold pests water leaks", top_k=3).matches
        self.assertTrue(0 < len(matches) <= 3)
        scores = [m.score for m in matches]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(score >= self.model.min_score for score in scores))

    def test_single_result_limit(self):
        self.assertEqual(len(self.model.recommend("heat", top_k=1).matches), 1)

    def test_similarity_is_really_cosine(self):
        query = "water leak"
        vector = self.model.vectorizer.transform([query])
        expected = cosine_similarity(vector, self.model.resource_matrix).ravel()
        match = self.model.recommend(query).matches[0]
        index = next(i for i, r in enumerate(self.resources) if r.resource_id == match.resource.resource_id)
        self.assertAlmostEqual(match.score, expected[index], places=12)

    def test_queries_do_not_modify_fitted_vocabulary(self):
        before = self.model.vectorizer.vocabulary_.copy()
        self.model.recommend("brandnewwordxyz toilet")
        self.assertEqual(before, self.model.vectorizer.vocabulary_)
        self.assertNotIn("brandnewwordxyz", self.model.vectorizer.vocabulary_)

    def test_deterministic(self):
        self.assertEqual(self.model.recommend("mold"), self.model.recommend("mold"))

    def test_explanations_use_shared_terms(self):
        query = "radiator cold"
        q_terms = set(self.model.vectorizer.build_analyzer()(query))
        for match in self.model.recommend(query).matches:
            self.assertTrue(set(match.matched_terms).issubset(q_terms))

    def test_invalid_input_type(self):
        with self.assertRaises(TypeError):
            self.model.recommend(None)

    def test_long_input(self):
        with self.assertRaises(ValueError):
            self.model.recommend("x" * 2001)

    def test_invalid_top_k(self):
        for value in (0, -1, 21, 2.5, True):
            with self.assertRaises(ValueError):
                self.model.recommend("heat", top_k=value)

    def test_bad_csv_schema_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'bad.csv'
            path.write_text('title\nhello\n')
            with self.assertRaises(ValueError):
                load_resources(path)

    def test_nonofficial_url_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'bad.csv'
            text = DEFAULT_DATA.read_text().replace('https://portal.311.nyc.gov', 'https://evil.example', 1)
            path.write_text(text)
            with self.assertRaises(ValueError):
                load_resources(path)

    def test_duplicate_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'bad.csv'
            path.write_text(DEFAULT_DATA.read_text().replace('R02,', 'R01,', 1))
            with self.assertRaises(ValueError):
                load_resources(path)

    def test_synthetic_evaluation_has_separate_15_rows(self):
        metrics, rows = evaluate(self.model)
        self.assertEqual(metrics['query_count'], 15)
        self.assertEqual(len(rows), 15)
        self.assertLessEqual(metrics['hit_at_1'], metrics['hit_at_3'])
        self.assertIn('not independent', metrics['evaluation_type'])

    def test_test_queries_are_not_copied_into_corpus(self):
        with (ROOT / 'data/test_queries.csv').open() as f:
            queries = list(csv.DictReader(f))
        corpus = ' '.join(r.searchable_text for r in self.resources).lower()
        for row in queries:
            self.assertNotIn(row['query'].lower(), corpus)

    def test_resource_vectors_are_normalized(self):
        norms = np.sqrt(self.model.resource_matrix.multiply(self.model.resource_matrix).sum(axis=1))
        self.assertTrue(np.allclose(norms, 1))

    def test_manifest_matches_collection(self):
        manifest = json.loads((ROOT / 'data/source_manifest.json').read_text())
        self.assertEqual(manifest['collection_sha256'], hashlib.sha256(DEFAULT_DATA.read_bytes()).hexdigest())


if __name__ == '__main__':
    unittest.main()

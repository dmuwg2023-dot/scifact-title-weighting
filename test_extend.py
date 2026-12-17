"""Offline checks of the exploratory field model, weighting and ranking."""
import math
import unittest
import numpy as np

from extend import BM25F, fuse, rank10


class TestExtendedRetrieval(unittest.TestCase):
    def test_shared_term_counts_once_before_saturation(self):
        docs = {"b": ("wind wind", "wind sea sea"),
                "a": ("sea", "wave")}
        model = BM25F(docs)
        # Mean lengths 1.5 and 2.0. With N=2 and df=1, IDF=ln(2).
        for w, row in zip([1, 3], model.search("Wind wind", [1, 3])):
            f = w * 2 / (0.25 + 0.75 * 2 / 1.5) + 1 / (0.25 + 0.75 * 3 / 2)
            expected = math.log(2) * 2.2 * f / (1.2 + f)
            np.testing.assert_allclose(row, [0.0, expected], rtol=1e-14)

    def test_document_frequency_is_union_across_fields(self):
        docs = {"a": ("red", "blue"), "b": ("blue", "red"), "c": ("red", "red")}
        model = BM25F(docs)
        expected = [math.log1p(0.5 / 3.5) * 2.2 * f / (1.2 + f) for f in (2, 1, 3)]
        np.testing.assert_allclose(model.search("red", [2])[0], expected, rtol=1e-14)

    def test_empty_fields_and_unmatched_queries(self):
        model = BM25F({"a": ("", "wave"), "b": ("", "wind")})
        self.assertEqual(rank10(model.ids, model.search("wave", [1])[0]), ["a"])
        self.assertEqual(rank10(model.ids, model.search("rain", [1])[0]), [])
        self.assertEqual(rank10([], np.array([])), [])

    def test_string_order_ties_and_short_lists(self):
        ids = sorted(str(i) for i in range(15))
        self.assertEqual(rank10(ids, np.ones(15)), ids[:10])
        self.assertEqual(rank10(ids, np.array([0., 0.2, 0.3] + [0.] * 12)), ["10", "1"])

    def test_fusion_includes_candidates_before_cutoff(self):
        title = {f"t{i}": 2 for i in range(10)}
        abstract = {f"a{i}": 2 for i in range(10)}
        title["both"] = abstract["both"] = 1.75
        ids, matrix = fuse(title, abstract, [.25, .5])
        self.assertEqual(rank10(ids, matrix[1])[0], "both")
        self.assertEqual(matrix[0, ids.index("t1")], 0.5)
        self.assertEqual(matrix[0, ids.index("a1")], 1.5)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for ranking, data loading and evaluation."""
import unittest
import io
from contextlib import redirect_stdout
import math
import tempfile
from pathlib import Path
from zipfile import ZipFile
from retrieval import metrics, read_beir, top10, BM25, evaluate


def fixture():
    # Handwritten examples for testing only. These are NOT SciFact documents.
    docs = {
        "D1": ("Rotor sail trials", "The study reports fuel savings during a voyage."),
        "D2": ("Ship maintenance", "The team inspected a rotor sail and repaired the deck."),
        "D3": ("Battery storage", "A large battery powers the ferry at low speed."),
        "D4": ("Heating systems", "The ferry uses waste heat from its engine."),
        "D5": ("Wave energy", "The prototype generates power from waves."),
    }
    return docs, {"Q1": "rotor sail", "Q2": "battery ferry", "Q3": "waste heat"}, {
        "Q1": {"D1", "D2"}, "Q2": {"D3"}, "Q3": {"D4"}}


class Checks(unittest.TestCase):
    def test_rank_two(self):
        n, r, m = metrics(["wrong", "yes"], {"yes"})
        self.assertAlmostEqual(n, 1 / math.log2(3))
        self.assertEqual((r, m), (1, 0.5))

    def test_partial_recall_and_cutoff(self):
        n, r, m = metrics([str(i) for i in range(11)], {"0", "10"})
        self.assertAlmostEqual(n, 1 / (1 + 1 / math.log2(3)))
        self.assertEqual((r, m), (0.5, 1))
        self.assertEqual(metrics([], {"yes"}), (0, 0, 0))

    def test_search(self):
        index = BM25({"b": "blue sky", "a": "blue sky", "c": "sea"})
        self.assertEqual(top10(index.search("BlUe")), ["a", "b"])
        self.assertEqual(top10(index.search("ship")), [])

    def test_beir_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.zip"
            with ZipFile(path, "w") as z:
                z.writestr("scifact/corpus.jsonl", '{"_id":"7","title":"Sample","text":"Sea"}')
                z.writestr("scifact/queries.jsonl", '{"_id":"1","text":"sea"}\n{"_id":"2","text":"ship"}')
                for split, query in (("train", 1), ("test", 2)):
                    z.writestr("scifact/qrels/" + split + ".tsv",
                               f"query-id\tcorpus-id\tscore\n{query}\t7\t1\n")
            self.assertEqual(read_beir(path, "train")[1], {"1": "sea"})
            self.assertEqual(read_beir(path, "test")[1], {"2": "ship"})

    def test_bm25_hand_calculation(self):
        idx = BM25({"a":"wind wind", "b":"calm sea"})
        val = math.log(2.0) * (2.0 * 2.2) / (2.0 + 1.2)
        self.assertAlmostEqual(idx.search("wind")["a"], val)
        self.assertAlmostEqual(idx.search("wind wind")["a"], val)

    def test_transitive_clustering(self):
        from analyze import clusters
        labels = {"a":{"1"}, "b":{"1","2"}, "c":{"2"}, "d":{"3"}}
        g = clusters(["a","b","c","d"], labels)
        self.assertEqual(g[0], g[2])
        self.assertNotEqual(g[2], g[3])

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            with redirect_stdout(io.StringIO()):
                scores = evaluate(fixture(), [0.5], Path(tmp))
            self.assertEqual(scores["concat"], [1, 1, 1])
            self.assertEqual(len(scores), 4)
            self.assertEqual(len((Path(tmp) / "per_query.csv").read_text(encoding="utf-8-sig").splitlines()), 13)


if __name__ == "__main__":
    unittest.main()

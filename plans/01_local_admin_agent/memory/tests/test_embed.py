import unittest

from memory.embed import EmbeddingClient, EmbeddingError
import json
from memory.tests.fake_embeddings import DIM, start_server, vector_for


class EmbedTests(unittest.TestCase):
    def fake_transport(self, url, data, timeout):
        body = json.loads(data)
        return json.dumps({"data": [{"index": i, "embedding": vector_for(t)} for i,t in enumerate(body["input"])]}).encode()

    def client_for(self, items):
        """Return a client whose transport replies with the supplied data list."""
        def transport(url, data, timeout):
            return json.dumps({"data": items}).encode()
        return EmbeddingClient("http://unused", "fake", max_retries=1, transport=transport)

    def test_vectors_are_returned_in_index_order(self):
        def transport(url, data, timeout):
            texts = json.loads(data)["input"]
            items = [
                {"index": i, "embedding": vector_for(text)}
                for i, text in enumerate(texts)
            ]
            items.reverse()
            return json.dumps({"data": items}).encode()

        result = EmbeddingClient(
            "http://unused", "fake", max_retries=1, transport=transport
        ).embed(["alpha", "beta", "gamma"])
        self.assertEqual(result, [vector_for(t) for t in ("alpha", "beta", "gamma")])

    def test_rejects_duplicate_missing_out_of_range_and_non_integer_indices(self):
        cases = {
            "duplicate": [
                {"index": 0, "embedding": [1.0]},
                {"index": 0, "embedding": [1.0]},
            ],
            "out-of-range": [
                {"index": 0, "embedding": [1.0]},
                {"index": 2, "embedding": [1.0]},
            ],
            "negative": [
                {"index": -1, "embedding": [1.0]},
                {"index": 1, "embedding": [1.0]},
            ],
            "missing": [
                {"index": 0, "embedding": [1.0]},
                {"embedding": [1.0]},
            ],
            "float-index": [
                {"index": 0.0, "embedding": [1.0]},
                {"index": 1, "embedding": [1.0]},
            ],
            "bool-index": [
                {"index": True, "embedding": [1.0]},
                {"index": 1, "embedding": [1.0]},
            ],
            "non-object": [[1.0], {"index": 1, "embedding": [1.0]}],
        }
        for name, items in cases.items():
            with self.subTest(case=name), self.assertRaises(EmbeddingError):
                self.client_for(items).embed(["one", "two"])

    def test_rejects_invalid_vectors(self):
        cases = {
            "empty": [[], [1.0]],
            "nan": [[float("nan")], [1.0]],
            "inf": [[float("inf")], [1.0]],
            "bool": [[True], [1.0]],
            "string": [["1.0"], [1.0]],
            "none": [[None], [1.0]],
            "inconsistent-width": [[1.0, 0.0], [1.0]],
            "not-a-list": ["x", [1.0]],
        }
        for name, embeddings in cases.items():
            items = [
                {"index": i, "embedding": embedding}
                for i, embedding in enumerate(embeddings)
            ]
            with self.subTest(case=name), self.assertRaises(EmbeddingError):
                self.client_for(items).embed(["one", "two"])

    def test_rejects_wrong_item_count(self):
        with self.assertRaises(EmbeddingError):
            self.client_for([{"index": 0, "embedding": [1.0]}]).embed(["one", "two"])

    def test_single_text(self):
        client = EmbeddingClient("http://unused", "fake", transport=self.fake_transport)
        result = client.embed("hello world")
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0]), DIM)
        self.assertEqual(result[0], vector_for("hello world"))

    def test_batches(self):
        client = EmbeddingClient("http://unused", "fake", batch_size=2, transport=self.fake_transport)
        texts = ["alpha", "beta", "gamma", "delta"]
        result = client.embed(texts)
        self.assertEqual(len(result), 4)
        for i, text in enumerate(texts):
            self.assertEqual(result[i], vector_for(text))

    def test_http_fake_server(self):
        try:
            server, url = start_server()
        except PermissionError:
            self.skipTest("local sockets unavailable")
        try:
            self.assertEqual(len(EmbeddingClient(url, "fake").embed(["hi"])), 1)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()

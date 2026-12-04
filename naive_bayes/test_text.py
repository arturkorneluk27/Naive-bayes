import unittest
import numpy as np

from text import (tokenize, build_vocabulary, bag_of_words, set_of_words, documents_to_matrix)


class TestTokenize(unittest.TestCase):

    def test_lowercase(self):
        self.assertEqual(tokenize("Hello WORLD"), ["hello", "world"])
    
    def test_punctuation(self):
        self.assertEqual(tokenize("Hello, world!!!"), ["hello", "world"])

    def test_short_words_removed(self):
        self.assertEqual(tokenize("I go to the park"), ["the", "park"])

    def test_empty_text(self):
        self.assertEqual(tokenize(""), [])

    def test_example(self):
        docs = [tokenize("Click HERE to win!"), tokenize("Win a free dog, click now")]
        self.assertEqual(docs, [["click", "here", "win"],
                                ["win", "free", "dog", "click", "now"]])


class TestBuildVocabulary(unittest.TestCase):

    def test_no_duplicates(self):
        docs = [["dog", "cat"], ["dog", "bird"]]
        self.assertEqual(build_vocabulary(docs), ["bird", "cat", "dog"])

    def test_sorted(self):
        vocab = build_vocabulary([["zebra", "apple", "mango"]])
        self.assertEqual(vocab, sorted(vocab))

    def test_empty(self):
        self.assertEqual(build_vocabulary([]), [])

    def test_max_words(self):
        docs = [["dog", "cat", "dog"], ["dog", "cat", "bird"]]
        self.assertEqual(build_vocabulary(docs, max_words=2), ["cat", "dog"])


class TestVectors(unittest.TestCase):

    def setUp(self):
        self.vocab = ["cat", "dog", "win"]

    def test_bag_of_words_counts(self):
        vec = bag_of_words(self.vocab, ["dog", "win", "dog"])
        np.testing.assert_array_equal(vec, [0, 2, 1])

    def test_set_of_words_binary(self):
        vec = set_of_words(self.vocab, ["dog", "win", "dog"])
        np.testing.assert_array_equal(vec, [0, 1, 1])

    def test_unknown_words_ignored(self):
        vec = bag_of_words(self.vocab, ["bird", "dog"])
        np.testing.assert_array_equal(vec, [0, 1, 0])

    def test_vector_length(self):
        vec = bag_of_words(self.vocab, [])
        self.assertEqual(len(vec), len(self.vocab))

    def test_matrix_shape(self):
        docs = [["cat"], ["dog", "dog"], []]
        X = documents_to_matrix(self.vocab, docs)
        self.assertEqual(X.shape, (3, 3))

    def test_matrix_values(self):
        docs = [["cat", "cat"], ["dog", "win"]]
        np.testing.assert_array_equal(documents_to_matrix(self.vocab, docs),
                                      [[2, 0, 0], [0, 1, 1]])
        np.testing.assert_array_equal(documents_to_matrix(self.vocab, docs, binary=True),
                                      [[1, 0, 0], [0, 1, 1]])


if __name__ == "__main__":
    unittest.main()
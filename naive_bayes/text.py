import re
import numpy as np

def tokenize(text):
    words = re.split(r"\W+", text)
    return [w.lower() for w in words if len(w) > 2]


def build_vocabulary(documents):
    vocab = set()
    for doc in documents:
        vocab.update(doc)
    return sorted(vocab)


def bag_of_words(vocab, document):
    index = {word: i for i, word in enumerate(vocab)}
    vector = np.zeros(len(vocab), dtype=int)
    for word in document:
        if word in index: 
            vector[index[word]] += 1
    return vector


def set_of_words(vocab, document):
    return (bag_of_words(vocab, document) > 0).astype(int)


def documents_to_matrix(vocab, documents, binary=False):
    if binary:
        rows = [set_of_words(vocab, doc) for doc in documents]
    else:
        rows = [bag_of_words(vocab, doc) for doc in documents]
    return np.array(rows).reshape(len(documents), len(vocab))
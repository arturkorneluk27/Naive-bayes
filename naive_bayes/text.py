import re
import numpy as np

def tokenize(text):
    words = re.split(r"\W+", text)
    return [w.lower() for w in words if len(w) > 2]


def build_vocabulary(documents, max_words=None):
    counts = {}
    for doc in documents:
        for word in doc:
            counts[word] = counts.get(word, 0) + 1

    words = sorted(counts)
    if max_words is not None:
        words = sorted(words, key=lambda w: counts[w], reverse=True)[:max_words]
        words = sorted(words)
    return words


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
    index = {word: i for i, word in enumerate(vocab)}
    X = np.zeros((len(documents), len(vocab)), dtype=np.int32)
    for row, doc in enumerate(documents):
        for word in doc:
            if word in index:
                X[row, index[word]] += 1
    if binary:
        X = (X > 0).astype(np.int32)
    return X
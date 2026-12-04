import time

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.datasets import fetch_20newsgroups
from sklearn.naive_bayes import MultinomialNB as SklearnNB

from bayes import MultinomialNB
from text import tokenize, build_vocabulary, documents_to_matrix


def load_data():
    train = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"))
    test = fetch_20newsgroups(subset="test", remove=("headers", "footers", "quotes"))
    return train, test


train, test = load_data()
print("dokumenty treningowe:", len(train.data))
print("dokumenty testowe:", len(test.data))

train_words = [tokenize(t) for t in train.data]
test_words = [tokenize(t) for t in test.data]

vocab = build_vocabulary(train_words, max_words=10000)
X_train = documents_to_matrix(vocab, train_words)
X_test = documents_to_matrix(vocab, test_words)

start = time.time()
our_model = MultinomialNB(alpha=1.0)
our_model.fit(X_train, train.target)
our_pred = our_model.predict(X_test)
our_time = time.time() - start

start = time.time()
sk_model = SklearnNB(alpha=1.0)
sk_model.fit(csr_matrix(X_train), train.target)
sk_pred = sk_model.predict(csr_matrix(X_test))
sk_time = time.time() - start

print()
print("dokladnosc nasz model:", np.mean(our_pred == test.target))
print("dokladnosc sklearn:   ", np.mean(sk_pred == test.target))
print("czas nasz model:", round(our_time, 2), "s")
print("czas sklearn:   ", round(sk_time, 2), "s")
print("zgodnosc predykcji:", np.mean(our_pred == sk_pred) * 100, "%")
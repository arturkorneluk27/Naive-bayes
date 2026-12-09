#Przygotwanie tekstu do analizy, tworzenie słownika i reprezentacji wektorowej dokumentów
import re
import numpy as np

def tokenize(text): #zmiana tekstu na słowa, usuwanie znaków interpunkcyjnych, konwersja do małych liter i usuwanie krótkich słów
    words = re.split(r"\W+", text) 
    return [w.lower() for w in words if len(w) > 2]


def build_vocabulary(documents, max_words=None): #tworzenie słownika na podstawie listy dokumentów, z możliwością ograniczenia liczby słów do max_words
    counts = {}
    for doc in documents:
        for word in doc:
            counts[word] = counts.get(word, 0) + 1 #liczenie wystąpień słów w dokumentach

    words = sorted(counts) 
    if max_words is not None: # ograniczenie liczby słów w słowniku do max_words
        words = sorted(words, key=lambda w: counts[w], reverse=True)[:max_words]
        words = sorted(words)
    return words


def bag_of_words(vocab, document): #tworzenie wektora typu bag-of-words na podstawie słownika i dokumentu, zliczanie wystąpień słów w dokumencie
    index = {word: i for i, word in enumerate(vocab)} 
    vector = np.zeros(len(vocab), dtype=int) 
    for word in document:
        if word in index: 
            vector[index[word]] += 1 #zliczanie wystąpień słów w dokumencie
    return vector


def set_of_words(vocab, document): #tworzenie wektora typu set-of-words na podstawie słownika i dokumentu, reprezentowanie obecności słów w dokumencie
    return (bag_of_words(vocab, document) > 0).astype(int)


def documents_to_matrix(vocab, documents, binary=False): #tworzenie macierzy dokumentów na podstawie słownika i listy dokumentów, z możliwością reprezentowania obecności słów w dokumencie
    index = {word: i for i, word in enumerate(vocab)} #tworzenie słownika z indeksami słów
    X = np.zeros((len(documents), len(vocab)), dtype=np.int32) 
    for row, doc in enumerate(documents): 
        for word in doc:
            if word in index:
                X[row, index[word]] += 1
    if binary: #
        X = (X > 0).astype(np.int32) 
    return X
import math
import re
from collections import Counter
from typing import Iterable

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?", re.IGNORECASE)

def tokenize(text: str) -> list[str]:
    words = [word.lower() for word in _TOKEN.findall(text)]
    return words + [words[i] + "__" + words[i + 1] for i in range(len(words) - 1)]

class TfidfVectorizer:
    def __init__(self, min_df: int = 1, max_features: int = 4000):
        if min_df < 1 or max_features < 1:
            raise ValueError("min_df and max_features must be positive")
        self.min_df, self.max_features = min_df, max_features
        self.vocabulary: dict[str, int] = {}
        self.idf: list[float] = []

    def fit(self, texts: Iterable[str]):
        documents = [tokenize(text) for text in texts]
        if not documents:
            raise ValueError("Cannot fit vectorizer on an empty collection")
        df = Counter()
        for tokens in documents:
            df.update(set(tokens))
        terms = [term for term, count in df.items() if count >= self.min_df]
        terms.sort(key=lambda term: (-df[term], term))
        terms = terms[:self.max_features]
        if not terms:
            raise ValueError("No usable word features were found in the training text")
        self.vocabulary = {term: index for index, term in enumerate(terms)}
        n_docs = len(documents)
        self.idf = [math.log((1 + n_docs) / (1 + df[term])) + 1.0 for term in terms]
        return self

    def transform_one(self, text: str) -> dict[int, float]:
        counts = Counter(tokenize(text))
        vector = {}
        for term, count in counts.items():
            index = self.vocabulary.get(term)
            if index is not None:
                vector[index] = (1.0 + math.log(count)) * self.idf[index]
        norm = math.sqrt(sum(value * value for value in vector.values()))
        return {i: v / norm for i, v in vector.items()} if norm else {}

    def transform(self, texts: Iterable[str]) -> list[dict[int, float]]:
        return [self.transform_one(text) for text in texts]

import re
from collections import Counter
from math import log


def terms(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def keyword_rank(question, chunks):
    query = set(terms(question))
    corpus = [Counter(terms(c["text"])) for c in chunks]
    average = sum(sum(c.values()) for c in corpus) / max(1, len(corpus))
    scores = []
    for chunk, counts in zip(chunks, corpus):
        score = 0.0
        for term in query:
            frequency = counts[term]
            present = sum(term in row for row in corpus)
            inverse = log(1 + (len(corpus) - present + 0.5) / (present + 0.5))
            denominator = frequency + 1.2 * (0.25 + 0.75 * sum(counts.values()) / max(1, average))
            score += inverse * frequency * 2.2 / denominator
        if score:
            scores.append((chunk["id"], score))
    return [identifier for identifier, _ in sorted(scores, key=lambda item: item[1], reverse=True)]


def fuse(dense, keyword, limit=12):
    scores = {}
    for ranking in (dense, keyword):
        for rank, identifier in enumerate(ranking, 1):
            scores[identifier] = scores.get(identifier, 0) + 1 / (60 + rank)
    return sorted(scores, key=scores.get, reverse=True)[:limit]

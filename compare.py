"""Compare word overlap and TF-IDF on two sets of synthetic housing searches."""
import csv

import pandas as pd

from evaluate import TEST_FILE
from recommender import HousingRecommender

# Acceptable page IDs and 12 new synthetic examples, separate from the midterm.
NEW_CASES = [
    ("R01|R02", "Who do I call if my apartment never gets above 60 degrees on a January afternoon?"),
    ("R03", "How do I get a slow but steady drip from my bathroom ceiling fixed?"),
    ("R04", "Why is the water barely trickling out of every faucet in my apartment?"),
    ("R05", "Can I make my landlord fix a bedroom outlet that stopped working when all the others are fine?"),
    ("R06", "My apartment door shuts but the deadbolt won't turn, so how do I get it fixed?"),
    ("R08|R09|R12", "What can I do about mold that keeps coming back on my damp bathroom wall?"),
    ("R08|R13", "How do I report roaches in my kitchen if the super just keeps giving me traps?"),
    ("R10|R11|R13", "Could the tiny dark spots along my mattress seams and the bites I wake up with be bedbugs?"),
    ("R14", "Who's responsible for the paint flaking off my living room walls?"),
    ("R15", "Is my landlord supposed to install a smoke detector if my apartment doesn't have one?"),
    ("R16", "Can I get window guards installed if my six-year-old lives with me and none of our windows have them?"),
    ("R17", "Who do I tell if my apartment door stays wide open when I let go instead of swinging shut?"),
]


def compare():
    with TEST_FILE.open(encoding="utf-8") as file:
        original = [(r["expected_resource_ids"], r["query"]) for r in csv.DictReader(file)]

    model = HousingRecommender.from_csv()
    analyze = model.vectorizer.build_analyzer()

    # Use the same text cleanup as the app, but count only distinct single words.
    def words(text):
        return {word for word in analyze(text) if " " not in word}

    index = [(r.resource_id, words(r.searchable_text)) for r in model.resources]

    def keyword_search(query):
        terms = words(query)
        counts = [(rid, len(terms & page)) for rid, page in index]
        counts.sort(key=lambda pair: pair[1], reverse=True)
        return [rid for rid, count in counts if count > 0][:3]

    results = []
    details = []
    for name, cases in [("Midterm", original), ("New", NEW_CASES)]:
        for cutoff in [None, 0.05, 0.10, 0.15]:
            label = "Keywords" if cutoff is None else f"TF-IDF {cutoff:.2f}"
            if cutoff is not None:
                ranker = HousingRecommender(model.resources, min_score=cutoff)
            first = top3 = empty = links = 0
            for expected, query in cases:
                if cutoff is None:
                    ids = keyword_search(query)
                else:
                    ids = [m.resource.resource_id for m in ranker.recommend(query).matches]
                correct = set(expected.split("|"))
                first += int(bool(correct.intersection(ids[:1])))
                top3 += int(bool(correct.intersection(ids)))
                empty += int(not ids)
                links += len(ids)
                details.append([name, label, query, expected, " | ".join(ids) or "No match"])
            results.append([name, label, len(cases), first, top3, empty, links])
    summary = pd.DataFrame(results, columns=[
        "Set", "Method", "Queries", "Hit@1", "Hit@3", "No result", "Links"
    ])
    rows = pd.DataFrame(details, columns=[
        "Set", "Method", "Query", "Expected", "Returned"
    ])
    return summary, rows


if __name__ == "__main__":
    summary, rows = compare()
    print(summary.to_string(index=False))

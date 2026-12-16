"""Check whether the expected resources appear in the first one or three results."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from recommender import ROOT, HousingRecommender

TEST_FILE = ROOT / "data" / "test_queries.csv"


def evaluate(model: HousingRecommender, test_file: Path = TEST_FILE) -> tuple[dict, list[dict]]:
    with Path(test_file).open(encoding="utf-8", newline="") as handle:
        queries = list(csv.DictReader(handle))
    if not queries:
        raise ValueError("No test examples found.")

    valid_ids = {resource.resource_id for resource in model.resources}
    rows = []
    for item in queries:
        expected = set(item["expected_resource_ids"].split("|"))
        if not expected.issubset(valid_ids):
            raise ValueError(f"Invalid expected IDs for {item['query_id']}")

        # Exercise the same search function as the website.
        result = model.recommend(item["query"])
        returned = [match.resource.resource_id for match in result.matches]
        hit_at_1 = bool(returned and returned[0] in expected)
        hit_at_3 = bool(set(returned[:3]) & expected)
        rows.append({
            **item,
            "returned_resource_ids": "|".join(returned),
            "returned_titles": " | ".join(match.resource.title for match in result.matches),
            "similarity_scores": "|".join(f"{match.score:.4f}" for match in result.matches),
            "hit_at_1": int(hit_at_1),
            "hit_at_3": int(hit_at_3),
            "abstained": int(not returned),
        })

    count = len(rows)
    hits_1 = sum(row["hit_at_1"] for row in rows)
    hits_3 = sum(row["hit_at_3"] for row in rows)
    metrics = {
        "evaluation_type": "Synthetic development examples; not independent validation",
        "query_count": count,
        "resource_count": len(model.resources),
        "hit_at_1_count": hits_1,
        "hit_at_3_count": hits_3,
        "hit_at_1": hits_1 / count,
        "hit_at_3": hits_3 / count,
        "abstained_count": sum(row["abstained"] for row in rows),
        "min_similarity": model.min_score,
    }
    return metrics, rows


def main() -> None:
    metrics, rows = evaluate(HousingRecommender.from_csv())
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (output / "evaluation_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    count = metrics["query_count"]
    print(f"Hit@1: {metrics['hit_at_1_count']}/{count}")
    print(f"Hit@3: {metrics['hit_at_3_count']}/{count}")
    print(f"No result: {metrics['abstained_count']}/{count}")
    for row in rows:
        if not row["hit_at_3"]:
            print(f"Miss: {row['query_id']} -> {row['returned_resource_ids'] or '(no match)'}")
    print("Synthetic development examples, not real-user accuracy.")
    print("Saved results/evaluation_results.csv and results/metrics.json")


if __name__ == "__main__":
    main()

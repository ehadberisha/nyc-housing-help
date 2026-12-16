# NYC Housing Help Recommender

A renter can describe a problem in their own words and find up to three related NYC pages. Each result includes a short description, a next step, an official link and the terms that matched.

## Video walkthrough

[Watch the demo](https://ehadberisha.github.io/nyc-housing-help/) (2 minutes 37 seconds, captioned, no audio). The walkthrough shows a heating search, a missed match, a retry and the comparison with keyword search.

## Run locally

Use Python 3.12. From the folder containing app.py, run the following commands on macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, use `py -3.12 -m venv .venv` and `.venv\Scripts\activate` in Command Prompt, then run the two Python commands above.

## Use the app

1. In Search, try “My apartment is freezing and the radiator is cold.”
2. Choose Find resources, expand Match details or open the official page.
3. Use Resources to inspect the 20 records and their sources.
4. In Testing, choose Run tests for the original examples or Compare methods for both sets.

## How it works

Streamlit handles the interface. The scikit-learn TF-IDF vectorizer fits on the title, category, description and search phrases of each record in data/resources.csv. It uses single words and two-word combinations. Cosine similarity ranks the pages. The app displays up to three results with scores of at least 0.10. A score measures text similarity. It does not estimate the probability that a page is correct.

The collection links to NYC311, NYC Housing Preservation and Development and NYC Health, including HPD fire safety guidance with FDNY. The summaries and search phrases are curated text. The app retrieves saved records. It does not search the web or call a language model at runtime.

## Reproduce the comparison

With the environment active, run these commands in the project folder.

```bash
python -m unittest discover -s tests -v
python evaluate.py
python compare.py
```

The original 15 synthetic development queries are in data/test_queries.csv. The 12 additional synthetic queries and expected resource IDs are in compare.py. Neither set is used to fit TF-IDF. Both are small synthetic checks.

The keyword method counts distinct shared single words after the same text cleanup, excludes zero matches and keeps up to three pages. Ties keep the CSV order. The TF-IDF version adds phrase features, weighting, length normalization and a similarity cutoff. The comparison evaluates the two approaches as implemented.

| Set | Method | Hit@1 | Hit@3 | No result | Total links |
| --- | --- | --- | --- | --- | --- |
| Original 15 | Keywords | 13 | 15 | 0 | 39 |
| Original 15 | TF-IDF 0.10 | 14 | 14 | 1 | 21 |
| New 12 | Keywords | 6 | 10 | 1 | 29 |
| New 12 | TF-IDF 0.10 | 8 | 10 | 1 | 19 |

A hit means that at least one expected page appeared in the indicated positions. The counts describe these examples only. Indirect wording can return the wrong page or no result. The app provides information only. It cannot file a complaint, diagnose conditions or handle emergencies.

## AI tools used

I used ChatGPT to help write and debug the code, draft the resource text and test queries, compare results and prepare the report, slides and demo.

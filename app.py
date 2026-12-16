"""Local Streamlit interface. Run: python -m streamlit run app.py"""
from dataclasses import asdict

import pandas as pd
import streamlit as st

from evaluate import evaluate
from recommender import DEFAULT_DATA, MAX_QUERY_LENGTH, HousingRecommender

st.set_page_config(page_title="NYC Housing Help Recommender", layout="centered")


@st.cache_resource
def get_model(data_version: int) -> HousingRecommender:
    # The file timestamp changes the cache key when the CSV is edited.
    return HousingRecommender.from_csv()


try:
    data_version = DEFAULT_DATA.stat().st_mtime_ns
    model = get_model(data_version)
except (OSError, ValueError) as error:
    st.error(f"Could not load the resources: {error}")
    st.stop()

# Clear displayed results if the underlying resource file changes.
if st.session_state.get("data_version") != data_version:
    st.session_state.pop("search_result", None)
    st.session_state.pop("evaluation", None)
    st.session_state["data_version"] = data_version

st.header("NYC Housing Help Recommender")
st.write("Describe a housing problem to find relevant NYC resources.")
st.caption("CPE 595 · Final project")

search_tab, resources_tab, testing_tab = st.tabs(["Search", "Resources", "Testing"])

with search_tab:
    st.caption("For NYC rental housing. Not for emergencies; call 911 for immediate danger.")
    with st.form("housing_search"):
        query = st.text_area(
            "Describe the problem",
            placeholder="My apartment is freezing and the radiator is cold.",
            height=100,
            max_chars=MAX_QUERY_LENGTH,
            key="issue_text",
        )
        submitted = st.form_submit_button("Find resources")

    # This is the search button's path into the recommender.
    if submitted:
        try:
            st.session_state["search_result"] = model.recommend(query)
        except (TypeError, ValueError) as error:
            st.session_state.pop("search_result", None)
            st.error(str(error))

    # Keep the last submitted result when another widget reruns the app.
    result = st.session_state.get("search_result")
    if result is not None:
        if result.status == "empty":
            st.info("Enter a short description first.")
        elif result.status == "no_match":
            st.info("No close match. Try naming the issue more specifically, or browse the Resources tab.")
        else:
            st.subheader("Results")
            st.text("Search: " + result.query)
            for rank, match in enumerate(result.matches, start=1):
                resource = match.resource
                st.markdown(f"### {rank}. {resource.title}")
                st.caption(f"{resource.publisher} · {resource.category}")
                st.write(resource.description)
                st.markdown("**Next step**")
                st.write(resource.next_step)
                st.link_button("Open official page", resource.official_url)
                with st.expander("Match details"):
                    st.write(f"Similarity: {match.score:.3f} (text similarity, not a probability)")
                    st.write("Shared terms: " + ", ".join(match.matched_terms))
                    st.caption(resource.audience_note)
                    st.caption(f"Resource ID: {resource.resource_id}")
            st.caption(f"Up to 3 matches with a similarity score of {model.min_score:.2f} or higher.")

    with st.expander("How it works"):
        st.write("TF-IDF converts the resource text and your description into vectors. Cosine similarity ranks the matches.")
        st.write("The descriptions, links, and next steps come from the resource CSV.")

with resources_tab:
    st.subheader("Resources")
    st.write(f"{len(model.resources)} official pages, stored in data/resources.csv with short summaries and search terms.")
    frame = pd.DataFrame(asdict(resource) for resource in model.resources)
    st.dataframe(
        frame[["resource_id", "title", "publisher", "category", "official_url"]],
        hide_index=True,
        column_config={
            "official_url": st.column_config.LinkColumn("Source", display_text="Open page")
        },
    )
    st.download_button("Download CSV", DEFAULT_DATA.read_bytes(), "resources.csv", "text/csv")
    selected_id = st.selectbox(
        "Inspect a resource",
        [resource.resource_id for resource in model.resources],
        format_func=lambda rid: next(
            f"{resource.resource_id} · {resource.title}"
            for resource in model.resources if resource.resource_id == rid
        ),
    )
    selected = next(resource for resource in model.resources if resource.resource_id == selected_id)
    st.write(selected.description)
    st.markdown("**Search terms**")
    st.write(selected.search_phrases)
    st.markdown("**Next step**")
    st.write(selected.next_step)
    st.link_button("View source", selected.official_url)

with testing_tab:
    st.subheader("Testing")
    st.write("15 synthetic examples, not an independent test set.")
    if st.button("Run tests", key="run_evaluation"):
        try:
            st.session_state["evaluation"] = evaluate(model)
        except (OSError, ValueError, KeyError) as error:
            st.session_state.pop("evaluation", None)
            st.error(f"Could not run the tests: {error}")

    if "evaluation" in st.session_state:
        metrics, rows = st.session_state["evaluation"]
        count = metrics["query_count"]
        st.write(f"Relevant result at #1: **{metrics['hit_at_1_count']} / {count}**")
        st.write(f"Relevant result in top 3: **{metrics['hit_at_3_count']} / {count}**")
        st.write(f"Queries with no result: **{metrics['abstained_count']}**")
        st.caption("A hit means at least one expected resource appears in the first 1 or 3 displayed results.")
        results_frame = pd.DataFrame(rows)
        st.dataframe(
            results_frame[["query_id", "query", "expected_resource_ids", "returned_resource_ids", "hit_at_1", "hit_at_3"]],
            hide_index=True,
        )
        st.download_button(
            "Download test results",
            results_frame.to_csv(index=False).encode("utf-8"),
            "evaluation_results.csv",
            "text/csv",
        )
        misses = [row for row in rows if not row["hit_at_3"]]
        if misses:
            st.markdown("**Missed examples**")
            for row in misses:
                st.write(f"{row['query_id']}: {row['query']}")
                st.caption(f"Expected: {row['expected_resource_ids']} · Returned: {row['returned_resource_ids'] or 'No match'}")

    st.subheader("Compare search methods")
    st.write("15 midterm examples and 12 new examples. Both sets are synthetic.")
    if st.button("Compare methods"):
        from compare import compare

        summary, details = compare()
        st.dataframe(summary, hide_index=True)
        st.caption("Hit@1 and Hit@3 count searches with an expected page first or anywhere in the first three. Links counts all pages shown.")
        with st.expander("See individual searches"):
            st.dataframe(details, hide_index=True)

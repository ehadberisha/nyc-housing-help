"""Run with: python -m unittest discover -s tests -v"""
import importlib.util
from pathlib import Path
import unittest

HAS_STREAMLIT = importlib.util.find_spec("streamlit") is not None


@unittest.skipUnless(HAS_STREAMLIT, "Streamlit is not installed in this environment")
class AppTests(unittest.TestCase):
    def start(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20)
        app.run()
        self.assertEqual(len(app.exception), 0)
        return app

    def test_initial_screen(self):
        app = self.start()
        self.assertEqual(app.header[0].value, "NYC Housing Help Recommender")
        self.assertEqual([tab.label for tab in app.tabs], ["Search", "Resources", "Testing"])
        self.assertNotIn("evaluation", app.session_state)

    def test_form_can_return_results(self):
        app = self.start()
        app.text_area[0].set_value("My apartment is freezing and the radiator is cold.")
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        result = app.session_state["search_result"]
        self.assertEqual([match.resource.resource_id for match in result.matches], ["R01", "R02"])

    def test_empty_input(self):
        app = self.start()
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("Enter a short description" in item.value for item in app.info))

    def test_no_match(self):
        app = self.start()
        app.text_area[0].set_value("quasar zyxwvut")
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("No close match" in item.value for item in app.info))

    def test_run_tests_button(self):
        app = self.start()
        app.button(key="run_evaluation").click().run()
        self.assertEqual(len(app.exception), 0)
        metrics, rows = app.session_state["evaluation"]
        self.assertEqual(metrics["hit_at_1_count"], 14)
        self.assertEqual(metrics["hit_at_3_count"], 14)
        self.assertEqual(len(rows), 15)

    def test_resource_selection_keeps_last_search(self):
        app = self.start()
        app.text_area[0].set_value("My apartment is freezing and the radiator is cold.")
        app.button[0].click().run()
        before = app.session_state["search_result"]
        app.selectbox[0].set_value("R09").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["search_result"], before)

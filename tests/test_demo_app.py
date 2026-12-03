"""Exercise the Streamlit UI using its official app-testing runner."""

from importlib.util import find_spec
import unittest

from ngram_lm.paths import PROJECT_DIR


@unittest.skipUnless(find_spec("streamlit"), "Run UI smoke tests in .venv-demo")
class TestDemoApp(unittest.TestCase):
    def test_example_picker_explicit_mode_and_unseen_warning(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(PROJECT_DIR / "app.py")).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.text_area(key="prefix").value, "I want to learn")
        app.selectbox(key="example").set_value("Neuroprosthetics can").run()
        self.assertEqual(app.text_area(key="prefix").value, "Neuroprosthetics can")
        html = "".join(element.proto.body for element in app.get("html"))
        self.assertIn("&lt;UNK&gt;", html)

        app.radio(key="input_mode").set_value("Explicit tokens").run()
        app.text_area(key="prefix").set_value("What if").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="example").value, "Write your own")
        html = "".join(element.proto.body for element in app.get("html"))
        self.assertIn("Unseen context", html)
        self.assertIn('aria-label="Trigram predictions"', html)
        self.assertIn("81.96%", html)

"""Opens every page of the dashboard the way a user would."""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parent.parent
SAMPLE = ROOT / "data" / "sample_consumers.csv"


@pytest.fixture(autouse=True)
def no_language_model(monkeypatch):
    """Page tests must give the same result with and without Ollama installed."""
    monkeypatch.setattr("etd.assistant.LocalModel.models", lambda self: [])


def start():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    return at


def metric(at, label):
    return int(next(m.value for m in at.metric if m.label == label).replace(",", ""))


def test_sample_data_shows_without_a_click_and_filters_work():
    at = start()
    assert not at.error
    high, medium, low = (metric(at, f"{b} suspicion") for b in ("High", "Medium", "Low"))
    assert high + medium + low == len(pd.read_csv(SAMPLE))
    assert len(at.dataframe[0].value) == high + medium
    at.pills(key="bands").set_value(["High"]).run()
    assert len(at.dataframe[0].value) == high
    at.text_input(key="find").set_value("no-such-consumer").run()
    assert not at.exception and "No consumers match" in at.info[0].value


def test_uploaded_file_replaces_sample_and_bad_file_is_explained():
    at = start()
    rows = pd.read_csv(SAMPLE).head(20)
    at.file_uploader(key="upload").upload("mine.csv", rows.to_csv(index=False).encode()).run()
    assert not at.exception and sum(metric(at, f"{b} suspicion") for b in ("High", "Medium", "Low")) == 20
    at.button[0].click().run()
    assert not at.exception and sum(metric(at, f"{b} suspicion") for b in ("High", "Medium", "Low")) == len(pd.read_csv(SAMPLE))
    at = start()
    at.file_uploader(key="upload").upload("bad.csv", b"name,city\nA,B\n").run()
    assert not at.exception and "consumer ID" in at.error[0].value


@pytest.mark.parametrize("page", ["page_consumer", "page_patterns", "page_ask", "page_models", "page_about"])
@pytest.mark.parametrize("with_data", [True, False])
def test_other_pages_open(page, with_data):
    script = f"""
import sys, runpy, streamlit as st
sys.path.insert(0, {str(ROOT)!r})
if {with_data}:
    st.session_state["data"] = (open({str(SAMPLE)!r}, "rb").read(), "sample.csv")
real, st.navigation = st.navigation, lambda pages: type("P", (), {{"run": lambda self: None}})()
try:
    ns = runpy.run_path({str(ROOT / "app.py")!r})
finally:
    st.navigation = real
ns[{page!r}]()
"""
    at = AppTest.from_string(script, default_timeout=60).run()
    assert not at.exception, at.exception
    assert not any("Load a file" in i.value or "No file" in i.value for i in at.info)


def test_questions_are_answered_on_the_page():
    at = AppTest.from_string(f"""
import sys, runpy, streamlit as st
sys.path.insert(0, {str(ROOT)!r})
st.session_state["data"] = (open({str(SAMPLE)!r}, "rb").read(), "sample.csv")
real, st.navigation = st.navigation, lambda pages: type("P", (), {{"run": lambda self: None}})()
try:
    ns = runpy.run_path({str(ROOT / "app.py")!r})
finally:
    st.navigation = real
ns["page_ask"]()
""", default_timeout=60).run()
    at.button_group[0].set_value("This project").run()
    assert any(b.label == "Which files are in the project?" for b in at.button)
    at.chat_input[0].set_value("Show the code of the risk score").run()
    assert not at.exception and "def risk_score" in at.chat_message[1].markdown[0].value
    next(b for b in at.button if b.label == "Clear the conversation").click().run()
    at.button_group[0].set_value("Anything").run()
    at.chat_input[0].set_value("How many consumers are High?").run()
    assert not at.exception and "400 consumers" in at.chat_message[1].markdown[0].value
    at.chat_input[0].set_value("Why is the top consumer suspicious?").run()
    assert not at.exception and len(at.chat_message) == 4 and "not running" in at.chat_message[3].caption[0].value


def test_general_chat_and_model_choice_on_the_page(monkeypatch):
    used = []

    def stream(self, model, messages, chat=False):
        used.append(model)
        yield from ("It costs $5 or $10. ", "![x](http://example.com/a.png)\n```python\nprice = '$5'\n```")
    monkeypatch.setattr("etd.assistant.LocalModel.models", lambda self: ["one:3b", "two:7b"])
    monkeypatch.setattr("etd.assistant.LocalModel.stream", stream)
    at = AppTest.from_string(f"""
import sys, runpy, streamlit as st
st.cache_data.clear()
sys.path.insert(0, {str(ROOT)!r})
real, st.navigation = st.navigation, lambda pages: type("P", (), {{"run": lambda self: None}})()
try:
    ns = runpy.run_path({str(ROOT / "app.py")!r})
finally:
    st.navigation = real
ns["page_ask"]()
""", default_timeout=60).run()
    at.selectbox[0].set_value("two:7b").run()
    at.chat_input[0].set_value("How much is a sandwich?").run()
    shown = at.chat_message[1].markdown[0].value
    assert not at.exception and used == ["two:7b"] and at.selectbox[0].value == "two:7b"
    assert "\\$5 or \\$10" in shown and "![" not in shown and "price = '$5'" in shown
    assert "not checked" in at.chat_message[1].caption[0].value

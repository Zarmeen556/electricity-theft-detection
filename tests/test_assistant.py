"""The question assistant, tested with a stand-in for Ollama so the result does not depend on a real model."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import joblib
import pandas as pd
import pytest

from etd.assistant import (CHAT_EXAMPLES, CONTEXT, CHAT_LENGTH, EXAMPLES, Guide, LocalModel, about_project, answer, chat_messages, choose, find_consumer,
                           guide_values, size, wrong)
from etd.data import read_consumption
from etd.inside import EXAMPLES as INSIDE_EXAMPLES
from etd.inside import Inside
from etd.risk import score_consumers

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def bundle():
    return joblib.load(ROOT / "models" / "model.joblib")


@pytest.fixture(scope="module")
def data(bundle):
    monthly, _, _ = read_consumption(pd.read_csv(ROOT / "data" / "sample_consumers.csv").head(120))
    return score_consumers(monthly, bundle), monthly


@pytest.fixture(scope="module")
def guide():
    res = {n: pd.read_csv(ROOT / "results" / f"{n}.csv") for n in ("model_comparison", "use_group_results", "risk_bands")}
    return Guide(ROOT / "docs" / "assistant_guide.md", guide_values(res | {"summary": json.loads((ROOT / "results" / "summary.json").read_text())}))


@pytest.fixture
def ollama():
    """A small server that speaks like Ollama and writes whatever the test puts in `says`."""
    class Fake(BaseHTTPRequestHandler):
        says, names, asked = "", ["big:cloud", "nomic-embed-text", "tiny:1b"], []

        def log_message(self, *a): pass

        def _send(self, body):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(json.dumps({"models": [{"name": n} for n in Fake.names]}).encode())

        def do_POST(self):
            Fake.asked.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            bits = [Fake.says[i: i + 7] for i in range(0, len(Fake.says), 7)]
            self._send(b"".join(json.dumps({"message": {"content": b}, "done": False}).encode() + b"\n" for b in bits) + b'{"done": true}\n')
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield Fake, LocalModel(srv.server_port)
    srv.shutdown()
    srv.server_close()


def ask(q, data, guide, bundle, llm=None, model=None, last=None, history=None):
    events = list(answer(q, data, guide, bundle, llm or LocalModel(1), model, last, history))
    return "".join(e.get("text", "") for e in events), events[-1]["end"]


def test_counts_come_from_the_file_without_ai(data, guide, bundle, ollama):
    fake, llm = ollama
    text, end = ask("How many consumers are High?", data, guide, bundle, llm, "tiny:1b")
    assert f"{(data[0].risk_band == 'High').sum()} High" in text and end["exact"] and not fake.asked
    text, _ = ask("Show the top 3 consumers", data, guide, bundle)
    assert [str(i)[:20] in text for i in data[0].index[:4]] == [True, True, True, False]


def test_measured_results_are_quoted_not_reworded(guide, data, bundle, ollama):
    fake, llm = ollama
    text, end = ask("How accurate is it?", data, guide, bundle, llm, "tiny:1b")
    assert end["exact"] and "ROC-AUC of 0.78" in text and not fake.asked


def test_wrong_sentences_are_removed(data, guide, bundle, ollama):
    fake, llm = ollama
    cid, r = data[0].index[0], data[0].iloc[0]
    assert r.risk_band == "High"
    fake.says = f"The average is {r.avg_kwh:,.0f} kWh a month. This consumer used 987654 kWh. This consumer is stealing electricity. It is low risk. The use changed a lot, which suggests they pay too little. It may be a bypass."
    text, end = ask("Why is the top consumer suspicious?", data, guide, bundle, llm, "tiny:1b")
    assert end["consumer"] == cid and end["removed"] == 4 and end["model"] == "tiny:1b"
    assert f"{r.avg_kwh:,.0f} kWh" in text and "changed a lot" in text and "not proof" in text
    assert not any(x in text for x in ("987654", "stealing", "low risk", "suggests", "bypass"))
    text, _ = ask("What should an inspector check at the top consumer?", data, guide, bundle, llm, "tiny:1b")
    assert "What to check: First check whether the property is occupied" in text and "occupied" not in str(fake.asked[-1])


@pytest.mark.parametrize("sentence, bad", [
    ("Use fell 82% in March 2016.", False), ("Use fell 28% in March 2016.", True), ("Use fell in July 2016.", True), ("Use fell eight times.", True),
    ("This confirms theft.", True), ("This is not proof of theft.", False), ("It has High suspicion.", False), ("It has medium suspicion.", True), ("It has a low score.", True),
    ("Consumer AB12CD34EF99 is similar.", True), ("There may not be a normal explanation.", True), ("This pattern is unusual.", True), ("It has no sudden drops.", True), ("They may use more than they are paying for.", True)])
def test_sentence_check(sentence, bad):
    assert bool(wrong(sentence, "Use fell 82% in March 2016. High suspicion.", "High")) == bad


def test_works_without_a_model_and_when_it_fails(data, guide, bundle, ollama):
    fake, llm = ollama
    text, end = ask("Why is the top consumer suspicious?", data, guide, bundle)
    assert "What stands out" in text and "not running" in end["note"]
    text, end = ask("Why is the top consumer suspicious?", data, guide, bundle, LocalModel(1), "tiny:1b")      # nothing listens there
    assert "What stands out" in text and "stopped" in end["note"]
    fake.says = "Only 5555 is here."
    text, end = ask("Why is the top consumer suspicious?", data, guide, bundle, llm, "tiny:1b")
    assert "What stands out" in text and "5555" not in text
    assert not llm.lock.locked()


def test_only_local_chat_models_are_used(ollama):
    fake, llm = ollama
    assert llm.pick() == "tiny:1b"
    fake.names = ["other:7b", "big:cloud", "llama3.2:3b"]
    assert llm.models() == ["llama3.2:3b", "other:7b"]
    fake.names = ["big:cloud"]
    assert llm.pick() is None and LocalModel(1).pick() is None


def test_finding_the_consumer(data, guide, bundle):
    ids = ["C0012", "7", "12", "ABC123456", "ABC123999"]
    assert find_consumer("why is c0012 high?", ids) == "C0012"
    assert find_consumer("tell me about consumer 12", ids) == "12"
    assert find_consumer("top 12 consumers", ids) is None
    assert find_consumer("explain ABC1234", ids) == "ABC123456" and find_consumer("explain ABC123", ids) is None
    last = data[0].index[4]
    assert choose("Why is it suspicious?", data, guide, bundle, last)["consumer"] == last
    assert choose("How does it work?", data, guide, bundle, last)["consumer"] is None


def test_no_file_and_unrelated_questions(guide, bundle, data):
    assert "Load a file first" in choose("Who should be inspected first?", None, guide, bundle)["exact"]
    got = choose("Who is the president of France?", data, guide, bundle)
    assert "could not find" in got["exact"] and got["suggest"]


def test_every_consumer_can_be_explained(data, guide, bundle):
    for cid in data[0].index:
        text, _ = ask(f"Tell me about {cid}", data, guide, bundle)
        assert str(cid)[:20] in text and "nan" not in text.lower()


OTHER = [*CHAT_EXAMPLES, "What is the capital of France?", "hello", "2+2", "what should I check first when buying a car?", "how many high schools are in Lahore",
         "what is machine learning", "who was the most famous thief in history", "write a poem about electricity", "explain it more simply"]


def test_any_other_question_goes_to_the_model_unchecked(data, guide, bundle, ollama):
    fake, llm = ollama
    assert all(about_project(q, data, guide, []) for q in [*EXAMPLES, "How many consumers are High?", "How accurate is it?", f"Tell me about {data[0].index[3]}"])
    assert not any(about_project(q, data, guide, []) for q in OTHER)
    fake.says = "Paris has 2,102,650 people.\n```python\nprint(1)\n```"
    text, end = ask("What is the capital of France?", data, guide, bundle, llm, "tiny:1b")
    assert text == fake.says and end["model"] == "tiny:1b" and not end["project"] and not end["removed"] and not llm.lock.locked()


def test_chat_remembers_the_conversation_and_fits_the_model(data, guide, bundle, ollama):
    fake, llm = ollama
    fake.says = "Lyon."
    history = [{"q": "What is the capital of France?", "a": "Paris.", "project": False}]
    ask("And the second city?", data, guide, bundle, llm, "tiny:1b", history=history)
    assert [m["content"] for m in fake.asked[-1]["messages"][1:]] == ["What is the capital of France?", "Paris.", "And the second city?"]
    assert not about_project("Is it good?", data, guide, history) and about_project("Is it good?", data, guide, [])
    many = chat_messages("next", data, guide, [{"q": f"q{i}", "a": "word " * 300, "project": False} for i in range(30)])
    assert many[-2]["content"].startswith("word") and sum(size(m["content"]) for m in many) + CHAT_LENGTH <= CONTEXT + 50


def test_chat_failure_is_explained(data, guide, bundle):
    text, end = ask("Tell me a joke", data, guide, bundle, LocalModel(1), "tiny:1b")
    assert "ask again" in text and "Ollama is running" in end["note"]


@pytest.fixture(scope="module")
def inside():
    res = {n: pd.read_csv(ROOT / "results" / f"{n}.csv") for n in ("model_comparison", "use_group_results", "risk_bands")}
    res["summary"] = json.loads((ROOT / "results" / "summary.json").read_text())
    return Inside(ROOT, guide_values(res), res)


def about(q, data, bundle, inside, llm=None, model=None, history=None):
    events = list(answer(q, data, inside, bundle, llm or LocalModel(1), model, None, history, inside, True))
    return "".join(e.get("text", "") for e in events), events[-1]["end"]


def test_project_option_shows_the_real_code_and_files(data, bundle, inside, ollama):
    fake, llm = ollama
    text, end = about("Show the code of the risk score", data, bundle, inside, llm, "tiny:1b")
    code = text.split("```python\n")[1].split("\n```")[0]
    assert code.startswith("def risk_score") and code in (ROOT / "etd" / "risk.py").read_text(encoding="utf-8").replace("\r\n", "\n")
    text, _ = about("How does the code find sudden drops?", data, bundle, inside, llm, "tiny:1b")
    assert "less than 10% of the consumer's average" in text and "SUDDEN_DROP" in text
    assert "- tune" in about("What does train.py do?", data, bundle, inside, llm, "tiny:1b")[0]
    assert "- app.py: the dashboard" in about("Which files are in the project?", data, bundle, inside, llm, "tiny:1b")[0]
    assert "XGBoost: max_depth = 4" in about("Which settings does each model use?", data, bundle, inside, llm, "tiny:1b")[0]
    assert "Low" in about("How many consumers are High?", data, bundle, inside, llm, "tiny:1b")[0] and not fake.asked


def test_project_option_never_answers_from_general_knowledge(data, bundle, inside, ollama):
    fake, llm = ollama
    text, end = about("What is the capital of France?", data, bundle, inside, llm, "tiny:1b")
    assert "could not find that in the project" in text and end["suggest"] == INSIDE_EXAMPLES and not fake.asked
    fake.says = "It writes two sheets."
    text, end = about("Explain excel_report", data, bundle, inside, llm, "tiny:1b")
    assert "def excel_report" in fake.asked[-1]["messages"][-1]["content"] and end["unchecked"] and "etd/report.py" in end["sources"][0]
    text, end = about("Explain that more simply", data, bundle, inside, llm, "tiny:1b", [{"q": "Explain excel_report", "a": "It writes two sheets.", "project": True}])
    assert "It writes two sheets." in fake.asked[-1]["messages"][-1]["content"] and end["project"]


def test_project_option_works_without_a_model(data, bundle, inside):
    for q in [*INSIDE_EXAMPLES, "Explain this project to me", "Explain excel_report", "Who made this project?"]:
        text, end = about(q, data, bundle, inside)
        assert len(text) > 60 and "could not find" not in text, q

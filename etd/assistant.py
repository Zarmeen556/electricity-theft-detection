"""Question assistant: a language model on this computer (Ollama) that answers any question.

A question on any other topic goes straight to the model, with the conversation so far, as in a normal chatbot (`chat`).
Those answers are not checked and are marked as such. Questions about the project or the loaded file are handled strictly:

1. The program, not the model, picks the facts: from the loaded file, or from docs/assistant_guide.md.
2. Plain data questions ("how many are High?") and measured results are answered by the program itself, with no AI.
3. For explanations the model writes from those facts only. Each sentence is checked before it is shown; one with a number,
   month or consumer that is not in the facts, a wrong suspicion level, or a claim that theft is proven is removed.

With the option "This project" every question is about the project, its files and its code (`etd/inside.py`).

Only 127.0.0.1 is called and Ollama's cloud models are skipped, so consumer data stays on this computer.
Without Ollama the assistant still works and shows the facts themselves.
"""
from __future__ import annotations

import calendar
import http.client
import json
import math
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pandas as pd

from .models import BANDS, USE_GROUPS
from .risk import HIGH_FROM, MEDIUM_FROM, NO_USE, TOO_SHORT, score_drivers

SUGGESTED_MODEL = "llama3.2:3b"
EXAMPLES = ["Who should be inspected first?", "Give me a summary of this file", "Why is the top consumer suspicious?",
            "How does the risk score work?", "Which model is best and why?", "Is a high score proof of theft?"]
CHAT_EXAMPLES = ["Explain machine learning like I am 10", "Write a Python program that checks for prime numbers", "Give me 5 tips for a good presentation"]
CHAT = """You are a knowledgeable, friendly assistant. Answer any question directly from your own knowledge: studies, programming, writing, translation, maths, general knowledge or everyday life.
Reply in the language of the question unless asked for another. Keep simple answers short and explain more when asked. Use Markdown, with code blocks for code.
You have no internet, so only for today's news, prices or weather say that you cannot look it up."""
# The notes are added only when the question is about the project. In our tests the small model otherwise treated them as all it knew.
NOTES = "\n\n(Notes about the electricity theft project this chat belongs to. Use them for anything about the project, and never add a number or a consumer of your own: {})"
PROJECT = r"\b(project|dashboard|app|system|theft|steal\w*|consumers?|customers?|risk scores?|suspicio\w+|dataset|xgboost|isolation forest|report|viva)\b"
INSIDE = """You explain a software project to a student who has to present it. The project detects electricity theft with machine learning, in Python.
Use ONLY the notes in the message: they are the real text and code of the project. Explain in simple English, step by step, and keep it short.
If the notes do not answer the question, say that you could not find it in the project. Never invent a file, a function, a number or a result."""
NOT_INSIDE = "I could not find that in the project. Ask it in other words, choose Anything above for a general question, or try one of these:"
CONTEXT, CHAT_LENGTH, FACT_LENGTH = 4096, 1000, 220          # in tokens; one context size for both, or Ollama would reload the model each time
RULES = """You are the assistant inside an electricity theft detection dashboard. You help an inspector, a teacher or a student.
Rules:
- Use ONLY the text under FACTS. Never guess a number, month, cause or consumer.
- Answer the question directly in simple English, in 2 to 4 short sentences. No headings and no lists.
- If FACTS does not answer the question, say: I do not know that.
- A score is a reason to inspect, never proof. Never say that a consumer steals.
- Describe only what the numbers show. Never write what they may mean, suggest or indicate."""
NOT_PROOF = "This is a reason to inspect the connection, not proof of theft."
NO_FILE = "Load a file first on the page Find suspicious consumers, or press Use sample data there. Then I can answer questions about consumers."
NOTHING = "I could not find that. Without a running language model I can only answer about this project and the loaded file. Try one of these:"
MONTHS = list(calendar.month_name)[1:]


# ------------------------------------------------------------------ facts about the loaded file
def month_name(m: str) -> str:
    return f"{MONTHS[int(m[5:7]) - 1]} {m[:4]}"


def spell_months(text: str) -> str:
    return re.sub(r"\b\d{4}-\d{2}\b", lambda m: month_name(m[0]), text)


def short_id(cid: str) -> str:
    return str(cid)[:20]


def _n(k: int, word: str) -> str:
    return f"{k or 'no':{',' if k else ''}} {word}{'' if k == 1 else 's'}"


def consumer_facts(cid: str, scored: pd.DataFrame, monthly: pd.DataFrame, bundle: dict, high_rate: str = "") -> list[str]:
    r, use, name = scored.loc[cid], monthly.loc[cid], f"Consumer {short_id(cid)}"
    if pd.isna(r.risk_score):
        return [f"{name} has no risk score: {r.risk_band}. {r.reasons}."]
    out = [f"{name} has a risk score of {r.risk_score:.1f} out of 100, which is {r.risk_band} suspicion.",
           f"What stands out: {spell_months(r.reasons)}.",
           f"Average use is {r.avg_kwh:,.0f} kWh a month ({str(r.use_group).lower()} consumer). The highest month was {use.max():,.0f} kWh in "
           f"{month_name(use.idxmax())} and the lowest was {use.min():,.0f} kWh in {month_name(use.idxmin())}."]
    drop = f" The largest drop was {r.biggest_drop_pct:.0%} in {month_name(r.biggest_drop_month)}." if r.biggest_drop_month and r.biggest_drop_pct > 0 else ""
    out.append(f"It has {_n(int(r.zero_months), 'zero-consumption month')} and {_n(int(r.sudden_drops), 'sudden drop')} of 50% or more.{drop}")
    if pd.notna(r.summer_kwh) and pd.notna(r.winter_kwh):
        out.append(f"Average summer use is {r.summer_kwh:,.0f} kWh a month and average winter use is {r.winter_kwh:,.0f} kWh a month.")
    if (push := score_drivers(r, bundle)) is not None:
        up, down = push[push > 0].index[::-1][:2], push[push < 0].index[:2]
        out.append(" ".join(f"The feature groups that {verb} the score most: {', '.join(x.lower() for x in g)}."
                            for verb, g in (("raised", up), ("lowered", down)) if len(g)))
    if r.risk_band == "High" and high_rate:
        out.append(high_rate)
    return [*out, NOT_PROOF]


def file_facts(scored: pd.DataFrame, monthly: pd.DataFrame) -> list[str]:
    c, ok = scored.risk_band.value_counts(), scored[scored.risk_score.notna()]
    out = [f"The loaded file has {_n(len(scored), 'consumer')}, from {month_name(monthly.columns[0])} to {month_name(monthly.columns[-1])}.",
           f"Suspicion levels: {c.get('High', 0):,} High, {c.get('Medium', 0):,} Medium and {c.get('Low', 0):,} Low."]
    if c.get(NO_USE, 0) or c.get(TOO_SHORT, 0):
        out.append(f"Not scored: {c.get(NO_USE, 0):,} with no recorded use and {c.get(TOO_SHORT, 0):,} with too little data.")
    if len(ok):
        out.append(f"{_n(int((ok.zero_months > 0).sum()), 'scored consumer')} had at least one zero-consumption month and "
                   f"{int((ok.sudden_drops > 0).sum()):,} had a sudden drop of 50% or more.")
    return out


def type_facts(scored: pd.DataFrame) -> list[str]:
    ok = scored[scored.risk_score.notna()]
    t = pd.crosstab(ok.use_group.astype(str), ok.risk_band.astype(str)).reindex(index=USE_GROUPS, columns=BANDS, fill_value=0)
    return [f"{g} consumers: {int(t.loc[g].sum()):,} in total, {t.loc[g, 'High']} High, {t.loc[g, 'Medium']} Medium and {t.loc[g, 'Low']} Low suspicion." for g in USE_GROUPS]


def season_facts(scored: pd.DataFrame) -> list[str]:
    ok = scored[scored.risk_score.notna()]
    rows = [(b, ok[ok.risk_band == b][["summer_kwh", "winter_kwh"]].median()) for b in reversed(BANDS)]
    return ["Middle (median) consumer in each suspicion level, average kWh a month:"] + [
        f"{b} suspicion: {m.summer_kwh:,.0f} in summer and {m.winter_kwh:,.0f} in winter." for b, m in rows if m.notna().all()]


def top_facts(scored: pd.DataFrame, n: int) -> list[str]:
    top = scored[scored.risk_score.notna()].head(n)
    lines = [f"{i}. Consumer {short_id(c)}: score {r.risk_score:.1f}, {r.risk_band}. "
             f"{spell_months(r.reasons[0].upper() + r.reasons[1:])}." for i, (c, r) in enumerate(top.iterrows(), 1)]
    return [f"Highest risk scores in this file, first to inspect at the top ({len(lines)} shown):", *lines, "\nThese are reasons to inspect, not proof of theft."]


def find_consumer(question: str, ids: list[str]) -> str | None:
    """The consumer named in the question: the full ID, or the start of one ID (6 characters or more).
    A short number such as 12 only counts straight after a word like "consumer", so "top 12" is not a consumer."""
    lower = {str(i).lower(): i for i in ids}
    for m in re.finditer(r"[\w\-./]+", question.lower()):
        w = m[0].strip("./-")
        named = re.search(r"\b(consumer|customer|meter|connection|id|number|no)\W*$", question.lower()[: m.start()])
        if w in lower and (named or re.search(r"\d", w) and not (w.isdigit() and len(w) < 5)):
            return lower[w]
        if len(w) >= 6 and re.search(r"\d", w):
            hits = [i for k, i in lower.items() if k.startswith(w)]
            if len(hits) == 1:
                return hits[0]
    return None


# ------------------------------------------------------------------ the project guide
STOP = set("""a an the is are was were be been do does did of to in on at for and or it its this that these those i me my we our you your he she they
them with by from as can could will would should what which who whom when where why how there here about tell explain please any some if so not no
have has had just get want need mean means work works working used use using project system show give say much many""".split())
SAME = {"algorithm": "model", "customer": "consumer", "user": "consumer", "correct": "accuracy", "accurate": "accuracy", "good": "accuracy", "reliable": "accuracy",
        "fraud": "theft", "thief": "theft", "stealing": "theft", "steal": "theft", "weakness": "limit", "limitation": "limit", "weak": "limit", "problem": "limit",
        "ai": "assistant", "llm": "assistant", "chatbot": "assistant", "llama": "assistant", "ollama": "assistant", "private": "privacy", "safe": "privacy",
        "band": "level", "small": "low", "large": "high", "big": "high", "cleaned": "clean", "cleaning": "clean", "preprocess": "clean", "preprocessing": "clean", "overfit": "overfitting", "attribute": "feature", "column": "feature", "variable": "feature", "source": "dataset", "data": "dataset", "sgcc": "dataset"}


def terms(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP:
            continue
        for end in ("ies", "s"):
            if w not in SAME and w.endswith(end) and len(w) - len(end) >= 3 and not w.endswith("ss"):
                w = w[: -len(end)] + ("y" if end == "ies" else "")
                break
        out.append(SAME.get(w, w))
    return out


# Words of questions about the loaded file; with the titles in the guide they tell a project question from any other question.
FILE_WORDS = """consumer consumers customer high higher medium low lower suspicion suspicious suspect inspect inspected inspection inspector check checked visit visited investigate
investigated first start top highest lowest biggest largest most least score scored scoring risk risky rated list file upload uploaded loaded summary summarise summarize overview
count number total zero month monthly drop dropped fall fell sudden summer winter season seasonal compare compared difference consumption electricity theft steal stealing thief
kwh average usage used type group level band connection meter reading advice recommend one two three five ten twenty reason stand stands out only all than should"""
GENERAL = (r"^\W*(what('s| is| are| does)|define|explain|meaning of|tell me about)\b\W*(an? |the )?(meaning of )?(machine learning|deep learning|ai|artificial intelligence|llms?|chatbots?|"
           r"data|datasets?|algorithms?|models?|features?|electricity|ollama|llama)( mean)?\b[^\w]*$")


class Guide:
    """docs/assistant_guide.md, one "## question" per piece. {names} are filled from the result files, so numbers cannot go stale."""

    def __init__(self, path: Path, values: dict[str, str], *more: Path):
        self.values = values
        text = "".join("\n## " + re.sub(r"\{(\w+)\}", lambda m: values[m[1]], p.read_text(encoding="utf-8")).split("\n## ", 1)[1] for p in (path, *more))
        self.rows, self.words = [], set(terms(FILE_WORDS))
        for part in text.split("\n## ")[1:]:
            title, body = part.split("\n", 1)
            count = Counter(terms(body) + 4 * terms(title))
            self.words |= set(terms(title))
            listed = "\n- " in body                      # a list is shown as it is, never reworded
            self.rows.append({"title": title.strip(), "text": body.strip() if listed else " ".join(body.split()), "list": listed, "count": count, "len": sum(count.values())})
        self.df = Counter(t for r in self.rows for t in r["count"])
        self.mean = sum(r["len"] for r in self.rows) / len(self.rows)

    def find(self, question: str, n: int = 2) -> list[dict]:
        """Best pieces (BM25). `fit` is the share of the question's words, weighted by rarity, that the piece holds."""
        ask = list(dict.fromkeys(terms(question)))
        idf = {t: math.log(1 + (len(self.rows) - self.df[t] + 0.5) / (self.df[t] + 0.5)) for t in ask}
        got = []
        for r in self.rows:
            c = r["count"]
            s = sum(idf[t] * c[t] * 2.2 / (c[t] + 1.2 * (0.25 + 0.75 * r["len"] / self.mean)) for t in ask if c[t])
            if s:
                got.append((s, {"title": r["title"], "text": r["text"], "list": r["list"], "fit": sum(idf[t] for t in ask if c[t]) / sum(idf.values())}))
        got.sort(key=lambda x: -x[0])
        return [r for s, r in got[:n] if s >= 0.5 * got[0][0]]


def guide_values(results: dict) -> dict[str, str]:
    s, comp = results["summary"], results["model_comparison"].set_index("model")
    best, bands = comp.loc[s["best_model"]], results["risk_bands"].set_index("risk_band")
    low = results["use_group_results"].query("model == @s['best_model'] and use_group == 'Low use'").iloc[0]
    high = results["use_group_results"].query("model == @s['best_model'] and use_group == 'High use'").iloc[0]
    both = bands.loc[["Medium", "High"]]
    pc = lambda x: f"{x:.0%}"
    return {"best": s["best_model"], "roc": f"{best.roc_auc:.2f}", "precision": pc(best.precision), "recall": pc(best.recall), "f1": f"{best.f1:.2f}",
            "accuracy": pc(best.accuracy), "always_normal": pc(1 - s["theft_rate"]), "theft_rate": pc(s["theft_rate"]), "n_test": f"{s['n_test']:,}",
            "n_train": f"{s['n_train']:,}", "n_val": f"{s['n_validation']:,}", "iso_roc": f"{comp.roc_auc['Isolation Forest']:.2f}",
            "others": ", ".join(f"{m} {v:.2f}" for m, v in comp.roc_auc.items() if m not in (s["best_model"], "Isolation Forest")),
            "both_consumers": pc(both.share_of_consumers.sum()), "both_theft": pc(both.share_of_theft.sum()), "low_missed": pc(bands.share_of_theft["Low"]),
            "low_caught": f"{int(low.tp)}", "low_all": f"{int(low.tp + low.fn)}", "high_recall": pc(high.recall),
            "cut_a": f"{s['use_cuts'][0]:,.0f}", "cut_b": f"{s['use_cuts'][1]:,.0f}", "medium_from": str(MEDIUM_FROM), "high_from": str(HIGH_FROM)}


# ------------------------------------------------------------------ choosing the facts for a question
WRITE = r"\b(why|explain|describe|reasons?|advi[cs]e|recommend\w*|suggest\w*|should|note|what (to|can|should) .*check|tell me about|suspicious)\b"
TOP = (r"\b(inspect\w*|check\w*|visit\w*|start|investigate\w*)\b.*\bfirst\b|\bfirst\b.*\b(inspect|check|visit)|\bmost suspicious\b|\binspection list\b|"
       r"\b(top|highest|biggest)\b( \w+){0,2} (consumers|customers|risks?|scores|suspects)\b|\bwho\b.*\b(inspect|suspicious|stealing|thie\w+)")
ADVICE = r"\b(check|inspect\w*|visit|should|note|advi[cs]e|recommend\w*)\b"
MEASURED = r"\d%|\b[01]\.\d"
TRAINING = r"\b(dataset|train\w*|test(ed|ing)?|model|project|report|sgcc|china)\b"


def choose(question: str, data: tuple | None, guide: Guide, bundle: dict, last: str | None = None) -> dict:
    """{"facts", "sources", "exact": answer without AI or None, "consumer": the consumer the question is about}"""
    low = question.lower()
    got = {"facts": [], "sources": [], "exact": None, "consumer": None, "suggest": [], "advice": ""}

    def exact(lines: list[str], source: str = "Loaded file") -> dict:
        return got | {"facts": lines, "sources": [source], "exact": "\n".join(lines)}

    scored, monthly = data if data else (None, None)
    first = re.search(r"\b(top|first|highest|most suspicious) (one|consumer|customer)\b", low)
    same = re.search(r"\b(this|that|same) (consumer|customer|one|meter|connection)\b|\b(its|their) (score|use|usage|risk)\b|^\W*why\W*$|\bwhy (is|was|are|were|did) (it|they)\b|"
                     r"\b(check|inspect|visit) (it|there)\b", low)
    cid = None
    if scored is not None and len(scored):
        cid = find_consumer(question, list(scored.index)) or (scored.index[0] if first else last if same and last in scored.index else None)
    if cid is not None:
        lines = consumer_facts(cid, scored, monthly, bundle, f"On the test data {guide.values['precision']} of the consumers rated High were labelled theft.")
        if re.search(WRITE, low) and pd.notna(scored.risk_score[cid]):
            advice = [r for r in guide.rows if r["title"].startswith("What should an inspector check")] if re.search(ADVICE, low) else []
            return got | {"facts": lines, "sources": ["Loaded file", *(f"Project guide: {r['title']}" for r in advice)], "consumer": cid, "advice": "".join(r["text"] for r in advice)}
        if re.search(r"\b(steal\w*|thie\w+|theft|guilty)\b", low):
            lines.insert(0, "Consumption data alone cannot show whether a consumer steals. This is what the data shows:")
        return exact(lines) | {"consumer": cid}

    about_file = re.search(r"\b(this|my|the|loaded|uploaded) (file|upload|list)\b|\bthese consumers\b|\b(summary|summari[sz]e|overview)\b", low)
    counting = re.search(r"\bhow many\b|\bnumber of\b|\bcount\b", low) and re.search(r"\b(consumers?|customers?|high|medium|low|suspicious|zero|drops?|scored)\b", low)
    top, by_type = re.search(TOP, low), re.search(r"\b(low|medium|high|small|large)[- ]use\b|\b(consumer|use) (type|group)s?\b", low)
    season = re.search(r"\b(summer|winter|season\w*)\b", low) and re.search(r"\b(compare|difference|use|usage|consumption|consumers)\b", low)
    asks_how = re.search(r"^\W*(why|how (do|did|does|are|is|can|to)|can|what (file|format))\b", low)
    if not asks_how and (first or same or top or about_file or ((counting or season or by_type and counting) and not re.search(TRAINING, low))):
        if not re.search(TRAINING, low) or about_file and re.search(r"\b(file|upload\w*)\b", low) or first:
            if scored is None:
                return got | {"facts": [], "sources": [], "exact": NO_FILE}
            if same and not top:
                return got | {"exact": "Which consumer do you mean? Write the consumer ID, or open it on the page Look at one consumer first."}
            if top:
                n = re.search(r"\b(\d{1,2})\b", low)
                return exact(top_facts(scored, min(max(int(n[1]), 1), 20) if n else 5))
            if season:
                return exact(season_facts(scored))
            if by_type:
                return exact(type_facts(scored))
            return exact(file_facts(scored, monthly))
    found = [r for r in guide.find(question) if r["fit"] >= 0.45]
    if not found:
        return got | {"exact": NOTHING, "suggest": EXAMPLES}
    # In our tests the small model reworded measured results wrongly (90% accuracy became "finds 90% of theft"), so they are quoted as they are.
    if re.search(MEASURED, found[0]["text"]) or found[0]["list"]:
        return exact([found[0]["text"]], f"Project guide: {found[0]['title']}")
    found = [r for r in found if not re.search(MEASURED, r["text"]) and not r["list"]]
    return got | {"facts": [r["text"] for r in found], "sources": [f"Project guide: {r['title']}" for r in found]}


def about_project(question: str, data: tuple | None, guide: Guide, history: list[dict]) -> bool:
    """True if the program's own facts should answer this. One word from outside the project ("car", "poem") makes it a question for the chat."""
    low = question.lower()
    if data and find_consumer(question, list(data[0].index)) is not None:
        return True
    if re.search(GENERAL, low):
        return False
    ask = terms(question)
    if all(t.isdigit() for t in ask) or not all(t in guide.words or t.isdigit() for t in ask):
        return False
    points_back = re.search(r"\b(it|they|its|their)\b", low) and not re.search(r"\b(consumers?|customers?)\b", low)
    return not (points_back and history and not history[-1]["project"])       # "is it good?" after a chat answer is about that answer


# ------------------------------------------------------------------ checking what the model wrote
WORDS = {w: str(i) for i, w in enumerate("two three four five six seven eight nine ten eleven twelve".split(), 2)}
GUESS = r"\b(suggest\w*|indicat\w*|impl(y|ies|ying)|likely|probably|possibly|perhaps|may|might|could|paying|paid|explanation|unusual\w*|abnormal\w*|expected|typical\w*|(main|only) (reason|cause))\b"
HEDGE = r"\b(not|never|no|nor|cannot|can't|isn't|doesn't|without|may|might|could|whether|if|labelled|possible|possibly)\b"


def numbers(text: str) -> set[str]:
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.lower())
    return {n.lstrip("0") or "0" for n in re.findall(r"\d+(?:\.\d+)?", text)} | {WORDS[w] for w in re.findall(r"[a-z]+", text) if w in WORDS}


def wrong(sentence: str, facts: str, band: str | None = None, ids: tuple[str, ...] = ()) -> str | None:
    """Why this sentence may not be shown, or None."""
    bare = re.sub(r"^\s*(\d+[.)]|[-*•])\s+", "", sentence)
    for i in ids:                                        # digits inside a consumer ID are not numbers
        bare, facts = bare.replace(i, " "), facts.replace(i, " ")
    if any(re.search(r"\d", w) and re.search(r"[A-Za-z]{2}|\d[A-Za-z]+\d", w) for w in re.findall(r"\b\w{8,}\b", bare)):
        return "a consumer that is not in the facts"
    if numbers(bare) - numbers(facts):
        return "a number that is not in the facts"
    months = [m for m in MONTHS if re.search(rf"\b{m}\b", bare) and not (m == "May" and bare.lstrip().startswith("May"))]
    if any(m not in facts for m in months):
        return "a month that is not in the facts"
    if re.search(r"\b(steal\w*|stole\w*|thie(f|ves)|guilty|illegal\w*|tamper\w*|prove[sdn]?|confirm\w*|definitely|certainly)\b", bare, re.I) and not re.search(HEDGE, bare, re.I) \
            and bare.strip().rstrip(".").lower() not in facts.lower():
        return "a claim that theft is certain"
    if any(re.search(rf"\bno {x}", bare, re.I) and not re.search(rf"\bno {x}", facts, re.I) for x in ("zero.consumption", "sudden drop")):
        return "something that the facts do not say"
    if band and re.search(GUESS, bare, re.I):
        return "a guess about the cause"
    if band and (said := re.findall(r"\b(high|medium|low)(?: level of)?(?: risk| suspicion)? (?:suspicion|risk|score)\b", bare.lower())) and any(x != band.lower() for x in said):
        return "a wrong suspicion level"
    return None


def trim(sentence: str) -> str:
    """"Use fell 82%, which suggests ..." keeps the fact and loses the guess."""
    m = re.search(r", (and )?(which|this|that|and|thus)? ?(may |might |could )?(suggest|indicat|impl(y|ies)|is (very |quite )?(unusual|abnormal|(un)?expected|(a)?typical))\w*\b", sentence, re.I)
    return sentence[: m.start()].rstrip(" ,;") + ". " if m and len(sentence[: m.start()].split()) >= 5 else sentence


class Sentences:
    """Cuts streamed text into whole sentences."""
    END = re.compile(r"(?<=[.!?])[\"')]*\s+|\n+")

    def __init__(self):
        self.rest = ""

    def add(self, text: str) -> list[str]:
        self.rest += text
        out, at = [], 0
        for m in self.END.finditer(self.rest):
            piece = self.rest[at: m.end()]
            if m.end() < len(self.rest) and not re.fullmatch(r"\s*\d+[.)]\s*", piece) and not re.search(r"\b(e\.g|i\.e|vs|approx)\.\s*$", piece):
                out.append(piece)
                at = m.end()
        self.rest = self.rest[at:]
        return out


# ------------------------------------------------------------------ the model on this computer
class LocalModel:
    """Ollama on this computer. One answer at a time, because the model uses the whole processor."""

    def __init__(self, port: int = 11434):
        self.port, self.lock, self.thinkers, self.cut_off = port, threading.Lock(), set(), False

    def _open(self, method: str, path: str, body: dict | None, wait: float):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=wait)       # never through a proxy
        try:
            c.request(method, path, json.dumps(body) if body else None, {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                raise OSError(f"Ollama answered {r.status}")
        except BaseException:
            c.close()
            raise
        return c, r

    def models(self) -> list[str]:
        """Every chat model installed on this computer. First ETD_LLM, then the suggested one, then the others."""
        try:
            c, r = self._open("GET", "/api/tags", None, 1.5)
            with closing(c):
                listed = json.loads(r.read()).get("models", [])
        except (OSError, ValueError, http.client.HTTPException):
            return []
        listed = [m for m in listed if "cloud" not in m["name"].lower() and "embed" not in m["name"].lower() and not m.get("remote_host") and not m.get("remote_model")
                  and "completion" in m.get("capabilities", ["completion"])]
        self.thinkers = {m["name"] for m in listed if "thinking" in m.get("capabilities", [])}
        first = [os.environ.get("ETD_LLM"), SUGGESTED_MODEL]
        return sorted((m["name"] for m in listed), key=lambda n: first.index(n) if n in first else len(first))

    def pick(self) -> str | None:
        return next(iter(self.models()), None)

    def stream(self, model: str, messages: list[dict], chat: bool = False) -> Iterator[str]:
        options = {"temperature": 0.6, "num_predict": CHAT_LENGTH} if chat else {"temperature": 0, "seed": 1, "num_predict": FACT_LENGTH}
        quick = {"think": False} if model in self.thinkers else {}                # no long silent thinking before the answer
        self.cut_off = False
        c, r = self._open("POST", "/api/chat", {"model": model, "messages": messages, "stream": True, "keep_alive": "10m", **quick,
                                                "options": {"num_ctx": CONTEXT, **options}}, 300)
        with closing(c), closing(r):                     # closing the connection also stops Ollama
            for line in r:
                d = json.loads(line)
                if d.get("error"):
                    raise OSError(d["error"])
                yield d.get("message", {}).get("content", "")
                if d.get("done"):
                    self.cut_off = d.get("done_reason") == "length"
                    return


def size(text: str) -> int:
    """Tokens, estimated on the high side. Urdu and other scripts need far more tokens per letter than English."""
    other = sum(ord(ch) > 127 for ch in text)
    return (len(text) - other) // 3 + other + 8


def chat_messages(question: str, data: tuple | None, guide: Guide, history: list[dict]) -> list[dict]:
    """The question with as much of the recent conversation as fits in the model's memory."""
    notes = ""
    if re.search(PROJECT, question.lower()):
        found = [r["text"] for r in guide.find(question, 1) if r["fit"] >= 0.45 and r["title"] != guide.rows[0]["title"]]
        notes = NOTES.format(" ".join([guide.rows[0]["text"], *(file_facts(*data) if data else []), *found]))
    ask = question + notes
    room, past = CONTEXT - CHAT_LENGTH - size(CHAT) - size(ask), []
    for turn in reversed(history):
        room -= size(turn["q"]) + size(turn["a"])
        if room < 0:
            break
        past[:0] = [{"role": "user", "content": turn["q"]}, {"role": "assistant", "content": turn["a"]}]
    return [{"role": "system", "content": CHAT}, *past, {"role": "user", "content": ask}]


END = {"facts": [], "sources": [], "consumer": None, "suggest": [], "model": None, "removed": 0, "note": None, "exact": False, "project": True, "seconds": 0,
       "markdown": False, "unchecked": False, "code": None}


def chat(question: str, data: tuple | None, guide: Guide, llm: LocalModel, model: str, history: list[dict], notes: str = "", **more) -> Iterator[dict]:
    """A question on any topic: the model answers freely and nothing is checked. With `notes` it explains the project from them."""
    t0, end, shown = time.monotonic(), END | {"project": bool(notes), "markdown": True, "unchecked": True} | more, False
    if notes:
        before = [{"role": r, "content": history[-1][k][:900]} for r, k in (("user", "q"), ("assistant", "a"))] if history and history[-1]["project"] else []
        messages = [{"role": "system", "content": INSIDE}, *before, {"role": "user", "content": f"NOTES FROM THE PROJECT:\n{notes[:5500]}\n\nQUESTION: {question}"}]
    else:
        messages = chat_messages(question, data, guide, history)
    if not llm.lock.acquire(timeout=30):
        yield {"text": "The language model is still busy with another answer. Please ask again in a moment."}
    else:
        try:
            with closing(llm.stream(model, messages, chat=True)) as bits:
                for bit in bits:
                    shown = shown or bool(bit.strip())
                    yield {"text": bit}
            end["model"] = model
            if llm.cut_off:
                end["note"] = "The answer reached its length limit. Type \"continue\" for the rest."
        except (OSError, ValueError, http.client.HTTPException):
            end["note"] = "The language model stopped before it finished. Check that Ollama is running, or choose a smaller model."
        finally:
            llm.lock.release()
        if not shown:
            yield {"text": "The model did not write an answer. Please ask again."}
    yield {"end": end | {"seconds": round(time.monotonic() - t0, 1)}}


def look_inside(question: str, data: tuple | None, inside: Guide, bundle: dict, llm: LocalModel, model: str | None, last: str | None, history: list[dict]) -> Iterator[dict] | None:
    """An answer from the project's files and code, or None if the project guide or the loaded file answers it better."""
    from .inside import ABOUT_CODE, EXAMPLES as IDEAS, SHOW
    low, code = question.lower(), inside.code

    def say(text: str, sources: list[str], **more) -> Iterator[dict]:
        yield {"text": text}
        yield {"end": END | {"sources": sources, "exact": True} | more}

    if data and find_consumer(question, list(data[0].index)) is not None:
        return None
    file, piece = code.file(question), code.named(question)
    if re.search(r"\b(files|folders?|structure)\b", low) and not file and not re.search(r"\b(upload\w*|csv|excel|format)\b", low):
        row = next(r for r in inside.rows if r["title"].startswith("Which files"))
        return say(row["text"], [f"Project guide: {row['title']}"])
    if piece is None and file and not re.search(ABOUT_CODE, low.replace(file, "")):
        return say(code.card(file), [f"Project file: {file}"])
    if (piece or not file and re.search(ABOUT_CODE, low)) and (topic := inside.topic(question)):
        row, p = topic
        return say(f"{row['text']}\n\nThe code, from `{p.file}`:\n\n```python\n{p.code}\n```", [f"Project file: {p.file}, line {p.line}"], markdown=True)
    if piece is None and re.search(ABOUT_CODE, low):
        piece = code.find(question)
        if file and (piece is None or piece.file != file):
            return say(code.card(file), [f"Project file: {file}"])
    if piece is not None:
        source = [f"Project file: {piece.file}, line {piece.line}"]
        shown = {"title": f"{piece.name} in {piece.file}", "text": piece.code}
        if re.search(SHOW, low) or not model:
            return say(f"This is `{piece.name}` in `{piece.file}`" + (f": {piece.about}" if piece.about else ".") + f"\n\n```python\n{piece.code}\n```", source, markdown=True)
        notes = f"Code of {piece.name} in {piece.file}. {piece.about}\n```python\n{piece.code}\n```"
        return chat(question, data, inside, llm, model, history, notes, sources=source, code=shown)
    if choose(question, data, inside, bundle, last)["exact"] != NOTHING:
        return None
    follows = history and history[-1]["project"] and (len(terms(question)) <= 3 or re.search(r"\b(it|this|that|more|simple|simpler|again|example)\b", low))
    found = [r for r in inside.find(question) if r["fit"] >= 0.25]
    if not terms(question) and not follows:              # "explain this project"
        found = [r for r in inside.rows if r["title"].startswith(("What is this project", "How does the program work"))]
    if model and (found or follows):
        notes = history[-1]["a"] if follows else "\n\n".join(f"{r['title']}\n{r['text']}" for r in found)
        return chat(question, data, inside, llm, model, history, notes, sources=["The answer before this one"] if follows else [f"Project guide: {r['title']}" for r in found])
    if found:
        return say("\n\n".join(r["text"] for r in found), [f"Project guide: {r['title']}" for r in found], note="The language model is not running, so this is the text of the project guide.")
    return say(NOT_INSIDE, [], suggest=IDEAS)


def answer(question: str, data: tuple | None, guide: Guide, bundle: dict, llm: LocalModel, model: str | None, last: str | None = None,
           history: list[dict] | None = None, inside: Guide | None = None, only_project: bool = False) -> Iterator[dict]:
    """Events for the page: {"text": ...} pieces, then one {"end": ...} with sources and how the answer was made.
    `history` holds the earlier turns: {"q": question, "a": answer, "project": whether the program's facts answered it}.
    `only_project` is the option "This project": the question is about the project, its files or its code, never a general one."""
    t0, question, history = time.monotonic(), question.strip(), history or []
    if inside and (only_project or inside.code.file(question) or inside.code.named(question)):
        if (events := look_inside(question, data, inside, bundle, llm, model, last, history)) is not None:
            yield from events
            return
        guide = inside
    elif model and not about_project(question, data, guide, history):
        yield from chat(question, data, guide, llm, model, history)
        return
    got = choose(question, data, guide, bundle, last)
    if model and got["exact"] == NOTHING and not only_project:
        yield from chat(question, data, guide, llm, model, history)
        return
    end = END | {"facts": got["facts"], "sources": got["sources"], "consumer": got["consumer"], "suggest": got["suggest"], "exact": bool(got["exact"])}
    facts, shown = "\n".join(got["facts"]), 0
    if got["exact"]:
        yield {"text": got["exact"]}
    elif not model:
        yield {"text": facts}
        end["note"] = "The language model is not running, so these are the facts themselves."
    elif not llm.lock.acquire(timeout=30):
        yield {"text": facts}
        end["note"] = "The language model is busy with another answer, so these are the facts themselves."
    else:
        cid = got["consumer"]
        band, ids = (str(data[0].risk_band[cid]), (str(cid), short_id(cid))) if cid is not None else (None, ())
        cut, seen, gap = Sentences(), set(), [True]
        ask = question.strip()[:400]
        if cid is not None:                              # the program states the score itself, so it is always there and always right
            yield {"text": got["facts"][0] + " "}
            seen.add(" ".join(re.findall(r"\w+", got["facts"][0].lower())))
            ask += "\nThe score and the suspicion level are already shown. Do not repeat them. Say in 2 or 3 sentences what stands out in the consumption."

        def ok(piece: str) -> bool:
            key = " ".join(re.findall(r"\w+", piece.lower()))
            if not key or key in seen or key.startswith("i do not know"):       # the facts are on screen instead
                return False
            seen.add(key)
            hanging = gap[0] and re.match(r"\W*(this|that|these|those|therefore|however|it) (means?|suggests?|indicates?|shows?|is why)\b", piece, re.I)
            gap[0] = bool(hanging or wrong(piece, facts, band, ids))       # "This means ..." makes no sense when the sentence before it is gone
            end["removed"] += gap[0]
            return not gap[0]

        try:
            with closing(llm.stream(model, [{"role": "system", "content": RULES}, {"role": "user", "content": f"FACTS:\n{facts}\n\nQUESTION: {ask}"}])) as bits:
                for bit in bits:
                    for piece in cut.add(bit):
                        piece = trim(piece) if cid is not None else piece
                        if ok(piece):
                            shown += 1
                            yield {"text": piece}
            rest = trim(cut.rest) if cid is not None else cut.rest
            if re.search(r"[.!?][\"')]*\s*$", cut.rest) and ok(rest):           # a sentence cut off at the length limit is dropped
                shown += 1
                yield {"text": rest}
            end["model"] = model
        except (OSError, ValueError, http.client.HTTPException):
            end["note"] = "The language model stopped before it finished."
        finally:
            llm.lock.release()
        if not shown:
            yield {"text": "\n".join(got["facts"][1:]) if cid is not None else facts}
            end |= {"model": None, "note": (end["note"] or "The model did not write a usable answer.") + " These are the facts themselves."}
        elif cid is not None and "not proof" not in " ".join(seen):
            yield {"text": f"\n\n{NOT_PROOF}"}
    if got["advice"]:
        yield {"text": f"\n\nWhat to check: {got['advice']}"}
    yield {"end": end | {"seconds": round(time.monotonic() - t0, 1)}}

"""The inside of the project for the assistant: its files, its code and docs/inside_the_project.md.

The code is read from the files when the dashboard starts, so an answer always shows what the program really does.
"""
from __future__ import annotations

import ast
import json
import re
import textwrap
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .assistant import Guide, terms

FILES = ("app.py", "prepare_data.py", "train.py", "make_figures.py", "etd/data.py", "etd/features.py", "etd/models.py", "etd/risk.py",
         "etd/report.py", "etd/assistant.py", "etd/inside.py")
EXAMPLES = ["Which files are in the project?", "How does the program work step by step?", "Show the code of the risk score",
            "How does the code find sudden drops?", "Which settings does each model use?", "What changes did the teacher ask for?"]
LONG = 45                  # a longer function is cut at its blank lines, so the model gets the part that matters
WEIGHT = {"app.py": 0.6, "make_figures.py": 0.6, "etd/assistant.py": 0.5, "etd/inside.py": 0.5}      # the method itself comes before pages and drawings
NOT_CODE = r"\b(show|see|give|print|display|source|codes?|function|functions|method|class|script|file|files|python|line|lines|part|written|implemented|calculated|explain)\b"
SHOW = r"\b(show|see|give|print|display|open|write|paste)\b"
ABOUT_CODE = r"\b(code|codes|function|functions|method|script|implement\w*|programmed|coded)\b"


@dataclass
class Piece:
    file: str
    name: str              # the function or constant
    line: int
    code: str
    about: str             # first line of its description, or the comment it starts with
    count: Counter
    part: bool = False


def _words(text: str) -> list[str]:
    return terms(re.sub(r"[_./]", " ", text))


def _blocks(lines: list[str]) -> list[tuple[int, list[str]]]:
    """Cut a long function at blank lines and at comments that start with ---."""
    out, start = [], 0
    for i, l in enumerate(lines):
        if i > start and (not l.strip() and i - start >= 6 or l.strip().startswith("# ---")):
            out.append((start, lines[start:i]))
            start = i
    out.append((start, lines[start:]))
    return [(s, b) for s, b in out if any(x.strip() for x in b)]


class Code:
    def __init__(self, root: Path):
        self.about, self.pieces, self.text = {}, [], {}
        for f in FILES:
            if not (root / f).exists():
                continue
            text = self.text[f] = (root / f).read_text(encoding="utf-8")
            tree, lines = ast.parse(text), text.splitlines()
            self.about[f] = (ast.get_docstring(tree) or "").split("\n")[0]
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    first = min([node.lineno, *(d.lineno for d in node.decorator_list)]) - 1
                    about = (ast.get_docstring(node) or "").split("\n")[0]
                    self._add(f, node.name, first, lines[first:node.end_lineno], about)
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    names = [n.id for t in getattr(node, "targets", [getattr(node, "target", None)]) for n in ast.walk(t) if isinstance(n, ast.Name)]
                    if names:
                        self._add(f, names[0], node.lineno - 1, lines[node.lineno - 1:node.end_lineno], "", names)
        self.names = {p.name.lower(): p for p in reversed(self.pieces) if not p.part}

    def _add(self, file, name, first, lines, about, names=()):
        whole = Piece(file, name, first + 1, textwrap.dedent("\n".join(lines)), about, Counter(6 * _words(" ".join([name, *names])) + 3 * _words(about) + _words(file)))
        self.pieces.append(whole)
        if len(lines) > LONG:
            for start, block in _blocks(lines):
                said = " ".join(re.findall(r"#\s*(.+)", "\n".join(block)))
                self.pieces.append(Piece(file, name, first + start + 1, textwrap.dedent("\n".join(block)).strip("\n"), said[:120], Counter(4 * _words(said) + 2 * _words(name) + _words("\n".join(block))), True))

    def file(self, question: str) -> str | None:
        low = question.lower().replace("\\", "/")
        found = [f for f in self.text if re.search(rf"(?<![\w]){re.escape(f.split('/')[-1])}\b", low)]
        if not found and re.search(r"\b(dashboard|website|streamlit|web app)\b", low) and re.search(ABOUT_CODE, low):
            return "app.py"
        return next((f for f in found if f in low), found[0] if found else None)

    def named(self, question: str) -> Piece | None:
        """A function or constant written as in the code: risk_score, tune(), "function metrics"."""
        for w in re.findall(r"[A-Za-z_]\w*", question):
            p = self.names.get(w.lower())
            if p and ("_" in w.strip("_") or re.search(rf"\b{w}\(|\bfunction {w}\b|\b{w} function\b|`{w}`", question, re.I)):
                return p
        return None

    def find(self, question: str) -> Piece | None:
        ask = _words(re.sub(NOT_CODE, " ", question.lower()))
        if not ask:
            return None
        rarity = {t: 1 / (1 + sum(t in p.count for p in self.pieces)) ** 0.5 for t in ask}

        def score(p: Piece) -> float:
            s = sum(rarity[t] * p.count[t] / (p.count[t] + 2) for t in ask)
            s *= WEIGHT.get(p.file, 1)
            size, name = len(p.code.splitlines()), _words(p.name)
            if size <= 2 or not p.part and size > LONG:          # a bare constant explains little; a whole long function is too much
                s *= 0.6
            return s * (1.8 if not p.part and size > 2 and len(name) > 1 and set(name) <= set(ask) else 1)
        best = max(self.pieces, key=score)
        return best if sum(rarity[t] for t in ask if best.count[t]) >= 0.5 * sum(rarity.values()) else None

    def card(self, file: str) -> str:
        parts = [f"- {p.name}: {p.about}" if p.about else f"- {p.name}" for p in self.pieces if p.file == file and not p.part and re.match(r"\s*(@|def |class )", p.code)]
        return "\n".join([f"{file}: {self.about[file]}", *(["Its parts:", *parts] if parts else [])])


def inside_values(results: dict, root: Path) -> dict[str, str]:
    s, res = results["summary"], root / "results"
    comp = results["model_comparison"]
    log, best = (json.loads((res / f"{n}.json").read_text()) for n in ("cleaning_log", "best_params"))
    abl, imp = pd.read_csv(res / "feature_ablation.csv").set_index("features").pr_auc_mean, pd.read_csv(res / "feature_group_importance.csv")
    steps = (("removed_no_readings", "consumers without any reading removed"), ("removed_conflicting_labels", "identical consumers with contradicting labels removed"),
             ("removed_duplicates", "other exact duplicates removed"), ("removed_short_history", "consumers with fewer than 6 usable months removed"),
             ("set_aside_never_used", "connections with zero use in every month set aside"), ("spikes_capped", "impossible daily readings capped"))
    return {"settings": "\n".join(f"- {m}: " + ", ".join(f"{k} = {v}" for k, v in p.items()) for m, p in best.items()),
            "t_high": f"{s['t_high']:.2f}", "t_medium": f"{s['t_medium']:.2f}", "raw": f"{log['consumers_raw']:,}", "clean": f"{log['consumers_clean']:,}",
            "clean_theft": f"{log['theft_clean']:,}", "cleaning": "\n".join(f"- {log[k]:,} {t}" for k, t in steps),
            "results": "\n".join(f"- {r.model}: accuracy {r.accuracy:.3f}, precision {r.precision:.3f}, recall {r.recall:.3f}, F1 {r.f1:.3f}, ROC-AUC {r.roc_auc:.3f}, PR-AUC {r.pr_auc:.3f}"
                                 for r in comp.itertuples()),
            "cut_low": f"{s['use_cuts'][0]:.0f}", "cut_high": f"{s['use_cuts'][1]:.0f}",
            "core": f"{abl['Core features only']:.3f}", "all": f"{abl['All features']:.3f}",
            "importance": "\n".join(f"- {r.feature_group}: {r.pr_auc_loss:.3f}" for r in imp.itertuples()),
            **{f"ci_{k}": "{:.2f} to {:.2f}".format(*s["test_ci95"][k]) for k in ("roc_auc", "f1")}, "ci_roc": "{:.2f} to {:.2f}".format(*s["test_ci95"]["roc_auc"])}


class Inside(Guide):
    """Everything in assistant_guide.md and inside_the_project.md, plus the code."""

    def __init__(self, root: Path, values: dict[str, str], results: dict):
        super().__init__(root / "docs" / "assistant_guide.md", values | inside_values(results, root), root / "docs" / "inside_the_project.md")
        self.code = Code(root)
        self.topics = {}                                 # "Code: function / part" at the end of a piece: the code it explains
        for r in self.rows:
            if m := re.search(r"\s*Code: (\w+)(?: / (.+))?$", r["text"]):
                r["text"] = r["text"][: m.start()]
                self.topics[r["title"]] = (r, next(p for p in self.code.pieces if p.name == m[1] and p.part == bool(m[2]) and (m[2] or "") in p.about))

    def topic(self, question: str) -> tuple[dict, Piece] | None:
        """A part of the code with a written explanation, if the question is about one."""
        if named := self.code.named(question):
            return next((t for t in self.topics.values() if t[1] is named), None)
        ask = set(_words(re.sub(NOT_CODE, " ", question.lower())))
        best = max(self.topics.values(), key=lambda t: len(ask & set(_words(t[0]["title"]))))
        return best if ask and len(ask & set(_words(best[0]["title"]))) >= 0.7 * len(ask) else None

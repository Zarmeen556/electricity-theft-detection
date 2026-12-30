"""Electricity Theft Detection dashboard.   Run with:  streamlit run app.py"""
from __future__ import annotations

import io
import json
import re
from contextlib import closing
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from etd.assistant import CHAT_EXAMPLES, END, EXAMPLES, SUGGESTED_MODEL, Guide, LocalModel, answer, guide_values
from etd.data import read_consumption
from etd.features import FEATURES
from etd.inside import EXAMPLES as INSIDE_EXAMPLES
from etd.inside import Inside
from etd.models import BANDS, MODEL_NAMES, USE_GROUPS, metrics
from etd.report import NOTE, excel_report, report_table
from etd.risk import HIGH_FROM, MEDIUM_FROM, NO_USE, TOO_SHORT, score_consumers, score_drivers

ROOT = Path(__file__).parent
RES = ROOT / "results"
SAMPLE = ROOT / "data" / "sample_consumers.csv"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BAND_BADGE = {"High": ("red", ":material/priority_high:"), "Medium": ("orange", ":material/warning:"),
              "Low": ("green", ":material/check:")}

st.set_page_config(page_title="Electricity theft detection", page_icon=":material/bolt:", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "model.joblib")


@st.cache_data
def load_results():
    names = ("model_comparison", "cross_validation", "use_group_results", "risk_bands", "risk_bands_by_use_group",
             "feature_ablation", "feature_group_importance")
    return {n: pd.read_csv(RES / f"{n}.csv") for n in names} | {"summary": json.loads((RES / "summary.json").read_text())}


@st.cache_resource
def load_assistant():
    values = guide_values(load_results())
    return LocalModel(), Guide(ROOT / "docs" / "assistant_guide.md", values), Inside(ROOT, values, load_results())


@st.cache_data(ttl=15, show_spinner=False)
def installed_models():
    return load_assistant()[0].models()


def language_model():
    """The model chosen on the question page, or the first one installed."""
    names = installed_models()
    return st.session_state.get("model") if st.session_state.get("model") in names else next(iter(names), None)


@st.cache_data(show_spinner="Cleaning the data and scoring consumers...", max_entries=3)
def analyse(content: bytes, name: str):
    buf = io.BytesIO(content)
    raw = pd.read_excel(buf) if name.lower().endswith((".xlsx", ".xls")) else pd.read_csv(buf)
    monthly, labels, notes = read_consumption(raw)
    return monthly, labels, notes, score_consumers(monthly, load_model())


def current():
    """The data set in use, or None if it cannot be read. Starts with the sample, so every page shows results at once."""
    data = st.session_state.setdefault("data", (SAMPLE.read_bytes(), SAMPLE.name))
    try:
        return (*analyse(*data), data[1])
    except ValueError as e:
        st.error(str(e), icon=":material/error:")
    except Exception:
        st.error("This file could not be read. Save it as CSV or Excel (.xlsx) and try again.", icon=":material/error:")
    return None


def bars(df, x, series, alt, fmt="%.2f", height=320, ymax=None, colors=None):
    """Grouped bars with a legend when there is more than one series."""
    st.echarts_chart({
        **({"legend": {"top": 0}} if len(series) > 1 else {}),
        "tooltip": {"trigger": "axis", "valueFormatter": fmt},
        "grid": {"left": 8, "right": 8, "top": 40, "bottom": 8, "containLabel": True},
        "dataset": {"source": df[[x, *series]]},
        "xAxis": {"type": "category", "axisLabel": {"interval": 0, "width": 90, "overflow": "break"}},
        "yAxis": {"type": "value", "axisLabel": {"formatter": fmt}, **({"max": ymax} if ymax else {})},
        "series": [{"type": "bar", "name": s, "encode": {"x": x, "y": s}, "barMaxWidth": 26,
                    "color": (colors or [BLUE, ORANGE, AQUA])[i],
                    **({"label": {"show": True, "position": "top", "formatter": fmt}} if len(series) == 1 else {})}
                   for i, s in enumerate(series)],
    }, height=height, alt=alt)


def plain(text):
    """Show answer text as written: an uploaded consumer ID must not turn into a link, an image or formatting."""
    return re.sub(r"([\\`*_\[\]<>$#|~])", r"\\\1", text).replace("\n", "  \n")


def rich(text):
    """Show a chat answer with its formatting and code. Prices such as $5 must not turn into formulas, and no picture is loaded from the internet."""
    parts = re.split(r"(```.*?(?:```|$)|`[^`\n]+`)", text, flags=re.S)
    for i in range(0, len(parts), 2):
        t = re.sub(r"(?<!\\)\$(?=\d)", r"\\$", parts[i]).replace("![", "[")
        parts[i] = re.sub(r"\\[()]", "$", re.sub(r"\\[\[\]]", "$$", t))
    return "".join(parts)


def show_answer(text, end):
    return rich(text) if end["markdown"] else plain(text)


def show_source(end):
    if end["note"]:
        st.caption(f":material/info: {end['note']}")
    if end["model"] and not end["project"]:
        st.caption(plain(f"General answer by {end['model']} on this computer in {end['seconds']:.0f} s. It is not checked and can be wrong."))
    if end["sources"]:
        how = "exact answer, no AI" if end["exact"] or not end["model"] else f"written by {end['model']} on this computer in {end['seconds']:.0f} s"
        how += "; not checked, so compare it with the project" if end["unchecked"] else ""
        cut = f"; {end['removed']} sentence(s) removed because they did not match the facts" if end["removed"] else ""
        st.caption(plain(f"{'; '.join(end['sources'])} ({how}{cut})"))
        if end["code"]:
            with st.expander(f"Code: {plain(end['code']['title'])}"):
                st.code(end["code"]["text"], language="python")
        if end["model"] and end["facts"]:
            with st.expander("Facts the answer is based on"):
                st.markdown("\n".join(f"- {plain(f)}" for f in end["facts"]))


def write_answer(question, data, last=None, history=(), turn=None, only_project=False):
    """Stream one answer into the page. `turn` is filled in as the text arrives, so an answer that is stopped half-way is kept."""
    llm, guide, inside = load_assistant()
    turn = {} if turn is None else turn
    turn |= {"a": "", "end": END | {"note": "Stopped before the answer was finished."}}
    box = st.empty()
    box.caption("Thinking... The first answer takes longer, because the model has to load.")
    with closing(answer(question, data, guide, load_model(), llm, language_model(), last, list(history), inside, only_project)) as events:
        for e in events:
            if "end" in e:
                turn["end"] = e["end"]
            else:
                turn["a"] += e["text"]
                box.markdown(plain(turn["a"]))
    box.markdown(show_answer(turn["a"], turn["end"]))
    show_source(turn["end"])


# ------------------------------------------------------------------ pages
def page_detect():
    st.title("Find suspicious consumers", anchor=False)
    st.caption("A risk score and a Low, Medium or High suspicion level for each consumer.")
    with st.expander("Use your own file", icon=":material/upload_file:"):
        file = st.file_uploader("Consumption file (CSV or Excel)", type=["csv", "xlsx", "xls"], key="upload",
                                help="One row per consumer with a column per month (2024-01, 2024-02, ...) or per day; "
                                     "or three columns: consumer_id, month, kwh.")
        with st.container(horizontal=True, vertical_alignment="center"):
            use_sample = st.button("Use sample data", icon=":material/dataset:")
            st.download_button("Download sample file", SAMPLE.read_bytes(), "sample_consumers.csv", "text/csv",
                               icon=":material/download:", type="tertiary")
    if use_sample:
        st.session_state.data = (SAMPLE.read_bytes(), SAMPLE.name)
    elif file is not None and st.session_state.get("seen_upload") != file.file_id:
        st.session_state.data, st.session_state.seen_upload = (file.getvalue(), file.name), file.file_id

    got = current()
    if got is None:
        return
    monthly, labels, notes, scored, name = got
    counts = scored.risk_band.value_counts()
    st.subheader(f"Results for {name}", anchor=False)
    if name == SAMPLE.name:
        st.caption("This is the sample: real consumers the model never trained on. To check other consumers, open Use your own file above.")
    st.caption(f"{len(scored):,} consumers, {monthly.columns[0]} to {monthly.columns[-1]}. {NOTE}")
    for n in notes:
        st.caption(f":material/info: {n}")
    with st.container(horizontal=True):
        for b in reversed(BANDS):
            st.metric(f"{b} suspicion", f"{counts.get(b, 0):,}", border=True,
                      help={"High": f"Score {HIGH_FROM} or more: inspect first.",
                            "Medium": f"Score {MEDIUM_FROM} to {HIGH_FROM}: check if capacity allows.",
                            "Low": f"Score under {MEDIUM_FROM}."}[b])
        st.metric(NO_USE, f"{counts.get(NO_USE, 0):,}", border=True,
                  help="Every reading is zero. The model does not score these; check whether the connection is active.")
        st.metric(TOO_SHORT, f"{counts.get(TOO_SHORT, 0):,}", border=True, help="Fewer than 6 usable months.")

    st.subheader("Inspection list", anchor=False)
    with st.container(horizontal=True, vertical_alignment="bottom"):
        bands = st.pills("Suspicion level", ["High", "Medium", "Low", NO_USE, TOO_SHORT], selection_mode="multi",
                         default=["High", "Medium"], key="bands")
        groups = st.pills("Consumer type", USE_GROUPS, selection_mode="multi", key="groups")
        find = st.text_input("Consumer ID contains", key="find")
    view = scored[scored.risk_band.isin(bands or [*BANDS, NO_USE, TOO_SHORT])]
    if groups:
        view = view[view.use_group.isin(groups)]
    if find:
        view = view[view.index.str.contains(find, case=False, regex=False)]
    if view.empty:
        st.info("No consumers match these filters.")
        return
    table = report_table(view)
    st.dataframe(table, hide_index=True, height=420, alt="Consumers sorted by risk score", column_config={
        "Risk score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
        "Largest drop": st.column_config.NumberColumn(format="percent"),
        **{c: st.column_config.NumberColumn(format="%.0f") for c in table.columns if "kWh" in c},
        "What stands out": st.column_config.TextColumn(width="large")})
    with st.container(horizontal=True):
        st.download_button(f"Excel report ({len(view):,} consumers)", lambda: excel_report(view, scored, name, load_model()["name"]),
                           "inspection_report.xlsx", icon=":material/download:", type="primary")
        st.download_button("CSV", lambda: table.to_csv(index=False).encode("utf-8-sig"), "inspection_list.csv", "text/csv",
                           icon=":material/download:")

    if labels is not None and labels.notna().any():
        both = scored.assign(y=labels.reindex(scored.index))
        both = both[both.y.notna() & both.risk_score.notna()]
        if both.y.nunique() == 2:
            m = metrics(both.y.astype(int), both.risk_score, HIGH_FROM)
            with st.expander("This file has theft labels: compare them with the scores"):
                with st.container(horizontal=True):
                    st.metric("High-suspicion consumers that are theft", f"{m['precision']:.0%}", border=True)
                    st.metric("Theft cases rated High", f"{m['recall']:.0%}", border=True)
                    st.metric("ROC-AUC", f"{m['roc_auc']:.2f}", border=True)


def need_data():
    got = current()
    if got is None:
        st.info("Load a file first on the Find suspicious consumers page.", icon=":material/upload_file:")
        st.page_link(PAGES["detect"], label="Go to upload", icon=":material/arrow_back:")
    return got


def page_consumer():
    st.title("Look at one consumer", anchor=False)
    if (got := need_data()) is None:
        return
    monthly, _, _, scored, _ = got
    label = {i: f"{i[:20]}  ({r.risk_band}" + (f", {r.risk_score:.1f})" if pd.notna(r.risk_score) else ")") for i, r in
             scored[["risk_band", "risk_score"]].iterrows()}
    cid = st.selectbox("Consumer (highest risk first)", scored.index, format_func=label.get, key="consumer")
    r, use = scored.loc[cid], monthly.loc[cid]
    st.session_state.last_consumer = cid
    with st.container(horizontal=True, vertical_alignment="center"):
        if r.risk_band in BAND_BADGE:
            color, icon = BAND_BADGE[r.risk_band]
            st.badge(f"{r.risk_band} suspicion, score {r.risk_score:.1f} of 100", color=color, icon=icon)
            st.badge(str(r.use_group), color="gray")
        else:
            st.badge(r.risk_band, color="gray", icon=":material/help:")
    st.markdown(f"**What stands out:** {r.reasons}.")
    if pd.notna(r.risk_score) and st.button("Explain in plain words", icon=":material/chat:", help="A short explanation for an inspector, written on this computer."):
        with st.container(border=True):
            write_answer("Why does this consumer have this score, and what should an inspector check?", (scored, monthly), cid)

    with st.card("Monthly consumption", caption="kWh per month; gaps are months without usable readings"):
        chart = pd.DataFrame({"month": use.index, "Consumption": use.to_numpy()})
        mark = {"markLine": {"symbol": "none", "data": [{"xAxis": r.biggest_drop_month}],
                             "label": {"formatter": f"-{r.biggest_drop_pct:.0%}"}}} if r.biggest_drop_pct >= 0.5 and r.biggest_drop_month else {}
        st.echarts_chart({
            "tooltip": {"trigger": "axis", "valueFormatter": "%,.0f kWh"},
            "grid": {"left": 8, "right": 24, "top": 32, "bottom": 8, "containLabel": True},
            "dataset": {"source": chart}, "xAxis": {"type": "category"}, "yAxis": {"type": "value"},
            "series": [{"type": "line", "name": "Consumption", "color": BLUE, "symbolSize": 7, "connectNulls": False, **mark}],
        }, height=320, alt=f"Monthly consumption, average {r.avg_kwh:.0f} kWh")

    if pd.notna(r.risk_score) and (push := score_drivers(r, load_model())) is not None:
        with st.card("What moved the score", caption="Orange raises suspicion, blue lowers it; longer bars matter more"):
            t = pd.DataFrame({"group": push.index, "Raises": push.clip(lower=0).to_numpy(), "Lowers": push.clip(upper=0).to_numpy()})
            st.echarts_chart({
                "legend": {"top": 0}, "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
                "grid": {"left": 8, "right": 24, "top": 32, "bottom": 8, "containLabel": True},
                "dataset": {"source": t}, "xAxis": {"type": "value"},
                "yAxis": {"type": "category", "axisLine": {"show": False}, "axisTick": {"show": False}, "axisLabel": {"margin": 12}},
                "series": [{"type": "bar", "name": n, "stack": "s", "encode": {"x": n, "y": "group"}, "color": c, "barMaxWidth": 16}
                           for n, c in (("Raises", ORANGE), ("Lowers", BLUE))]}, height=60 + 32 * len(t),
                alt="Feature groups that raised or lowered this consumer's score")

    left, right = st.columns(2)
    with left.card("Summer and winter", caption="Average kWh per month by season"):
        s = pd.DataFrame({"season": ["Summer (Jun-Aug)", "Winter (Dec-Feb)", "All months"],
                          "kWh": [r.summer_kwh, r.winter_kwh, r.avg_kwh]}).dropna()
        bars(s, "season", ["kWh"], "Average use by season", "%,.0f", 260)
    with right.card("Key figures", caption="From this consumer's own history"):
        facts = [("Average month", f"{r.avg_kwh:,.0f} kWh"), ("Highest month", f"{r.highest_kwh:,.0f} kWh"),
                 ("Lowest month", f"{r.lowest_kwh:,.0f} kWh"), ("Zero-consumption months", f"{r.zero_months:.0f}"),
                 ("Sudden drops (50% or more)", f"{r.sudden_drops:.0f}"),
                 ("Largest drop", f"{r.biggest_drop_pct:.0%}" + (f" in {r.biggest_drop_month}" if r.biggest_drop_month else "")),
                 ("Months of data", f"{r.months_seen:.0f}")]
        st.dataframe(pd.DataFrame(facts, columns=["Measure", "Value"]), hide_index=True, height=285, alt="Key figures")


def page_patterns():
    st.title("Consumption patterns", anchor=False)
    if (got := need_data()) is None:
        return
    monthly, _, _, scored, _ = got
    by = st.segmented_control("Compare by", ["Suspicion level", "Consumer type"], default="Suspicion level", required=True, key="by")
    col, order = ("risk_band", BANDS) if by == "Suspicion level" else ("use_group", USE_GROUPS)
    colors = [BLUE, ORANGE, AQUA]
    ok = scored[scored.risk_score.notna()]
    order = [o for o in order if (ok[col] == o).any()]
    rel = monthly.loc[ok.index].div(ok.avg_kwh, axis=0)
    with st.card("Typical month compared with each consumer's own average",
                 caption="Median; 1.0 means an average month. Shows shape, so small and large consumers can be compared"):
        t = pd.DataFrame({o: rel[ok[col] == o].median() for o in order}).rename_axis("month").reset_index()
        st.echarts_chart({
            "legend": {"top": 0}, "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
            "grid": {"left": 8, "right": 24, "top": 40, "bottom": 8, "containLabel": True},
            "dataset": {"source": t}, "xAxis": {"type": "category"}, "yAxis": {"type": "value"},
            "series": [{"type": "line", "name": o, "encode": {"x": "month", "y": o}, "showSymbol": False, "color": colors[i]}
                       for i, o in enumerate(order)]}, height=340, alt="Median relative monthly use per group")
    left, right = st.columns(2)
    with left.card("Summer and winter use", caption="Median of consumers' seasonal averages, kWh per month"):
        t = ok.groupby(col, observed=True)[["summer_kwh", "winter_kwh"]].median().reindex(order).rename(
            columns={"summer_kwh": "Summer", "winter_kwh": "Winter"}).rename_axis("group").reset_index()
        t["group"] = t["group"].astype(str)
        bars(t, "group", ["Summer", "Winter"], "Summer and winter use per group", "%,.0f", 300, colors=[ORANGE, BLUE])
    with right.card("Warning signs", caption="Share of consumers with each sign"):
        t = pd.DataFrame({"sign": ["Zero month", "Sudden drop"],
                          **{o: [(ok[ok[col] == o].zero_months > 0).mean(), (ok[ok[col] == o].sudden_drops > 0).mean()] for o in order}})
        bars(t, "sign", order, "Share of consumers with each warning sign", "percent", 300)


def page_models():
    st.title("How well does it work?", anchor=False)
    R = load_results()
    s, comp, bands = R["summary"], R["model_comparison"], R["risk_bands"].set_index("risk_band")
    best = comp.set_index("model").loc[s["best_model"]]
    st.caption(f"Measured on {s['n_test']:,} State Grid Corporation of China consumers the models never saw. "
               f"{s['theft_rate']:.1%} of consumers are labelled as theft. The app uses **{s['best_model']}**.")
    with st.container(horizontal=True):
        st.metric("ROC-AUC", f"{best.roc_auc:.2f}", border=True, help="0.5 is guessing, 1.0 is perfect ranking.")
        st.metric("Precision", f"{best.precision:.0%}", border=True, help="Of consumers rated High, the share that are labelled theft.")
        st.metric("Recall", f"{best.recall:.0%}", border=True, help="Of labelled theft cases, the share rated High.")
        st.metric("F1-score", f"{best.f1:.2f}", border=True)
        st.metric("Theft caught in Medium + High", f"{bands.loc[['Medium', 'High'], 'share_of_theft'].sum():.0%}", border=True,
                  help=f"By checking {bands.loc[['Medium', 'High'], 'share_of_consumers'].sum():.0%} of consumers.")
    tabs = st.tabs(["Models", "Consumer types", "Risk levels", "Features"])
    with tabs[0]:
        st.markdown("Five supervised models learn from labelled cases. **Isolation Forest** never sees a label; it only looks for unusual consumers.")
        t = comp.rename(columns={"roc_auc": "ROC-AUC", "f1": "F1-score", "model": "Model"})
        bars(t, "Model", ["ROC-AUC", "F1-score"], "ROC-AUC and F1 by model", "%.2f", 340, 1)
        st.dataframe(comp[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "precision_top5pct", "tp", "fp", "fn", "tn"]]
                     .rename(columns={"model": "Model", "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1",
                                      "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "precision_top5pct": "Precision in top 5%",
                                      "tp": "Theft caught", "fp": "False alarms", "fn": "Theft missed", "tn": "Normal cleared"}).round(3),
                     hide_index=True, alt="Test results per model")
        st.caption(f"Accuracy is misleading here: calling every consumer normal would score {1 - s['theft_rate']:.0%} and catch nobody.")
    with tabs[1]:
        a, b = s["use_cuts"]
        st.markdown(f"Low use is under {a:,.0f} kWh a month, medium is {a:,.0f} to {b:,.0f}, high is over {b:,.0f} (equal thirds of the training consumers).")
        model = st.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(s["best_model"]), key="group_model")
        g = R["use_group_results"].query("model == @model").rename(columns={"use_group": "Consumer type", "precision": "Precision", "recall": "Recall", "f1": "F1"})
        bars(g, "Consumer type", ["Precision", "Recall", "F1"], "Results by consumer type", "%.2f", 320, 1)
        st.dataframe(g[["Consumer type", "consumers", "theft_rate", "roc_auc", "Precision", "Recall", "F1", "false_alarm_rate"]].rename(columns={
            "consumers": "Consumers", "theft_rate": "Theft rate", "roc_auc": "ROC-AUC", "false_alarm_rate": "False alarm rate"}).round(3),
            hide_index=True, alt="Results by consumer type")
    with tabs[2]:
        t = bands.loc[["Low", "Medium", "High"]].reset_index()
        t["Labelled theft"] = t.theft_rate
        bars(t.rename(columns={"risk_band": "Risk level"}), "Risk level", ["Labelled theft"], "Theft rate per risk level", "percent", 300)
        st.caption("Share of consumers in each risk level that are labelled theft, on the test set.")
        st.dataframe(t[["risk_band", "consumers", "theft", "theft_rate", "share_of_consumers", "share_of_theft"]].rename(columns={
            "risk_band": "Risk level", "consumers": "Consumers", "theft": "Theft cases", "theft_rate": "Theft rate",
            "share_of_consumers": "Share of consumers", "share_of_theft": "Share of all theft"}), hide_index=True, alt="Risk levels",
            column_config={c: st.column_config.NumberColumn(format="percent") for c in ("Theft rate", "Share of consumers", "Share of all theft")})
    with tabs[3]:
        t = R["feature_ablation"][["features", "pr_auc_mean"]].rename(columns={"features": "Features", "pr_auc_mean": "PR-AUC"})
        bars(t, "Features", ["PR-AUC"], "PR-AUC as feature groups are added", "%.3f", 340)
        st.caption("Cross-validated PR-AUC (XGBoost) when each requested feature group is added to the core features.")
        st.dataframe(pd.DataFrame([(g, d) for g, d in FEATURES.values()], columns=["Group", "Feature"]), hide_index=True, alt="Feature list")


SCOPES = ["Anything", "This project"]


def page_ask():
    st.title("Ask a question", anchor=False)
    scope = st.segmented_control("What do you want to ask about?", SCOPES, default=st.session_state.get("scope", SCOPES[0]), required=True,
                                 help="This project: its files, code, settings, results and the loaded consumers. Anything: every other topic too.")
    st.session_state.scope, only_project = scope, scope == SCOPES[1]
    st.caption("Questions about the inside of this project: its files, code, settings, steps, results and consumers. Answers come from the project itself." if only_project else
               "General questions, code or writing, or a question about the consumers and this project. The model runs on this computer, without internet.")
    got = current()
    data = (got[3], got[0]) if got else None
    names, model = installed_models(), language_model()
    if names:
        st.session_state.model = st.selectbox("Language model", names, index=names.index(model), width=320, help="All chat models installed in Ollama on this computer. "
                                              "To add one, run for example `ollama pull qwen3:4b` in a terminal and reload this page.")
    if model is None:
        with st.expander("Written answers are off: the language model is not running", icon=":material/info:"):
            st.markdown(f"""You still get exact facts about the file and the project. To ask anything else:

1. Install Ollama from [ollama.com/download](https://ollama.com/download).
2. Open a terminal and run `ollama pull {SUGGESTED_MODEL}` (about 2 GB, once).
3. Come back to this page. No account or key is needed, and consumer data stays on this computer.""")
    if data is None:
        st.info("No file is loaded, so only questions about the project can be answered.", icon=":material/upload_file:")
        st.page_link(PAGES["detect"], label="Go to upload", icon=":material/arrow_back:")
    chat = st.session_state.setdefault("chat", [])
    for m in chat:
        st.chat_message("user").markdown(plain(m["q"]))
        with st.chat_message("assistant"):
            st.markdown(show_answer(m["a"], m["end"]))
            show_source(m["end"])
    slot = st.container()
    ideas = INSIDE_EXAMPLES if only_project else EXAMPLES[:3] + CHAT_EXAMPLES if names else EXAMPLES
    if chat and chat[-1]["scope"] == scope:              # examples come back when the option is changed
        ideas = chat[-1]["end"]["suggest"]
    picked = None
    if ideas:
        with st.container(horizontal=True):
            for e in ideas:
                if st.button(e, key=f"ask_{len(chat)}_{e}"):
                    picked = e
    if chat and st.button("Clear the conversation", icon=":material/delete:", type="tertiary"):
        chat.clear()
        st.rerun()
    if question := (st.chat_input("Ask about this project" if only_project else "Ask anything", max_chars=4000) or picked):
        with slot:
            st.chat_message("user").markdown(plain(question))
            with st.chat_message("assistant"):
                history = [{"q": m["q"], "a": m["a"], "project": m["end"]["project"]} for m in chat if m["a"]]
                chat.append(turn := {"q": question, "a": "", "end": END, "scope": scope})
                area = st.container()
                if names:                                # any click reruns the page, which stops the answer; the text so far is kept
                    st.button("Stop", icon=":material/stop_circle:", type="tertiary")
                with area:
                    write_answer(question, data, st.session_state.get("last_consumer"), history, turn, only_project)
        if turn["end"]["consumer"] is not None:
            st.session_state.last_consumer = turn["end"]["consumer"]
        st.rerun()


def page_about():
    st.title("About this system", anchor=False)
    s = load_results()["summary"]
    st.markdown(f"""
This tool ranks electricity consumers by how closely their monthly consumption resembles labelled theft cases, so inspectors can start with the most suspicious ones.

**What it does.** It cleans the readings, measures {len(FEATURES)} features (sudden drops, zero-consumption months, highest and lowest use, summer and winter patterns, trends), and scores each consumer from 0 to 100 with an {s['best_model']} model.

**Questions.** The Ask a question page is a chat with a language model on this computer. Questions about the file or the project are answered from facts the program selects. With the option *This project*, the page also explains the project's own files and code. Any other question is answered freely by the model and is not checked. The model does not set the risk score.

**Risk levels.** Low is under {MEDIUM_FROM}, Medium is {MEDIUM_FROM} to {HIGH_FROM}, High is {HIGH_FROM} or more. The score ranks consumers; it is not a probability of theft.

**Data.** Trained on the public State Grid Corporation of China dataset: 42,372 consumers, January 2014 to October 2016 (Zheng et al., 2018).

**Limits**
- A high score is a reason to inspect, not proof. People move out, install solar panels or close a business.
- The model learned from Chinese consumers. Before using it for a Pakistani distribution company, retrain it on that company's own inspection results.
- Theft that has gone on since before the first month leaves no visible change and is hard to find from consumption alone.
""")


PAGES = {
    "detect": st.Page(page_detect, title="Find suspicious consumers", icon=":material/search:", default=True),
    "consumer": st.Page(page_consumer, title="Look at one consumer", icon=":material/person_search:"),
    "patterns": st.Page(page_patterns, title="Consumption patterns", icon=":material/show_chart:"),
    "ask": st.Page(page_ask, title="Ask a question", icon=":material/chat:"),
    "models": st.Page(page_models, title="How well does it work?", icon=":material/fact_check:"),
    "about": st.Page(page_about, title="About", icon=":material/info:"),
}
st.navigation(list(PAGES.values())).run()

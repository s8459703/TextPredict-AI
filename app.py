"""TextPredict AI — Nebula + Nexus UI. Uses the existing src modules."""
import hashlib
import html
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.autocomplete import Autocomplete
from src.autocorrect import Autocorrect
from src.feedback import save_feedback, load_feedback, feedback_summary, algorithm_summary

st.set_page_config(page_title="TextPredict AI", page_icon="✦", layout="wide",
                   initial_sidebar_state="expanded")

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "processed"
OUT = BASE / "outputs"
CSS = BASE / "assets" / "style.css"
if CSS.exists():
    st.markdown("<style>" + CSS.read_text(encoding="utf-8") + "</style>",
                unsafe_allow_html=True)

PAGES = {
    "Overview": "◈", "Autocomplete": "⌁", "Autocorrect": "✓",
    "Next Word Prediction": "↗", "Dataset Analytics": "▥",
    "Algorithm Evaluation": "◫", "User Feedback": "◎", "About Project": "ⓘ"
}
COLORS = ["#A78BFA", "#38BDF8", "#34D399", "#FBBF24", "#F472B6", "#818CF8"]

@st.cache_resource
def load_models():
    return Autocomplete(), Autocorrect()

@st.cache_data
def load_data():
    df = pd.read_csv(DATA / "cleaned_text.csv", keep_default_na=False)
    freq = pd.read_csv(DATA / "word_frequency.csv", keep_default_na=False)
    df["word_count"] = df["text"].astype(str).str.split().str.len()
    freq["word_length"] = freq["word"].astype(str).str.len()
    return df, freq

def esc(value):
    return html.escape(str(value))

def heading(title, subtitle, eyebrow=""):
    st.markdown(f'<div class="page-heading"><div class="eyebrow">{esc(eyebrow)}</div>'
                f'<h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>',
                unsafe_allow_html=True)

def hero():
    st.markdown("""
    <div class="hero">
      <div class="orbit orbit-one"></div><div class="orbit orbit-two"></div>
      <div class="hero-body"><div class="eyebrow">TEXT INTELLIGENCE / WORKSPACE</div>
      <h1>Language, <span>reimagined.</span></h1>
      <p>Explore language patterns, complete words, correct spelling and
      predict what comes next.</p></div>
      <div class="hero-mark" aria-hidden="true">✦</div>
    </div>
    """, unsafe_allow_html=True)

def label(text):
    st.markdown(f'<div class="section-label">{esc(text)}</div>', unsafe_allow_html=True)

def chart(fig):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#CBD5E1", family="Arial"),
                      margin=dict(l=12, r=16, t=55, b=20), colorway=COLORS,
                      title_font=dict(size=17, color="#F1F5F9"), legend_title_text="")
    fig.update_xaxes(gridcolor="rgba(148,163,184,.12)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,.12)", zeroline=False)
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

def word_chart(freq, n=12):
    fig = px.bar(freq.nlargest(n, "frequency").sort_values("frequency"),
                 x="frequency", y="word", orientation="h", title="Most frequent words",
                 labels={"frequency": "Occurrences", "word": ""},
                 color="frequency", color_continuous_scale=["#38316E", "#A78BFA", "#38BDF8"])
    fig.update_layout(coloraxis_showscale=False)
    chart(fig)

def csv_button(label_text, frame, filename, key):
    st.download_button(label_text, frame.to_csv(index=False).encode("utf-8"),
                       file_name=filename, mime="text/csv", key=key)

def timed(function, *args, **kwargs):
    start = time.perf_counter()
    result = function(*args, **kwargs)
    return result, (time.perf_counter() - start) * 1000

def go(page):
    st.session_state["page"] = page

def signature(*values):
    return hashlib.sha256(repr(values).encode("utf-8")).hexdigest()[:16]

def pick(key, value):
    st.session_state[key] = value

def suggestion_list(suggestions, key, scores=None, score_label=""):
    """Clickable choices; the chosen suggestion is returned."""
    if not suggestions:
        st.info("No suggestions found. Try a different input.")
        return None
    if st.session_state.get(key) not in suggestions:
        st.session_state[key] = suggestions[0]
    for i, word in enumerate(suggestions):
        selected = st.session_state[key] == word
        a, b = st.columns([4, 1])
        with a:
            st.button(f"{'✓' if selected else f'{i+1:02d}'}   {word}",
                      key=f"{key}_pick_{i}", on_click=pick, args=(key, word),
                      type="primary" if selected else "secondary",
                      use_container_width=True)
        with b:
            if scores is not None:
                st.caption(f"{scores[i]:,}" if isinstance(scores[i], int) else str(scores[i]))
    if score_label:
        st.caption(score_label)
    return st.session_state[key]

def feedback_form(task, algorithm, query, selected, elapsed, key):
    if selected is None:
        return
    with st.expander("Rate this suggestion"):
        st.caption(f"Selected: {selected}. Your input and chosen word will be saved "
                   "to a local CSV only if you consent. Avoid sensitive text.")
        with st.form(f"feedback_{key}", clear_on_submit=True):
            decision = st.radio("Was the suggestion useful?", ["Accepted", "Rejected"], horizontal=True)
            rating = st.slider("Satisfaction", 1, 5, 5)
            consent = st.checkbox("I agree to store this feedback.")
            submit = st.form_submit_button("Save feedback", use_container_width=True)
        if submit:
            if not consent:
                st.warning("Consent is required to save feedback.")
            else:
                try:
                    save_feedback(task=task, algorithm=algorithm, user_input=query,
                                  suggestion=selected, accepted=int(decision == "Accepted"),
                                  rating=rating, response_time_ms=elapsed)
                    st.success("Feedback saved.")
                except (OSError, ValueError) as exc:
                    st.error(f"Could not save feedback: {exc}")

def data_panel(df):
    st.dataframe(df, use_container_width=True, hide_index=True)

if "page" not in st.session_state or st.session_state.page not in PAGES:
    st.session_state["page"] = "Overview"

with st.sidebar:
    st.markdown("""
    <div class="brand"><div class="brand-emblem">✦</div>
    <div><div class="brand-name">TextPredict<span> AI</span></div>
    <div class="brand-sub">LANGUAGE WORKSPACE</div></div></div>
    """, unsafe_allow_html=True)
    for section, items in [
        ("WORKSPACE", list(PAGES)[:4]),
        ("INSIGHTS", list(PAGES)[4:7]),
        ("PROJECT", list(PAGES)[7:])]:
        label(section)
        for name in items:
            st.button(f"{PAGES[name]}   {name}", key=f"nav_{name}",
                      type="primary" if st.session_state.page == name else "secondary",
                      on_click=go, args=(name,), use_container_width=True)
    st.markdown('<div class="sidebar-footer">NEBULA / NEXUS<br><span>TextPredict AI · v2.0</span></div>',
                unsafe_allow_html=True)

try:
    with st.spinner("Loading language engine…"):
        autocomplete, autocorrect = load_models()
        df, freq = load_data()
except (FileNotFoundError, KeyError, ValueError) as exc:
    st.error("Unable to load processed data. Run python src/preprocessing.py and verify the CSV and JSON files.")
    st.caption(str(exc))
    st.stop()

page = st.session_state.page
st.markdown(f'<div class="topline"><span>TextPredict AI / {esc(page)}</span>'
            '<span class="status"><span class="status-dot"></span> Engine ready</span></div>',
            unsafe_allow_html=True)

# 1. Overview
if page == "Overview":
    hero()
    a,b,c,d = st.columns(4)
    a.metric("Sentences", f"{len(df):,}")
    b.metric("Words", f"{int(freq.frequency.sum()):,}")
    c.metric("Vocabulary", f"{len(freq):,}")
    d.metric("NLP techniques", "8")

    label("QUICK ACTIONS")
    c1,c2,c3 = st.columns(3)
    for col, name, description in [
        (c1,"Autocomplete","Find the word you are looking for."),
        (c2,"Autocorrect","Review and fix spelling mistakes."),
        (c3,"Next Word Prediction","Explore what might come next.")]:
        with col:
            with st.container(border=True):
                st.subheader(f"{PAGES[name]}  {name}")
                st.caption(description)
                st.button("Open workspace →", key=f"quick_{name}", on_click=go,
                          args=(name,), use_container_width=True)
    label("CORPUS SNAPSHOT")
    left,right = st.columns([1.15,1])
    with left:
        word_chart(freq)
    with right:
        chart(px.histogram(df, x="word_count", nbins=40, title="Sentence length distribution",
                           labels={"word_count":"Words per sentence"},
                           color_discrete_sequence=[COLORS[0]]))
    if "category" in df:
        st.caption(f"Corpus: NLTK Brown Corpus · {df.category.nunique()} text categories.")

# 2. Autocomplete
elif page == "Autocomplete":
    heading("Autocomplete", "Find completions with three vocabulary-search techniques.", "WRITING WORKSPACE")
    methods = {"Prefix Search": autocomplete.prefix_search,
               "Frequency Search": autocomplete.frequency_search,
               "Trie Search": autocomplete.trie_search}
    left,right = st.columns([1.25,1])
    with left:
        with st.container(border=True):
            st.subheader("Compose")
            query = st.text_input("Word prefix", placeholder="Try pro, com or pre", key="ac_input").strip().lower()
            algorithm = st.selectbox("Search algorithm", list(methods), index=2, key="ac_algorithm")
            limit = st.slider("Maximum suggestions", 1, 15, 5, key="ac_limit")
            st.caption("Press Enter after typing a prefix. Select a result to preview it.")
    with right:
        with st.container(border=True):
            st.subheader("Suggested completions")
            if query:
                results, elapsed = timed(methods[algorithm], query, limit=limit)
                a,b = st.columns(2)
                a.metric("Matches shown", len(results))
                b.metric("Latency", f"{elapsed:.3f} ms")
                scores = [autocomplete.vocabulary.get(w, 0) for w in results]
                key = "ac_" + signature(query, algorithm, limit, tuple(results))
                selected = suggestion_list(results, key, scores, "Right column: corpus occurrence counts")
            else:
                results, selected = [], None
                st.info("Enter a prefix to see matching words.")
    if selected is not None:
        with st.container(border=True):
            st.subheader("Selected completion")
            st.code(selected, language=None)
            st.caption(f"Estimated characters saved: {max(0, len(selected)-len(query))}")
            feedback_form("Autocomplete", algorithm, query, selected, elapsed, key)
        chart(px.bar(pd.DataFrame({"Word": results, "Frequency": scores}),
                     x="Word", y="Frequency", title="Suggestion frequency",
                     color_discrete_sequence=[COLORS[0]]))

# 3. Autocorrect
elif page == "Autocorrect":
    heading("Autocorrect", "Compare spelling candidates and review full-sentence corrections.", "WRITING WORKSPACE")
    tab1,tab2 = st.tabs(["Word correction", "Sentence editor"])
    with tab1:
        methods = {"Levenshtein": autocorrect.levenshtein_search,
                   "Damerau-Levenshtein": autocorrect.damerau_search,
                   "RapidFuzz Similarity": autocorrect.similarity_search,
                   "Frequency Correction": autocorrect.frequency_search}
        left,right = st.columns([1.25,1])
        with left:
            with st.container(border=True):
                st.subheader("Original word")
                word = st.text_input("Word to correct", placeholder="Try recieve", key="sc_word").strip()
                algorithm = st.selectbox("Correction algorithm", list(methods), index=3, key="sc_method")
                st.caption("Press Enter to generate suggestions.")
        with right:
            with st.container(border=True):
                st.subheader("Correction candidates")
                if word:
                    results, elapsed = timed(methods[algorithm], word, limit=5)
                    suggestions = [x[0] for x in results]
                    scores = [x[1] for x in results]
                    score_label = ("Similarity (%) — higher is better" if algorithm == "RapidFuzz Similarity"
                                   else "Corpus frequency" if algorithm == "Frequency Correction"
                                   else "Edit distance — lower is better")
                    a,b = st.columns(2)
                    a.metric("Candidates",len(results))
                    b.metric("Latency",f"{elapsed:.3f} ms")
                    key = "sc_" + signature(word, algorithm, tuple(suggestions))
                    selected = suggestion_list(suggestions, key, scores, score_label)
                else:
                    selected = None
                    st.info("Enter a word to compare corrections.")
        if selected is not None:
            a,b = st.columns(2)
            with a:
                st.caption("Original")
                st.code(word, language=None)
            with b:
                st.caption("Selected correction")
                st.code(selected, language=None)
            feedback_form("Autocorrect", algorithm, word, selected, elapsed, key)
    with tab2:
        a,b = st.columns(2)
        with a:
            with st.container(border=True):
                st.subheader("Original text")
                sentence = st.text_area("Sentence", placeholder="I recieved a lettter from my freind.",
                                         height=220, key="sentence_input", label_visibility="collapsed")
                if st.button("Correct sentence →", key="correct_sentence", type="primary",
                             use_container_width=True):
                    if sentence.strip():
                        corrected, elapsed = timed(autocorrect.correct_sentence, sentence)
                        st.session_state["sentence_result"] = (sentence, corrected, elapsed)
                    else:
                        st.warning("Enter a sentence first.")
        with b:
            with st.container(border=True):
                st.subheader("Corrected text")
                result = st.session_state.get("sentence_result")
                if result and result[0] == sentence:
                    st.text_area("Correction", value=result[1], height=220, disabled=True,
                                 key="sentence_out_" + signature(result[1]), label_visibility="collapsed")
                    st.caption(f"Completed in {result[2]:.3f} ms. Review before using.")
                    st.download_button("Download text", result[1], "corrected_text.txt", "text/plain")
                else:
                    st.info("Your corrected sentence will appear here.")
        st.caption("This is vocabulary-based correction, not a contextual grammar checker.")

# 4. Next-word prediction
elif page == "Next Word Prediction":
    heading("Next word prediction", "Explore likely word sequences with the bigram model.", "WRITING WORKSPACE")
    left,right = st.columns([1.3,1])
    with left:
        with st.container(border=True):
            st.subheader("Text editor")
            typed = st.text_area("Write a phrase", placeholder="I want", height=230, key="predict_input")
            limit = st.slider("Maximum predictions",1,10,5,key="predict_limit")
    with right:
        with st.container(border=True):
            st.subheader("Next-word candidates")
            if typed.strip():
                predictions, elapsed = timed(autocomplete.predict_next_word, typed, limit=limit)
                a,b = st.columns(2)
                a.metric("Predictions",len(predictions))
                b.metric("Latency",f"{elapsed:.3f} ms")
                key = "pred_" + signature(typed, limit, tuple(predictions))
                selected = suggestion_list(predictions, key)
                if selected is not None:
                    completed = typed.rstrip() + " " + selected
                    st.caption("Preview")
                    st.code(completed, language=None)
                    st.button("Append selected word", key="append_prediction", type="primary",
                              on_click=pick, args=("predict_input", completed), use_container_width=True)
            else:
                st.info("Write a phrase to see possible next words.")
    st.caption("Bigram predictions use the last word rather than the complete sentence context.")

# 5. Dataset analytics
elif page == "Dataset Analytics":
    heading("Dataset analytics", "Investigate the vocabulary and structure of the processed corpus.", "INSIGHTS")
    a,b,c,d = st.columns(4)
    a.metric("Sentences",f"{len(df):,}")
    b.metric("Total words",f"{int(freq.frequency.sum()):,}")
    c.metric("Unique words",f"{len(freq):,}")
    d.metric("Avg. words / sentence",f"{df.word_count.mean():.2f}")
    top = st.slider("Words to display",5,50,20,key="analytics_top")
    word_chart(freq, top)
    a,b = st.columns(2)
    with a:
        chart(px.histogram(df, x="word_count", nbins=40, title="Sentence lengths",
                           labels={"word_count":"Words"}, color_discrete_sequence=[COLORS[0]]))
    with b:
        chart(px.histogram(freq,x="word_length",title="Vocabulary word lengths",
                           labels={"word_length":"Characters"},color_discrete_sequence=[COLORS[1]]))
    if "category" in df.columns:
        categories = df.category.value_counts().rename_axis("Category").reset_index(name="Sentences")
        chart(px.bar(categories.sort_values("Sentences"),x="Sentences",y="Category",
                     orientation="h",title="Corpus categories",color_discrete_sequence=[COLORS[2]]))
    if (OUT / "wordcloud.png").exists():
        with st.expander("Corpus word cloud", expanded=True):
            st.image(str(OUT / "wordcloud.png"), use_container_width=True)
    st.subheader("Vocabulary explorer")
    search = st.text_input("Filter vocabulary", placeholder="Type a word or prefix")
    filtered = freq[freq.word.astype(str).str.contains(search, case=False, regex=False)] if search else freq
    st.caption(f"{len(filtered):,} words match")
    data_panel(filtered.head(500))
    csv_button("Download filtered word frequency CSV", filtered, "word_frequency.csv", "download_freq")
    with st.expander("Processed text preview"):
        data_panel(df.head(100))
    if (OUT / "eda_summary.csv").exists():
        csv_button("Download EDA summary", pd.read_csv(OUT / "eda_summary.csv"), "eda_summary.csv", "eda_csv")

# 6. Algorithm evaluation
elif page == "Algorithm Evaluation":
    heading("Algorithm evaluation", "Compare measured retrieval accuracy and query performance.", "INSIGHTS")
    path = OUT / "evaluation_results.csv"
    required = {"Task","Algorithm","Top_1_Accuracy","Top_5_Accuracy","MRR","Avg_Response_Time_ms"}
    if not path.exists():
        st.warning("Run python src/evaluation.py to generate evaluation results.")
    else:
        results = pd.read_csv(path)
        if results.empty or not required.issubset(results.columns):
            st.error("The evaluation CSV is empty or does not contain the expected columns.")
        else:
            task = st.selectbox("Evaluation task",list(results.Task.unique()))
            selected = results[results.Task == task].copy()
            best = selected.sort_values(["Top_1_Accuracy","MRR","Avg_Response_Time_ms"],
                                        ascending=[False,False,True]).iloc[0]
            fastest = selected.loc[selected.Avg_Response_Time_ms.idxmin()]
            a,b,c = st.columns(3)
            a.metric("Highest top-1 accuracy", f"{best.Top_1_Accuracy:.2f}%")
            a.caption(str(best.Algorithm))
            b.metric("Fastest average query", f"{fastest.Avg_Response_Time_ms:.3f} ms")
            b.caption(str(fastest.Algorithm))
            c.metric("Algorithms tested",len(selected))
            fig = px.bar(selected,x="Algorithm",y=["Top_1_Accuracy","Top_5_Accuracy"],
                         barmode="group",title="Top-1 vs. top-5 accuracy",
                         labels={"value":"Accuracy (%)","variable":"Metric"},
                         color_discrete_sequence=COLORS[:2])
            fig.update_yaxes(range=[0,100])
            chart(fig)
            a,b = st.columns(2)
            with a:
                chart(px.bar(selected,x="Avg_Response_Time_ms",y="Algorithm",orientation="h",
                             title="Average response time (ms)",color_discrete_sequence=[COLORS[1]]))
            with b:
                fig = px.bar(selected,x="MRR",y="Algorithm",orientation="h",title="Mean reciprocal rank",
                             color_discrete_sequence=[COLORS[0]])
                fig.update_xaxes(range=[0,1])
                chart(fig)
            st.subheader("Benchmark results")
            data_panel(selected)
            csv_button("Download evaluation report",selected,"evaluation_report.csv","download_eval")
            if (OUT / "evaluation_details.csv").exists():
                with st.expander("Query-level results"):
                    detail = pd.read_csv(OUT / "evaluation_details.csv")
                    if "Task" in detail:
                        detail = detail[detail.Task == task]
                    data_panel(detail)
                    csv_button("Download query results",detail,"evaluation_details.csv","download_eval_detail")
            st.caption("Initial benchmark only: known-word retrieval and manually selected spelling errors. "
                       "These results do not establish real-world accuracy or evaluate next-word prediction.")

# 7. User feedback
elif page == "User Feedback":
    heading("User experience", "Review voluntary suggestion ratings and estimated typing savings.", "INSIGHTS")
    try:
        feedback = load_feedback()
        summary = feedback_summary()
    except (OSError, ValueError) as exc:
        st.error(f"Unable to load feedback: {exc}")
        st.stop()
    a,b,c,d = st.columns(4)
    a.metric("Feedback records",summary["total_interactions"])
    b.metric("Acceptance rate",f"{summary['acceptance_rate']}%" if not feedback.empty else "—")
    c.metric("Average rating",f"{summary['average_rating']}/5" if not feedback.empty else "—")
    d.metric("Characters saved",summary["total_keystrokes_saved"])
    if feedback.empty:
        st.info("No feedback yet. Rate a suggestion on the Autocomplete or Autocorrect page.")
        st.button("Try autocomplete →",on_click=go,args=("Autocomplete",),key="feedback_go")
    else:
        a,b = st.columns(2)
        with a:
            fig = px.pie(names=["Accepted","Rejected"],
                         values=[summary["accepted_suggestions"],summary["rejected_suggestions"]],
                         hole=.68,title="Suggestion acceptance",
                         color_discrete_sequence=[COLORS[2],COLORS[4]])
            chart(fig)
        with b:
            counts = feedback.rating.value_counts().reindex(range(1,6),fill_value=0).rename_axis("Rating").reset_index(name="Count")
            chart(px.bar(counts,x="Rating",y="Count",title="Satisfaction distribution",
                         color_discrete_sequence=[COLORS[0]]))
        st.subheader("Algorithm feedback summary")
        aggregated = algorithm_summary()
        data_panel(aggregated)
        csv_button("Download aggregated feedback",aggregated,"feedback_summary.csv","download_feedback")
        st.caption("May include your own test records. Raw text inputs are not displayed or exported here.")
    st.caption("Local CSV storage is for portfolio testing, not durable multi-user cloud storage.")

# 8. About
elif page == "About Project":
    heading("About TextPredict AI", "An NLP and data analytics portfolio project developed by Shobana R.", "PROJECT")
    st.markdown("""
    <div class="about-banner"><div class="eyebrow">NEBULA + NEXUS</div>
      <h2>Language intelligence, made accessible.</h2>
      <p>Explore, predict and correct text using statistical NLP and measurable search techniques.</p>
    </div>
    <div class="feature-grid">
      <article><span>⌁</span><h3>Autocomplete</h3><p>Prefix, frequency and Trie search.</p></article>
      <article><span>✓</span><h3>Autocorrect</h3><p>Edit distance and similarity matching.</p></article>
      <article><span>↗</span><h3>Prediction</h3><p>Bigram next-word modelling.</p></article>
      <article><span>▥</span><h3>Analytics</h3><p>Word frequencies and corpus structure.</p></article>
      <article><span>◫</span><h3>Evaluation</h3><p>Accuracy, MRR and query timings.</p></article>
      <article><span>◎</span><h3>User experience</h3><p>Voluntary aggregated feedback.</p></article>
    </div>
    """, unsafe_allow_html=True)
    st.subheader("Technology stack")
    st.markdown('<div class="tech-stack">' + ''.join(f'<span>{esc(t)}</span>' for t in
        ["Python","Streamlit","Pandas","NumPy","NLTK","RapidFuzz","Plotly","Seaborn","Matplotlib"]) +
        '</div>', unsafe_allow_html=True)
    a,b = st.columns(2)
    with a:
        with st.container(border=True):
            st.subheader("Dataset")
            st.write("NLTK Brown Corpus, selected as an alternative because the original assignment link pointed to a fraud-detection dataset.")
    with b:
        with st.container(border=True):
            st.subheader("Limitations")
            st.write("Historical vocabulary, non-contextual spelling correction, last-word prediction and a limited initial benchmark.")
    with st.container(border=True):
        st.subheader("Shobana R")
        st.caption("M.Sc. Data Analytics · NLP & Data Analytics Portfolio")

st.markdown('<div class="footer">TextPredict AI <span>·</span> NLP & Data Analytics</div>',unsafe_allow_html=True)

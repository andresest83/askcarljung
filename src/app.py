"""Chat UI over the RAG pipeline (Streamlit).

Usage: .venv/bin/streamlit run src/app.py        then open http://localhost:8501

Each question is answered on its own (single-turn RAG): earlier messages are shown, not sent to the LLM.
"""
import base64
import re
from pathlib import Path

import streamlit as st

from rag import LLM, REFUSAL, rag
from search import DEFAULT_MODEL, cite

ROOT = Path(__file__).resolve().parent.parent
BACKGROUND = ROOT / "images" / "carl-jung-image.jpg"     # local tests only: not in git

st.set_page_config(page_title="Ask Carl Jung", page_icon="📖", layout="centered")


def background_css():
    if not BACKGROUND.exists():
        return ""
    img = base64.b64encode(BACKGROUND.read_bytes()).decode()
    # ::before holds the blurred photo; a light veil on top keeps the chat readable
    return f"""
    .stApp {{ background: transparent; }}
    .stApp::before {{
        content: ""; position: fixed; inset: -40px; z-index: -2;
        background: url(data:image/jpeg;base64,{img}) center / cover no-repeat;
        filter: blur(14px) sepia(0.3);
    }}
    .stApp::after {{
        content: ""; position: fixed; inset: 0; z-index: -1;
        background: rgba(250, 246, 238, 0.72);
    }}
    @media (prefers-color-scheme: dark) {{ .stApp::after {{ background: rgba(20, 18, 15, 0.75); }} }}
    """


st.markdown(f"""<style>{background_css()}
    [data-testid="stHeader"], [data-testid="stBottom"], [data-testid="stBottom"] > div {{ background: transparent; }}
    [data-testid="stChatMessage"] {{ background: rgba(255, 255, 255, 0.55); border-radius: 10px; }}
    @media (prefers-color-scheme: dark) {{ [data-testid="stChatMessage"] {{ background: rgba(0, 0, 0, 0.35); }} }}
    </style>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Settings")
    k = st.slider("Sources per answer (k)", 3, 12, 8)
    only_jung = st.toggle("Only Jung's own words", value=False,
                          help="Retrieve only chunks whose author is C. G. Jung (no von Franz, Kirsch, …)")
    st.caption(f"Embeddings: `{DEFAULT_MODEL}`  \nLLM: `{LLM}`  \nAnswers come only from the indexed books.")
    if st.button("Clear chat"):
        st.session_state.messages = []

st.title("Ask Carl Jung")
st.caption("Answers grounded in Jung's books, with sources. If it isn't in the books, it says so.")


def render_sources(hits, cited):
    with st.expander(f"Sources ({len(cited)} cited of {len(hits)} retrieved)"):
        for n, h in enumerate(hits, 1):
            who = h["author"] + (" · attribution inferred" if h["attribution"] == "inferred" else "")
            mark = "**cited**" if n in cited else "not cited"
            st.markdown(f"**[S{n}] {cite(h)}**  \n{who} · {mark} · distance {h['distance']:.3f}")
            st.markdown(f"> {h['text']}")


def render(msg):
    with st.chat_message(msg["role"]):
        # [S3] -> **[S3]** so citations stand out
        st.markdown(re.sub(r"(\[S\d+\])", r"**\1**", msg["content"]))
        if msg.get("hits"):
            render_sources(msg["hits"], msg["checks"]["cited"])
        if msg.get("checks") and msg["checks"]["invalid"]:
            st.warning(f"The answer cites sources that don't exist: {msg['checks']['invalid']}")
        if msg.get("checks") and msg["checks"]["uncited_answer"]:
            st.warning("This answer cites no source: treat it with care.")


st.session_state.setdefault("messages", [])
for m in st.session_state.messages:
    render(m)

if question := st.chat_input("Ask a question about Jung's writings"):
    user = {"role": "user", "content": question}
    st.session_state.messages.append(user)
    render(user)
    with st.spinner("Searching the books and writing the answer…"):
        try:
            record, hits = rag(question, k, "C. G. Jung" if only_jung else None)
            answer = {"role": "assistant", "content": record["answer"], "hits": hits, "checks": record["checks"]}
        except Exception as e:                       # Ollama or Postgres down: say so instead of a stack trace
            answer = {"role": "assistant", "content": f"Something went wrong: `{e}`. "
                      "Is Ollama running and is the database up (`docker compose up -d`)?"}
    st.session_state.messages.append(answer)
    render(answer)

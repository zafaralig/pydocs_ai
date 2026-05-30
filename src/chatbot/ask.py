import logging
import os
import sys
import warnings
import streamlit as st

warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)
os.environ["TRANSFORMERS_VERBOSITY"] = "error"


sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
from src.vectordb.retriever import retrieve
from src.llm.llm import generate
from src.feedback.feedback import save_feedback

st.set_page_config(
    page_title="StackChat",
    layout="centered",
)

st.markdown("""
<style>
/* User message — right aligned, bubble hugs avatar */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    flex-direction: row-reverse;
    gap: 8px;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"] {
    background-color: #0b93f6;
    color: white;
    border-radius: 18px 18px 4px 18px;
    padding: 4px 10px;
    width: fit-content;
    max-width: 80%;
    margin-left: auto;
}

/* Assistant message — full bubble, all content visible */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stMarkdownContainer"] {
    background-color: #e5e5ea;
    color: black;
    border-radius: 18px 18px 18px 4px;
    padding: 4px 10px;
    display: block;
    width: 100%;
    min-width: 120px;
    white-space: normal;
    overflow: hidden;
}

/* Horizontal scroll for code blocks inside bubble */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) pre {
    overflow-x: auto;
}

/* Thinking bubble — shrink to text width */
[data-testid="stMarkdownContainer"]:has(#thinking-text) {
    width: fit-content;
}

/* Animated typing dots */
#thinking-text::after {
    content: "";
    animation: typing-dots 1.2s infinite;
}
@keyframes typing-dots {
    0%   { content: ""; }
    25%  { content: "."; }
    50%  { content: ".."; }
    75%  { content: "..."; }
    100% { content: ""; }
}
</style>
""", unsafe_allow_html=True)

st.title("StackChat")
st.caption("Your Offline Python Assistant — powered by local LLM")

if "messages" not in st.session_state:
    st.session_state.messages = []

for index, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.caption("Sources: " + " · ".join(message["sources"]))
        if message["role"] == "assistant":
            score = st.feedback("thumbs", key=f"feedback_{index}")
            if score is not None and not message.get("saved"):
                save_feedback(message["question"], message["content"], score)
                message["saved"] = True

if query := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown('<p id="thinking-text">Thinking</p>', unsafe_allow_html=True)
        chunks = retrieve(query)
        answer = generate(query, chunks)
        sources = sorted(set(c["library"] for c in chunks))
        placeholder.empty()
        st.markdown(answer)
        st.caption("Sources: " + " · ".join(sources))

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "question": query,
    })
    # rerun so the new answer renders through the loop and gets feedback buttons
    st.rerun()

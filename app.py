"""Streamlit chat UI for the local CartCare demo."""

import streamlit as st

from agent import run_agent
from main import EXAMPLES

st.set_page_config(page_title="CartCare AI")
st.title("CartCare AI")
st.caption("Local e-commerce support demo · Synthetic orders and policies only")

mode = st.radio(
    "Agent mode",
    ("mock", "live"),
    format_func=lambda value: "Offline mock (deterministic demo)" if value == "mock" else "Live LLM (Groq)",
    horizontal=True,
)
st.info(
    "Human review is only flagged in this demo. It does not contact a human or create a ticket."
)

if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

st.markdown("**Try an example**")
buttons = st.columns(3)
selected_prompt = None
for column, (key, prompt) in zip(buttons, EXAMPLES.items()):
    if column.button(prompt, key=f"example_{key}"):
        selected_prompt = prompt

prompt = selected_prompt or st.chat_input("Ask about an order or policy")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    result = run_agent(prompt, mode)
    st.session_state.messages.append({"role": "assistant", "content": result.answer})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        st.markdown(result.answer)
        if result.citations:
            st.markdown("**Policy citations:** " + ", ".join(f"`{item}`" for item in result.citations))
        if result.needs_human_review:
            st.warning(f"Human review flagged: {result.review_reason}")
        if result.tool_trace:
            with st.expander("Tool calls and retrieved evidence"):
                st.json(result.tool_trace)

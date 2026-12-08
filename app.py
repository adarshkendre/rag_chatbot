"""Streamlit interface for the authenticated CartCare return demo."""

from __future__ import annotations

from time import perf_counter

import streamlit as st

from agent import run_agent
from auth import AuthenticationError, authenticate_customer, register_customer
from database import initialize_database
from return_workflow import (
    confirm_return,
    looks_like_return_request,
    process_return_message,
)

RETURN_EXAMPLES = {
    "eligible": "Order #1842 kal deliver hua, but mujhe wrong size mila. Return ho sakta hai?",
    "ambiguous": "Order #1843 delivered yesterday; the size is wrong. Can I return it?",
    "exception": "Order #1844 was delivered 10 days ago. I need to return the earbuds.",
}

st.set_page_config(
    page_title="CartCare AI",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(
    """
    <style>
    :root {
        --ink: #173b3a;
        --muted: #647779;
        --teal: #087f75;
        --teal-dark: #06665f;
        --line: #dce8e5;
        --surface: #ffffff;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(196, 232, 220, 0.42), transparent 34rem),
            linear-gradient(145deg, #f5faf8 0%, #f8fafc 55%, #f1f6f7 100%);
        color: #233b3d;
        color-scheme: light;
    }

    .block-container {
        max-width: 1180px;
        padding-top: 2.4rem;
        padding-bottom: 4rem;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .cc-brand {
        display: flex;
        align-items: center;
        gap: 0.85rem;
        margin-bottom: 0.25rem;
    }

    .cc-brand-mark {
        display: grid;
        width: 3rem;
        height: 3rem;
        place-items: center;
        border-radius: 1rem;
        background: linear-gradient(145deg, #0d9488, #075e59);
        box-shadow: 0 0.5rem 1.2rem rgba(8, 127, 117, 0.2);
        color: white;
        font-size: 0.88rem;
        font-weight: 800;
        letter-spacing: 0.06em;
    }

    .cc-brand-kicker,
    .cc-kicker {
        color: #6a8583;
        font-size: 0.69rem;
        font-weight: 750;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }

    .cc-brand-name {
        color: var(--ink);
        font-size: 1.85rem;
        font-weight: 780;
        letter-spacing: -0.055em;
        line-height: 1.1;
    }

    .cc-brand-name span {
        color: var(--teal);
    }

    .cc-tagline {
        margin: 0.35rem 0 1.8rem 3.85rem;
        color: var(--muted);
        font-size: 0.96rem;
    }

    .cc-auth-copy {
        padding: 1.3rem 0.4rem 1rem 0;
    }

    .cc-auth-copy h2 {
        max-width: 31rem;
        margin: 0.75rem 0;
        color: var(--ink);
        font-size: clamp(2.2rem, 4vw, 3.6rem);
        font-weight: 760;
        letter-spacing: -0.065em;
        line-height: 1.04;
    }

    .cc-auth-copy h2 span {
        color: var(--teal);
    }

    .cc-auth-copy p {
        max-width: 34rem;
        color: var(--muted);
        font-size: 1.04rem;
        line-height: 1.7;
    }

    .cc-feature {
        display: flex;
        gap: 0.8rem;
        align-items: flex-start;
        margin-top: 1.25rem;
        color: #355454;
        font-size: 0.94rem;
    }

    .cc-feature-number {
        color: var(--teal);
        font-size: 0.75rem;
        font-weight: 800;
        letter-spacing: 0.08em;
    }

    [data-testid="stForm"] {
        padding: 1.15rem 1.25rem 1.25rem;
        border: 1px solid var(--line);
        border-radius: 1.2rem;
        background: rgba(255, 255, 255, 0.94);
        box-shadow: 0 1rem 2.5rem rgba(31, 72, 67, 0.07);
    }

    div[data-testid="stTextInput"] input,
    div[data-testid="stChatInput"] textarea {
        border-radius: 0.8rem;
    }

    div[data-testid="stButton"] > button,
    div[data-testid="stFormSubmitButton"] > button {
        min-height: 2.8rem;
        border-radius: 0.8rem;
        font-weight: 650;
        transition: transform 120ms ease, box-shadow 120ms ease;
    }

    div[data-testid="stButton"] > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 0.35rem 0.9rem rgba(8, 127, 117, 0.14);
    }

    div[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"] {
        border-color: var(--teal);
        background: var(--teal);
        color: white;
    }

    div[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"]:hover {
        border-color: var(--teal-dark);
        background: var(--teal-dark);
    }

    div[data-testid="stChatMessage"] {
        padding: 0.9rem 1rem;
        border: 1px solid #e4ecea;
        border-radius: 1rem;
        background: rgba(255, 255, 255, 0.92);
        box-shadow: 0 0.35rem 1rem rgba(31, 72, 67, 0.035);
    }

    div[data-testid="stAlert"] {
        border-radius: 0.9rem;
    }

    .cc-safety-note {
        display: flex;
        gap: 0.7rem;
        align-items: flex-start;
        margin: 0.25rem 0 1.6rem;
        padding: 0.9rem 1rem;
        border: 1px solid #cfe7df;
        border-radius: 0.9rem;
        background: rgba(235, 248, 243, 0.85);
        color: #345b54;
        font-size: 0.91rem;
        line-height: 1.5;
    }

    .cc-safety-check {
        color: var(--teal);
        font-weight: 800;
    }

    .cc-scenario-meta {
        margin-bottom: 0.25rem;
        color: #66817e;
        font-size: 0.68rem;
        font-weight: 750;
        letter-spacing: 0.11em;
        text-transform: uppercase;
    }

    .cc-empty-state {
        margin: 0.7rem 0 1.4rem;
        padding: 1.1rem 1.25rem;
        border: 1px dashed #c9dcd7;
        border-radius: 1rem;
        background: rgba(255, 255, 255, 0.58);
        color: #617875;
        line-height: 1.6;
    }

    @media (max-width: 760px) {
        .block-container {
            padding: 1.25rem 1rem 3rem;
        }

        .cc-tagline {
            margin-left: 0;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)
initialize_database()
st.markdown(
    """
    <div class="cc-brand">
        <div class="cc-brand-mark">CC</div>
        <div>
            <div class="cc-brand-kicker">Customer care · returns & orders</div>
            <div class="cc-brand-name">CartCare <span>AI</span></div>
        </div>
    </div>
    <div class="cc-tagline">Thoughtful order support, with clear next steps.</div>
    """,
    unsafe_allow_html=True,
)

if "customer_id" not in st.session_state:
    intro_col, form_col = st.columns([1.15, 0.85], gap="large")
    with intro_col:
        st.markdown(
            """
            <div class="cc-auth-copy">
                <div class="cc-kicker">A better kind of order support</div>
                <h2>Returns,<br><span>without the runaround.</span></h2>
                <p>Get help that understands your order, explains the policy, and lets you decide what happens next.</p>
                <div class="cc-feature"><span class="cc-feature-number">01</span><span><strong>Order-aware help</strong><br>Private, synthetic demo orders for every account.</span></div>
                <div class="cc-feature"><span class="cc-feature-number">02</span><span><strong>Clear policy answers</strong><br>See the return rule behind each decision.</span></div>
                <div class="cc-feature"><span class="cc-feature-number">03</span><span><strong>You stay in control</strong><br>Nothing is created until you confirm.</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with form_col:
        st.markdown('<div class="cc-kicker">Customer portal</div>', unsafe_allow_html=True)
        st.subheader("Welcome to CartCare")
        st.caption("Sign in or create a local demo account to continue.")
        auth_mode = st.radio("Account", ("Sign in", "Create account"), horizontal=True)
        with st.form("account_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            confirm_password = ""
            if auth_mode == "Create account":
                confirm_password = st.text_input("Confirm password", type="password")
            submitted = st.form_submit_button(auth_mode, type="primary", use_container_width=True)
        if submitted:
            try:
                if auth_mode == "Create account":
                    if password != confirm_password:
                        raise AuthenticationError("Passwords do not match.")
                    customer_id, signed_in_as = register_customer(username, password)
                else:
                    authenticated = authenticate_customer(username, password)
                    if authenticated is None:
                        raise AuthenticationError("Username or password is incorrect.")
                    customer_id, signed_in_as = authenticated
            except AuthenticationError as error:
                st.error(str(error))
            else:
                st.session_state["customer_id"] = customer_id
                st.session_state["signed_in_as"] = signed_in_as
                st.rerun()
        st.caption("Demo only: local authentication and synthetic order data. Not production identity security.")
    st.stop()

customer_id = st.session_state["customer_id"]
signed_in_as = st.session_state["signed_in_as"]
account_col, signed_in_col, logout_col = st.columns([1.8, 4, 1.2])
account_col.markdown("### Support workspace")
signed_in_col.caption(f"Signed in as **{signed_in_as}**")
if logout_col.button("Sign out", use_container_width=True):
    for key in ("customer_id", "signed_in_as", "messages", "return_context", "active_return_pending"):
        st.session_state.pop(key, None)
    st.rerun()

mode_col, mode_help_col = st.columns([1.8, 3.2])
mode = mode_col.radio(
    "Assistant mode",
    ("mock", "live"),
    format_func=lambda value: "Offline demo" if value == "mock" else "Live Groq",
    horizontal=True,
)
mode_help = (
    "Deterministic local responses; no provider requests."
    if mode == "mock"
    else "Live requests use Groq and may incur provider usage."
)
mode_help_col.caption(mode_help)
st.markdown(
    """
    <div class="cc-safety-note">
        <span class="cc-safety-check">✓</span>
        <span><strong>Protected actions.</strong> Return requests need your confirmation. Exceptions are saved for demo review; no external human is contacted.</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "active_return_pending" not in st.session_state:
    st.session_state.active_return_pending = None

st.markdown("### Try a sample request")
st.caption("Explore the main return paths using synthetic orders.")
scenario_details = {
    "eligible": (
        "01 · ELIGIBLE",
        "Eligible return",
        "An in-window return, with a policy citation and confirmation step.",
    ),
    "ambiguous": (
        "02 · CLARIFY",
        "Choose an item",
        "Choose the right item when an order contains more than one.",
    ),
    "exception": (
        "03 · REVIEW",
        "Policy exception",
        "See how an out-of-window request is routed for review.",
    ),
}
button_columns = st.columns(3)
selected_prompt = None
for column, (scenario, prompt) in zip(button_columns, RETURN_EXAMPLES.items()):
    with column:
        scenario_kicker, scenario_title, scenario_description = scenario_details[scenario]
        st.markdown(
            f'<div class="cc-scenario-meta">{scenario_kicker}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(f"**{scenario_title}**")
        st.caption(scenario_description)
        if st.button(
            scenario_title,
            key=f"return_example_{scenario}",
            use_container_width=True,
        ):
            selected_prompt = prompt

st.markdown("### Conversation")
if not st.session_state.messages:
    st.markdown(
        '<div class="cc-empty-state">Ask about an order below, or choose one of the guided examples above. Your conversation and workflow details will appear here.</div>',
        unsafe_allow_html=True,
    )

for index, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] != "assistant":
            continue

        workflow = message.get("workflow", {})
        debug = message.get("debug", {})
        if message.get("citations"):
            citations = ", ".join(f"`{item}`" for item in message["citations"])
            st.markdown(f"**Policy citations:** {citations}")
        if workflow.get("state") == "escalated":
            st.warning("Human review flagged. No return request was created.")
        if debug.get("needs_human_review"):
            st.warning(f"Human review flagged: {debug.get('review_reason')}")
        if workflow.get("state") == "need_item":
            options = workflow.get("clarification_items", [])
            if options:
                labels = {
                    f"{item['name']} ({item['variant']})": item
                    for item in options
                }
                selected_label = st.selectbox(
                    "Select the item",
                    tuple(labels),
                    key=f"return_item_{index}",
                )
                if st.button("Continue with this item", key=f"continue_return_{index}"):
                    selected_item = labels[selected_label]
                    context = message.get("context_text", "")
                    st.session_state.messages.append(
                        {"role": "user", "content": selected_label}
                    )
                    next_result = process_return_message(
                        customer_id,
                        f"{selected_item['name']} {selected_item['variant']}",
                        mode=mode,
                        conversation_context=context,
                    )
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": next_result.answer,
                            "workflow": next_result.to_dict(),
                            "context_text": context,
                            "citations": (
                                [next_result.policy_clause["id"]]
                                if next_result.policy_clause else []
                            ),
                        }
                    )
                    if next_result.state == "awaiting_confirmation":
                        st.session_state.active_return_pending = {
                            "message_index": len(st.session_state.messages) - 1,
                            "draft": next_result.pending_return,
                        }
                        st.session_state.pop("return_context", None)
                    st.rerun()
        if workflow.get("state") == "awaiting_confirmation":
            pending = st.session_state.get("active_return_pending")
            if pending and pending["message_index"] == index:
                confirm_col, cancel_col = st.columns(2)
                if confirm_col.button("Confirm return request", key=f"confirm_return_{index}"):
                    action = None
                    error = None
                    try:
                        action = confirm_return(
                            customer_id,
                            pending["draft"],
                            confirmed=True,
                        )
                    except (ValueError, RuntimeError) as caught:
                        error = str(caught)
                    if error:
                        st.error(error)
                    else:
                        message["workflow"]["state"] = "created"
                        message["workflow"]["action"] = action
                        message["content"] = f"Return request **{action['id']}** has been created."
                        st.session_state.active_return_pending = None
                        st.rerun()
                if cancel_col.button("Cancel", key=f"cancel_return_{index}"):
                    message["workflow"]["state"] = "cancelled"
                    message["workflow"]["action"] = {"type": "return_request", "created": False}
                    message["content"] = "No return request was created."
                    st.session_state.active_return_pending = None
                    st.session_state.pop("return_context", None)
                    st.rerun()

        if workflow:
            with st.expander("Workflow debug"):
                st.metric("Elapsed", f"{workflow.get('elapsed_ms', 0):.1f} ms")
                st.json(
                    {
                        "tool_trace": workflow.get("tool_trace", []),
                        "policy_clause": workflow.get("policy_clause"),
                        "eligibility": workflow.get("eligibility"),
                        "final_action": workflow.get("action"),
                    }
                )
        elif message.get("debug"):
            with st.expander("Request debug"):
                st.metric("Elapsed", f"{message['debug'].get('elapsed_ms', 0):.1f} ms")
                st.json(message["debug"])

prompt = selected_prompt or st.chat_input("Ask about an order or return")
if prompt:
    if st.session_state.get("active_return_pending"):
        st.session_state.messages.append(
            {"role": "user", "content": prompt}
        )
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": "Please confirm or cancel the pending return before starting another request.",
            }
        )
        st.rerun()

    st.session_state.messages.append({"role": "user", "content": prompt})
    context = st.session_state.get("return_context")
    if context or looks_like_return_request(prompt):
        result = process_return_message(
            customer_id,
            prompt,
            mode=mode,
            conversation_context=context,
        )
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result.answer,
                "workflow": result.to_dict(),
                "context_text": "\n".join(part for part in (context, prompt) if part),
                "citations": [result.policy_clause["id"]] if result.policy_clause else [],
            }
        )
        if result.state in ("need_order", "need_reason", "need_item"):
            st.session_state.return_context = "\n".join(
                part for part in (context, prompt) if part
            )
        else:
            st.session_state.pop("return_context", None)
        if result.state == "awaiting_confirmation":
            st.session_state.active_return_pending = {
                "message_index": len(st.session_state.messages) - 1,
                "draft": result.pending_return,
            }
    else:
        started = perf_counter()
        result = run_agent(prompt, mode, customer_id=customer_id)
        elapsed_ms = round((perf_counter() - started) * 1000, 3)
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result.answer,
                "citations": result.citations,
                "debug": {
                    "elapsed_ms": elapsed_ms,
                    "tool_trace": result.tool_trace,
                    "needs_human_review": result.needs_human_review,
                    "review_reason": result.review_reason,
                },
            }
        )
    st.rerun()

"""
Titanic Dataset Chatbot — Streamlit frontend.
Ask questions in plain English; get text answers and visualizations.
"""
import base64
import io
import os
import re
from pathlib import Path
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
    load_dotenv()
except ImportError:
    pass

import requests
import streamlit as st

API_URL = os.environ.get("TITANIC_API_URL", "http://localhost:8000")

_favicon_path = os.path.join(os.path.dirname(__file__), "favicon.svg")
st.set_page_config(
    page_title="Titanic Dataset Chat",
    page_icon=_favicon_path if os.path.exists(_favicon_path) else "🚢",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Custom CSS for a clean, distinctive look (theme colors from .streamlit/config.toml)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .main .block-container {
        max-width: 720px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    h1 {
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .stChatMessage {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    [data-testid="stChatMessage"] {
        background: #f8f9fc;
        border-left: 4px solid #4361ee;
    }
    [data-testid="userAvatar"] + div [data-testid="stChatMessage"] {
        background: #eef2ff;
        border-left-color: #4361ee;
    }
    .stTextInput > div > div > input {
        border-radius: 24px;
        border: 2px solid #e2e8f0;
    }
    .stTextInput > div > div > input:focus {
        border-color: #4361ee;
        box-shadow: 0 0 0 2px rgba(67, 97, 238, 0.2);
    }
    div[data-testid="stVerticalBlock"] > div:has(img) {
        border-radius: 12px;
        overflow: hidden;
        margin: 0.5rem 0;
    }
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #f8f9fc 0%, #fff 100%);
    }
</style>
""", unsafe_allow_html=True)


def call_chat_api(question: str) -> dict:
    """Call the FastAPI /chat endpoint."""
    try:
        r = requests.post(
            f"{API_URL}/chat",
            json={"question": question},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        return {
            "text": "Could not reach the backend. Make sure the FastAPI server is running (e.g. `uvicorn backend.main:app --reload` from the project root).",
            "visualization_base64": None,
        }
    except requests.exceptions.Timeout:
        return {"text": "Request timed out. Try a simpler question.", "visualization_base64": None}
    except Exception as e:
        return {"text": f"Error: {str(e)}", "visualization_base64": None}


def _decode_chart_base64(b64: Optional[str]) -> Optional[bytes]:
    """Decode chart_base64 or viz_b64 to PNG bytes, or None."""
    if not b64 or not b64.strip():
        return None
    try:
        clean = b64.strip()
        if clean.upper().startswith("IMAGE:"):
            clean = clean[6:].strip()
        clean = clean.replace("\n", "").replace(" ", "")
        raw = base64.b64decode(clean, validate=False)
        return raw if len(raw) >= 100 else None
    except Exception:
        return None


# Extract IMAGE:<base64> from text (fallback when chart_base64 not in response)
_IMAGE_PATTERN = re.compile(r"IMAGE:([A-Za-z0-9+/=\s]+)")


def _image_bytes_from_text(text: Optional[str]) -> Optional[bytes]:
    """If text contains IMAGE:<base64>, return decoded PNG bytes."""
    if not text:
        return None
    m = _IMAGE_PATTERN.search(text)
    if not m:
        return None
    b64 = m.group(1).replace("\n", "").replace(" ", "").strip()
    return _decode_chart_base64(b64) if b64 else None


def render_message(
    content: str,
    viz_b64: Optional[str] = None,
    chart_url: Optional[str] = None,
    chart_base64: Optional[str] = None,
    image_bytes: Optional[bytes] = None,
):
    """Render one assistant message: text and optional image (bytes, base64, URL)."""
    # Show text with IMAGE: line stripped so we don't show raw base64
    display_text = _IMAGE_PATTERN.sub("", content).strip()
    if display_text:
        st.markdown(display_text)
    img_to_show: Optional[bytes] = None
    if image_bytes and len(image_bytes) >= 100:
        img_to_show = image_bytes
    if img_to_show is None and chart_base64:
        img_to_show = _decode_chart_base64(chart_base64)
    if img_to_show is None and viz_b64:
        img_to_show = _decode_chart_base64(viz_b64)
    if img_to_show is None and content:
        img_to_show = _image_bytes_from_text(content)
    if img_to_show is None and chart_url:
        try:
            r = requests.get(f"{API_URL.rstrip('/')}{chart_url}", timeout=10)
            r.raise_for_status()
            if len(r.content) >= 100:
                img_to_show = r.content
        except Exception:
            pass
    if img_to_show:
        try:
            st.image(io.BytesIO(img_to_show), use_container_width=True)
        except Exception:
            st.caption("(Could not display image)")
    elif chart_base64 or chart_url or viz_b64 or _IMAGE_PATTERN.search(content or ""):
        st.caption("(Could not display image)")


# Title and short instructions
st.title("🚢 Titanic Dataset Chat")
st.caption("Ask anything about the passengers in plain English. Try: *What percentage of passengers were male?* or *Show me a histogram of ages*.")

# Chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

def _image_bytes_from_response(response: dict) -> Optional[bytes]:
    """If response has chart_base64 or chart_url, return PNG bytes for storing in message."""
    chart_b64 = response.get("chart_base64")
    if chart_b64:
        try:
            raw = base64.b64decode(chart_b64.strip().replace("\n", "").replace(" ", ""), validate=False)
            return raw if len(raw) >= 100 else None
        except Exception:
            pass
    chart_url = response.get("chart_url")
    if chart_url:
        try:
            r = requests.get(f"{API_URL.rstrip('/')}{chart_url}", timeout=10)
            r.raise_for_status()
            return r.content if len(r.content) >= 100 else None
        except Exception:
            pass
    return None


# If an example was clicked, add user message, get response, add to history, then rerun
if st.session_state.pending_question is not None:
    prompt = st.session_state.pending_question
    st.session_state.pending_question = None
    st.session_state.messages.append({"role": "user", "content": prompt})
    response = call_chat_api(prompt)
    img_bytes = _image_bytes_from_response(response)
    st.session_state.messages.append({
        "role": "assistant",
        "content": response.get("text", ""),
        "visualization_base64": response.get("visualization_base64"),
        "chart_base64": response.get("chart_base64"),
        "image_bytes": img_bytes,
    })
    st.rerun()

# Show history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            render_message(
                msg["content"],
                viz_b64=msg.get("visualization_base64"),
                chart_base64=msg.get("chart_base64"),
                image_bytes=msg.get("image_bytes"),
            )
        else:
            st.markdown(msg["content"])

# Input
if prompt := st.chat_input("Ask about the Titanic dataset..."):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = call_chat_api(prompt)
        text = response.get("text", "")
        viz_b64 = response.get("visualization_base64")
        chart_url = response.get("chart_url")
        img_bytes = _image_bytes_from_response(response)
        render_message(
            text,
            viz_b64=viz_b64,
            chart_url=response.get("chart_url"),
            chart_base64=response.get("chart_base64"),
            image_bytes=img_bytes,
        )
        st.session_state.messages.append({
            "role": "assistant",
            "content": text,
            "visualization_base64": viz_b64,
            "chart_base64": response.get("chart_base64"),
            "image_bytes": img_bytes,
        })

# Sidebar with example questions and help
with st.sidebar:
    with st.expander("How to use", expanded=False):
        st.markdown("""
        1. **Type** your question in the chat box at the bottom (plain English).
        2. **Examples:** *What % were male?*, *Average fare?*, *Show a histogram of ages*.
        3. **Click** any example below to ask it instantly.
        4. **Charts** appear in the chat when you ask for histograms or bar charts.
        """)
    st.markdown("### Example questions")
    examples = [
        "What percentage of passengers were male on the Titanic?",
        "Show me a histogram of passenger ages",
        "What was the average ticket fare?",
        "How many passengers embarked from each port?",
    ]
    for ex in examples:
        if st.button(ex, key=ex[:30], use_container_width=True):
            st.session_state.pending_question = ex
            st.rerun()

# Footer
st.divider()
st.markdown(
    '<p style="text-align: center; font-size: 0.85rem; opacity: 0.9;">'
    'Made with love by <strong>Manya Shukla</strong> © 2026 · '
    '<a href="tel:8005586588" style="text-decoration: none;">📞 8005586588</a>'
    '</p>',
    unsafe_allow_html=True,
)

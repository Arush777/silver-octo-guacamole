"""Streamlit demo UI for the Track 2 video captioning agent.

Run locally:   streamlit run app.py           (reads .env via config.py)
On Streamlit Community Cloud: set the same variables in the app's Secrets store.
"""
import os

import streamlit as st

# Copy Streamlit Cloud secrets into the environment BEFORE importing config, so the
# same config/pipeline code works locally (.env) and on Streamlit Cloud (st.secrets).
try:
    for _key, _value in st.secrets.items():
        os.environ.setdefault(_key, str(_value))
except Exception:
    pass  # no secrets file when running locally — .env covers it

import config
from llm_client import ClaudeClient, FireworksClient
from pipeline import STYLE_GUIDE, caption_video
from video_utils import resolve_video_url

# The graded pipeline defaults to CAPTION_ASSEMBLY=qwen_direct (Fireworks Qwen vision),
# which needs a FireworksClient. Only the legacy Claude assemblies use ClaudeClient.
_ASSEMBLY = (getattr(config, "CAPTION_ASSEMBLY", "qwen_direct") or "qwen_direct").strip().lower()
_USE_FIREWORKS = _ASSEMBLY == "qwen_direct"
_KEY_NAME = "FIREWORKS_API_KEY" if _USE_FIREWORKS else "ANTHROPIC_API_KEY"

EXAMPLE_CLIPS = {
    "Urban autumn boulevard (city traffic)": "clip://1860079-uhd_2560_1440_25fps.mp4",
    "Orange kitten in a garden": "clip://13825391-uhd_3840_2160_30fps.mp4",
    "Office worker at a computer": "clip://3044693-uhd_3840_2160_24fps.mp4",
}

STYLE_LABELS = {
    "formal": "🎩 Formal",
    "sarcastic": "🙄 Sarcastic",
    "humorous_tech": "🤓 Humorous (tech)",
    "humorous_non_tech": "😂 Humorous (non-tech)",
}


def _get_api_key() -> str:
    """Read the key fresh on every rerun — Streamlit secrets can be added after boot,
    and config.py's value is frozen at first import. Reads the key the active caption
    assembly needs (FIREWORKS_API_KEY for qwen_direct, else ANTHROPIC_API_KEY)."""
    key = os.environ.get(_KEY_NAME, "")
    if not key:
        try:
            key = st.secrets.get(_KEY_NAME, "")
        except Exception:
            pass
    return key


@st.cache_resource
def get_client(api_key: str):
    """Build the client the active assembly needs — mirrors main.py's _build_client so
    the demo runs the SAME pipeline as the graded image."""
    if _USE_FIREWORKS:
        return FireworksClient(
            api_key, config.FIREWORKS_MODEL_ID, config.FIREWORKS_BASE_URL,
        )
    model = (
        os.environ.get("CLAUDE_MODEL_ID", "")
        or os.environ.get("ANTHROPIC_MODEL_ID", "")
        or config.CLAUDE_MODEL_ID
    )
    return ClaudeClient(api_key, model)


st.set_page_config(page_title="Video Captioning Agent", page_icon="🎬", layout="centered")
st.title("🎬 Video Captioning Agent")
st.caption(
    "Paste any video URL (or pick an example clip), choose the caption styles, "
    "and the agent watches the clip and writes a caption in each tone."
)

source = st.radio("Video source", ["Example clip", "Custom URL"], horizontal=True)
if source == "Example clip":
    choice = st.selectbox("Clip", list(EXAMPLE_CLIPS))
    video_url = EXAMPLE_CLIPS[choice]
else:
    video_url = st.text_input("Direct video URL (mp4)", placeholder="https://...")

styles = st.multiselect(
    "Caption styles",
    options=list(STYLE_GUIDE),
    default=list(STYLE_GUIDE),
    format_func=lambda s: STYLE_LABELS.get(s, s),
)

play_url = resolve_video_url(video_url) if video_url else ""
if play_url:
    st.video(play_url)

if st.button("Generate captions", type="primary", disabled=not (video_url and styles)):
    api_key = _get_api_key()
    if not api_key:
        _example = "fw_..." if _USE_FIREWORKS else "sk-ant-..."
        st.error(
            f"{_KEY_NAME} is not set. Add it in the app's **Settings → Secrets** as\n\n"
            f'`{_KEY_NAME} = "{_example}"`\n\n'
            "then reboot the app (Manage app → ⋮ → Reboot)."
        )
        st.stop()
    client = get_client(api_key)
    try:
        with st.spinner("Watching the video and writing visually grounded captions..."):
            captions = caption_video(video_url, styles, client)
    except Exception as e:
        st.error(f"Captioning failed: {e}")
    else:
        for style in styles:
            st.subheader(STYLE_LABELS.get(style, style))
            st.markdown(f"> {captions.get(style, '') or '_no caption returned_'}")

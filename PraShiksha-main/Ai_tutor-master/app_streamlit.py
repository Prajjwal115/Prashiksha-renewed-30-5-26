"""
app.py - Prashiksha | Main Streamlit Application
Run: streamlit run app.py
"""
import streamlit as st
import streamlit.components.v1 as components
import time
import sys
import os
import html

sys.path.insert(0, os.path.dirname(__file__))

from backend.agent import AITutorAgent
from backend.session_manager import SessionManager
from backend.voice import VoiceModule
from backend.translator import TranslationModule, SUPPORTED_LANGUAGES

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Prashiksha",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main theme */
    .stApp { background: #0f0f1a; }
    .main .block-container { padding: 1.5rem 2rem; max-width: 1100px; }

    /* Sidebar */
    [data-testid="stSidebar"] { background: #161625; border-right: 1px solid #2a2a40; }

    /* Chat bubbles */
    .chat-user {
        background: #4f46e5;
        color: white; padding: 14px 18px; border-radius: 18px 18px 4px 18px;
        margin: 8px 0 8px 15%; font-size: 15px; line-height: 1.6;
        box-shadow: none;
    }
    .chat-bot {
        background: #1e1e30; color: #e2e8f0; padding: 14px 18px;
        border-radius: 18px 18px 18px 4px; margin: 8px 15% 8px 0;
        font-size: 15px; line-height: 1.6; border: 1px solid #2a2a40;
    }
    .chat-system {
        background: #1a2e1a; color: #86efac; padding: 10px 16px;
        border-radius: 12px; margin: 6px 20%; font-size: 14px;
        border: 1px solid #16a34a40; text-align: center;
    }

    /* Cards */
    .metric-card {
        background: #1e1e30; border: 1px solid #2a2a40;
        border-radius: 12px; padding: 16px; text-align: center;
    }
    .metric-value { font-size: 28px; font-weight: 700; color: #818cf8; }
    .metric-label { font-size: 13px; color: #94a3b8; margin-top: 4px; }

    /* Flashcard */
    .flashcard {
        background: #1e1e30; border: 2px solid #6366f1;
        border-radius: 16px; padding: 24px; margin: 12px 0;
        text-align: center; min-height: 120px;
    }
    .flashcard-question { font-size: 18px; color: #e2e8f0; font-weight: 500; }
    .flashcard-answer {
        font-size: 15px; color: #86efac; margin-top: 12px;
        padding-top: 12px; border-top: 1px solid #2a2a40;
    }

    /* Roadmap step */
    .roadmap-step {
        background: #1e1e30; border-left: 4px solid #6366f1;
        border-radius: 0 12px 12px 0; padding: 16px; margin: 8px 0;
    }
    .roadmap-step.completed { border-left-color: #22c55e; background: #1a2e1a; }
    .roadmap-step.active    { border-left-color: #f59e0b; background: #2a2214; }

    /* Response type buttons */
    .stButton > button {
        background: #1e1e30 !important; color: #c4b5fd !important;
        border: 1px solid #2a2a40 !important; border-radius: 8px !important;
        padding: 8px 14px !important; transition: none !important;
        box-shadow: none !important;
    }
    .stButton > button:hover {
        background: #6366f1 !important; color: white !important;
        border-color: #6366f1 !important;
    }

    /* Score badge */
    .score-good  { color: #4ade80; font-weight: 700; }
    .score-ok    { color: #fbbf24; font-weight: 700; }
    .score-bad   { color: #f87171; font-weight: 700; }

    /* Section headers */
    .section-header {
        font-size: 13px; text-transform: uppercase; letter-spacing: 1.5px;
        color: #6366f1; font-weight: 600; margin: 20px 0 10px;
    }

    .highlight-toolbar {
        background: transparent; border-bottom: 1px solid #2a2a40;
        padding: 2px 0 8px; margin: 0 0 12px 0;
    }
    .highlight-chip {
        display: inline-flex; align-items: center; gap: 6px; margin-right: 12px;
        color: #cbd5e1; font-size: 13px;
    }
    .highlight-swatch {
        display: inline-block; width: 15px; height: 15px; border-radius: 4px;
        border: 1px solid rgba(255,255,255,0.35);
    }
    .note-item {
        background: #1e1e30; border: 1px solid #2a2a40; border-radius: 10px;
        padding: 10px 12px; margin: 8px 0;
    }
    .note-title { color: #e2e8f0; font-weight: 700; font-size: 14px; }
    .note-meta { color: #94a3b8; font-size: 12px; margin: 2px 0 6px; }
    .note-body { color: #cbd5e1; font-size: 13px; line-height: 1.45; white-space: pre-wrap; }
    .api-wrench {
        position: fixed; right: 18px; bottom: 18px; z-index: 9999;
    }
    .floating-back {
        position: fixed; left: 58px; top: 12px; z-index: 10000;
    }

    /* Hide streamlit chrome */
    #MainMenu, footer, header, [data-testid="stToolbar"],
    [data-testid="stDecoration"], [data-testid="stStatusWidget"],
    [data-testid="stHeader"], .stDeployButton { visibility: hidden; height: 0; }
</style>
""", unsafe_allow_html=True)


# ─── State Initialization ─────────────────────────────────────────────────────
def init_state():
    defaults = {
        "user": None,           # User DB object dict
        "session_id": None,
        "topic": None,
        "response_type": None,
        "chat_history": [],     # [{"role": "user"|"assistant"|"system", "content": "..."}]
        "agent": None,
        "sm": None,
        "voice": None,
        "translator": None,
        "language": "en",
        "phase": "login",       # login → setup → type_select → chat → quiz → journey
        "current_flashcards": [],
        "current_card_idx": 0,
        "quiz_answers": [],
        "roadmap_data": None,
        "current_roadmap_step": 0,
        "last_response": "",
        "understanding_level": 0.5,
        "section_content": "",  # content since last quiz
        "voice_enabled": True,
        "quiz_pending": False,
        "notes": [],
        "notes_search": "",
        "notes_summary": "",
        "show_api_key_prompt": False,
        "api_key_unlocked": False,
        "api_key_error": "",
        "highlight_color": "#fff176",
        "sidebar_visible": True,
        "sidebar_view": "progress",
        "db_checked": False,
        "processed_note_nonce": "",
        "last_voice_content": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


def apply_sidebar_visibility():
    if st.session_state.sidebar_visible:
        return
    st.markdown("""
    <style>
        [data-testid="stSidebar"] { display: none; }
        section[data-testid="stSidebar"] + section { margin-left: 0; }
    </style>
    """, unsafe_allow_html=True)


def process_pending_highlight_note():
    params = st.query_params
    nonce = params.get("note_nonce", "")
    if not nonce or nonce == st.session_state.processed_note_nonce:
        return

    title = params.get("note_title", "").strip()
    content = params.get("note_content", "").strip()
    color = params.get("note_color", "").strip()
    if title and content:
        st.session_state.notes.append({
            "title": title,
            "content": content,
            "category": "Highlight",
            "topic": st.session_state.topic or "General",
            "mode": st.session_state.response_type or "General",
            "color": color,
            "created_at": time.strftime("%H:%M")
        })
        st.session_state.sidebar_visible = True
        st.session_state.sidebar_view = "notes"
        st.session_state.processed_note_nonce = nonce

    for key in ["note_nonce", "note_title", "note_content", "note_color"]:
        if key in params:
            del params[key]


apply_sidebar_visibility()
process_pending_highlight_note()


# ─── Helper: get/create SessionManager ────────────────────────────────────────
def get_sm() -> SessionManager:
    if st.session_state.sm is None:
        if st.session_state.db_checked:
            return None
        try:
            st.session_state.sm = SessionManager()
        except Exception as e:
            st.error(f"Database connection failed: {e}\n\nRunning in **demo mode** (no persistence).")
            st.session_state.sm = None
        finally:
            st.session_state.db_checked = True
    return st.session_state.sm

def get_agent() -> AITutorAgent:
    if st.session_state.agent is None:
        st.session_state.agent = AITutorAgent(
            understanding_level=st.session_state.understanding_level,
            language=st.session_state.language
        )
    return st.session_state.agent

def get_voice() -> VoiceModule:
    if st.session_state.voice is None:
        st.session_state.voice = VoiceModule(language=st.session_state.language)
    return st.session_state.voice

def get_translator() -> TranslationModule:
    if st.session_state.translator is None:
        st.session_state.translator = TranslationModule()
    return st.session_state.translator


# ─── Helper: save message ─────────────────────────────────────────────────────
def save_and_display_message(role: str, content: str, display: bool = True):
    st.session_state.chat_history.append({"role": role, "content": content})
    sm = get_sm()
    if sm and st.session_state.session_id:
        try:
            sm.save_message(st.session_state.session_id, role, content, st.session_state.language)
        except Exception:
            pass  # Demo mode: just keep in memory

def add_system_msg(content: str):
    st.session_state.chat_history.append({"role": "system", "content": content})


# ─── Helper: play voice ───────────────────────────────────────────────────────
def _escape_text(text: str) -> str:
    return html.escape(text or "").replace("\n", "<br>")


def persist_gemini_api_key(api_key: str):
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    lines = []
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as env_file:
            lines = env_file.read().splitlines()

    updated = False
    for idx, line in enumerate(lines):
        if line.strip().startswith("GEMINI_API_KEY="):
            lines[idx] = f"GEMINI_API_KEY={api_key}"
            updated = True
            break

    if not updated:
        lines.append(f"GEMINI_API_KEY={api_key}")

    with open(env_path, "w", encoding="utf-8") as env_file:
        env_file.write("\n".join(lines) + "\n")


def render_notes_sidebar():
    st.markdown('<div class="section-header">Notes</div>', unsafe_allow_html=True)
    st.caption("Highlight text, click the pencil, and add a heading to save a note.")

    notes = st.session_state.notes
    st.session_state.notes_search = st.text_input(
        "Search notes",
        value=st.session_state.notes_search,
        key="notes_search_input",
        label_visibility="collapsed",
        placeholder="Search saved notes..."
    )
    query = st.session_state.notes_search.lower().strip()
    if query:
        notes = [
            note for note in notes
            if query in note["title"].lower()
            or query in note["content"].lower()
            or query in note["category"].lower()
            or query in note["topic"].lower()
        ]

    st.caption(f"{len(notes)} saved note{'s' if len(notes) != 1 else ''}")

    grouped = {}
    for note in notes:
        grouped.setdefault(note["topic"], []).append(note)

    for topic, topic_notes in grouped.items():
        with st.expander(f"{topic} ({len(topic_notes)})", expanded=False):
            for note in reversed(topic_notes):
                st.markdown(
                    f"""
                    <div class="note-item">
                        <div class="note-title">{_escape_text(note['title'])}</div>
                        <div class="note-meta">{_escape_text(note['category'])} · {_escape_text(note['mode'])} · {note['created_at']}</div>
                        <div class="note-body">{_escape_text(note['content'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    if st.button("Summarize Notes with Gemini", key="summarize_notes", use_container_width=True):
        if not st.session_state.notes:
            st.warning("Save notes before summarizing.")
        else:
            with st.spinner("Summarizing saved notes..."):
                summary = get_agent().summarize_notes(st.session_state.notes)
                if st.session_state.language != "en":
                    summary = get_translator().translate(summary, st.session_state.language)
                st.session_state.notes_summary = summary

    if st.session_state.notes_summary:
        with st.expander("Notes Summary", expanded=True):
            st.markdown(_escape_text(st.session_state.notes_summary), unsafe_allow_html=True)


def render_highlight_toolbar():
    if st.session_state.response_type not in ("explanation", "summary"):
        return
    colors = {
        "Yellow": "#fff176",
        "Red": "#fca5a5",
        "Orange": "#fdba74",
        "Light Green": "#bbf7d0",
    }
    labels = list(colors.keys())
    current = next(
        (label for label, value in colors.items() if value == st.session_state.highlight_color),
        "Yellow"
    )
    st.markdown('<div class="highlight-toolbar">', unsafe_allow_html=True)
    selected = st.radio(
        "Highlight",
        labels,
        index=labels.index(current),
        horizontal=True,
        key="highlight_color_label",
        label_visibility="collapsed"
    )
    st.session_state.highlight_color = colors[selected]
    st.markdown('</div>', unsafe_allow_html=True)
    render_highlight_script(st.session_state.highlight_color)


def render_highlight_script(color: str):
    components.html(f"""
    <script>
    (() => {{
        const selectedColor = "{color}";
        const doc = window.parent.document;
        const storageKey = "prashiksha_highlights_" + window.parent.location.pathname;
        const saved = JSON.parse(window.parent.sessionStorage.getItem(storageKey) || "{{}}");

        function restoreHighlights() {{
            doc.querySelectorAll("[data-highlight-id]").forEach((node) => {{
                const id = node.getAttribute("data-highlight-id");
                if (saved[id]) node.innerHTML = saved[id];
            }});
        }}

        function saveHighlight(node) {{
            const id = node.getAttribute("data-highlight-id");
            if (!id) return;
            saved[id] = node.innerHTML;
            window.parent.sessionStorage.setItem(storageKey, JSON.stringify(saved));
        }}

        function removePencil() {{
            const old = doc.getElementById("prashiksha-highlight-pencil");
            if (old) old.remove();
        }}

        restoreHighlights();
        doc.removeEventListener("mouseup", window.prashikshaHighlightMouseup || (() => {{}}));
        window.prashikshaHighlightMouseup = function() {{
            setTimeout(() => {{
                removePencil();
                const selection = doc.getSelection();
                if (!selection || selection.rangeCount === 0 || selection.toString().trim().length === 0) return;
                const range = selection.getRangeAt(0);
                const container = range.commonAncestorContainer.nodeType === 1
                    ? range.commonAncestorContainer
                    : range.commonAncestorContainer.parentElement;
                const message = container && container.closest("[data-highlight-id]");
                if (!message) return;
                const rect = range.getBoundingClientRect();
                const pencil = doc.createElement("button");
                pencil.id = "prashiksha-highlight-pencil";
                pencil.type = "button";
                pencil.textContent = "✎";
                pencil.title = "Highlight and save as note";
                pencil.style.position = "fixed";
                pencil.style.left = `${{Math.min(rect.right + 5, window.parent.innerWidth - 34)}}px`;
                pencil.style.top = `${{Math.max(rect.bottom - 14, 8)}}px`;
                pencil.style.zIndex = "10000";
                pencil.style.width = "24px";
                pencil.style.height = "24px";
                pencil.style.borderRadius = "50%";
                pencil.style.border = "1px solid rgba(99,102,241,0.55)";
                pencil.style.background = "rgba(30,30,48,0.96)";
                pencil.style.color = "#e2e8f0";
                pencil.style.cursor = "pointer";
                pencil.style.fontSize = "13px";
                pencil.style.lineHeight = "20px";
                pencil.onclick = () => {{
                    const currentSelection = doc.getSelection();
                    if (!currentSelection || currentSelection.rangeCount === 0) return;
                    const currentRange = currentSelection.getRangeAt(0);
                    const selectedText = currentRange.toString().trim();
                    if (!selectedText) return;
                    const span = doc.createElement("span");
                    span.style.backgroundColor = selectedColor;
                    span.style.color = "#111827";
                    span.style.borderRadius = "2px";
                    span.style.padding = "0 1px";
                    try {{
                        currentRange.surroundContents(span);
                    }} catch (err) {{
                        currentRange.deleteContents();
                        span.textContent = selectedText;
                        currentRange.insertNode(span);
                    }}
                    currentSelection.removeAllRanges();
                    saveHighlight(message);
                    const heading = window.parent.prompt("Heading for this note");
                    if (heading && heading.trim()) {{
                        const params = new URLSearchParams(window.parent.location.search);
                        params.set("note_nonce", `${{Date.now()}}-${{Math.random().toString(16).slice(2)}}`);
                        params.set("note_title", heading.trim());
                        params.set("note_content", selectedText);
                        params.set("note_color", selectedColor);
                        window.parent.location.search = params.toString();
                    }}
                    removePencil();
                }};
                doc.body.appendChild(pencil);
            }}, 20);
        }};
        doc.addEventListener("mouseup", window.prashikshaHighlightMouseup);
    }})();
    </script>
    """, height=0)


def render_assistant_message(content: str, idx: int):
    if st.session_state.response_type in ("explanation", "summary"):
        st.markdown(
            f'<div class="chat-bot" data-highlight-id="assistant-{st.session_state.session_id or "demo"}-{idx}">{content}</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(f'<div class="chat-bot">{content}</div>', unsafe_allow_html=True)


def render_api_key_manager():
    if st.button("🔧", key="api_key_wrench", help="Gemini API key settings"):
        st.session_state.show_api_key_prompt = not st.session_state.show_api_key_prompt
    components.html("""
    <script>
    (() => {
        const doc = window.parent.document;
        const buttons = [...doc.querySelectorAll("button")];
        const wrench = buttons.reverse().find((button) => button.textContent.trim() === "🔧");
        if (!wrench) return;
        const wrapper = wrench.closest('[data-testid="stButton"]') || wrench.parentElement;
        wrapper.style.position = "fixed";
        wrapper.style.right = "18px";
        wrapper.style.bottom = "18px";
        wrapper.style.zIndex = "10000";
        wrench.style.width = "46px";
        wrench.style.height = "46px";
        wrench.style.borderRadius = "50%";
        wrench.style.fontSize = "20px";
        wrench.style.padding = "0";
        wrench.style.minWidth = "46px";
    })();
    </script>
    """, height=0)

    if not st.session_state.show_api_key_prompt:
        return

    with st.expander("Gemini API Key", expanded=True):
        if not st.session_state.api_key_unlocked:
            password = st.text_input("Password", type="password", key="api_key_password")
            if st.button("Unlock", key="unlock_api_key"):
                if password == "krish2006":
                    st.session_state.api_key_unlocked = True
                    st.session_state.api_key_error = ""
                    st.rerun()
                else:
                    st.session_state.api_key_error = "Incorrect password."
            if st.session_state.api_key_error:
                st.error(st.session_state.api_key_error)
        else:
            new_key = st.text_input("Gemini API key", type="password", key="new_gemini_api_key")
            if st.button("Save", key="save_gemini_api_key"):
                if new_key.strip():
                    os.environ["GEMINI_API_KEY"] = new_key.strip()
                    persist_gemini_api_key(new_key.strip())
                    st.session_state.agent = None
                    st.session_state.show_api_key_prompt = False
                    st.session_state.api_key_unlocked = False
                    st.session_state.api_key_error = ""
                    st.rerun()
                else:
                    st.warning("Enter a Gemini API key before saving.")


def render_top_right_noop_button():
    if not st.session_state.user:
        return
    if st.button("< Back", key="previous_page"):
        go_previous_page()
        st.rerun()
    components.html("""
    <script>
    (() => {
        const doc = window.parent.document;
        const buttons = [...doc.querySelectorAll("button")];
        const back = buttons.reverse().find((button) => button.textContent.trim() === "< Back");
        if (!back) return;
        const wrapper = back.closest('[data-testid="stButton"]') || back.parentElement;
        wrapper.style.position = "fixed";
        wrapper.style.left = "58px";
        wrapper.style.top = "12px";
        wrapper.style.zIndex = "10000";
        back.style.height = "34px";
        back.style.borderRadius = "8px";
        back.style.padding = "0 12px";
    })();
    </script>
    """, height=0)


def go_previous_page():
    previous = {
        "setup": "login",
        "type_select": "setup",
        "chat": "type_select",
        "quiz": "chat",
        "journey": "chat",
    }
    st.session_state.phase = previous.get(st.session_state.phase, st.session_state.phase)


def render_sidebar_toggle():
    label = "Menu" if not st.session_state.sidebar_visible else "Hide"
    if st.button(label, key="sidebar_visibility_toggle", help="Show or hide sidebar"):
        st.session_state.sidebar_visible = not st.session_state.sidebar_visible
        st.rerun()
    components.html("""
    <script>
    (() => {
        const doc = window.parent.document;
        const buttons = [...doc.querySelectorAll("button")];
        const toggle = buttons.reverse().find((button) => ["Menu", "Hide"].includes(button.textContent.trim()));
        if (!toggle) return;
        const wrapper = toggle.closest('[data-testid="stButton"]') || toggle.parentElement;
        wrapper.style.position = "fixed";
        wrapper.style.left = "12px";
        wrapper.style.top = "12px";
        wrapper.style.zIndex = "10000";
        toggle.style.width = "34px";
        toggle.style.height = "34px";
        toggle.style.borderRadius = "8px";
        toggle.style.padding = "0";
    })();
    </script>
    """, height=0)


def maybe_play_voice(text: str):
    if not st.session_state.voice_enabled:
        return
    if st.session_state.last_voice_content == text:
        return
    voice = get_voice()
    if not voice.is_available:
        return
    try:
        audio = voice.text_to_audio_bytes(text)
        if audio:
            st.audio(audio, format=f"audio/{voice.audio_format}", autoplay=False)
            st.session_state.last_voice_content = text
    except Exception:
        pass


# ─── Sidebar ──────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("## 🎓 Prashiksha")
        st.markdown("---")

        if st.session_state.user:
            st.markdown(f"**👤 {st.session_state.user['name']}**")
            level = st.session_state.understanding_level
            level_label = "🌱 Beginner" if level < 0.4 else "📖 Intermediate" if level < 0.7 else "🚀 Expert"
            st.markdown(f"Level: {level_label}")
            st.markdown(
                f"{'**' if level < 0.4 else ''}🌱 Beginner{'**' if level < 0.4 else ''}  \n"
                f"{'**' if 0.4 <= level < 0.7 else ''}📖 Intermediate{'**' if 0.4 <= level < 0.7 else ''}  \n"
                f"{'**' if level >= 0.7 else ''}🚀 Expert{'**' if level >= 0.7 else ''}"
            )
            st.progress(level)

            st.markdown("---")

            view_col1, view_col2 = st.columns(2)
            with view_col1:
                if st.button("Progress", key="sidebar_progress_view", use_container_width=True):
                    st.session_state.sidebar_view = "progress"
                    st.rerun()
            with view_col2:
                if st.button("Notes", key="sidebar_notes_view", use_container_width=True):
                    st.session_state.sidebar_view = "notes"
                    st.rerun()

            if st.session_state.sidebar_view == "notes":
                render_notes_sidebar()
                st.markdown("---")
                if st.button("Back to Progress", key="notes_back_to_progress", use_container_width=True):
                    st.session_state.sidebar_view = "progress"
                    st.rerun()
                return

            # Language selector
            st.markdown('<div class="section-header">Language</div>', unsafe_allow_html=True)
            lang_options = list(SUPPORTED_LANGUAGES.keys())
            lang_labels  = [SUPPORTED_LANGUAGES[l] for l in lang_options]
            current_idx  = lang_options.index(st.session_state.language) if st.session_state.language in lang_options else 0
            selected_lang = st.selectbox("Respond in:", lang_labels, index=current_idx, label_visibility="collapsed")
            new_lang = lang_options[lang_labels.index(selected_lang)]
            if new_lang != st.session_state.language:
                st.session_state.language = new_lang
                agent = get_agent()
                if agent:
                    agent.language = new_lang
                voice = get_voice()
                if voice:
                    voice.set_language(new_lang)
                sm = get_sm()
                if sm and st.session_state.user:
                    try:
                        sm.update_language(st.session_state.user["id"], new_lang)
                    except Exception:
                        pass

            # Voice toggle
            st.markdown('<div class="section-header">Voice</div>', unsafe_allow_html=True)
            st.session_state.voice_enabled = st.toggle("🔊 Read responses aloud", value=st.session_state.voice_enabled)

            st.markdown("---")

            # Session info
            if st.session_state.topic:
                st.markdown('<div class="section-header">Current Session</div>', unsafe_allow_html=True)
                st.markdown(f"📚 **{st.session_state.topic}**")
                st.markdown(f"Mode: `{st.session_state.response_type or 'Not set'}`")
                messages = [m for m in st.session_state.chat_history if m["role"] in ("user","assistant")]
                st.markdown(f"Messages: **{len(messages)}**")

            st.markdown("---")

            # User progress
            sm = get_sm()
            if sm:
                try:
                    progress = sm.get_user_progress(st.session_state.user["id"])
                    if progress:
                        st.markdown('<div class="section-header">Your Topics</div>', unsafe_allow_html=True)
                        for p in sorted(progress, key=lambda x: x["mastery_score"], reverse=True)[:5]:
                            score = p["mastery_score"]
                            color = "#4ade80" if score > 0.7 else "#fbbf24" if score > 0.4 else "#f87171"
                            st.markdown(
                                f"<div style='display:flex;justify-content:space-between;margin:4px 0;font-size:13px'>"
                                f"<span>{p['topic'][:20]}</span>"
                                f"<span style='color:{color}'>{score:.0%}</span></div>",
                                unsafe_allow_html=True
                            )
                except Exception:
                    pass

            st.markdown("---")

            # Controls
            col1, col2 = st.columns(2)
            with col1:
                if st.button("🔄 New Topic", use_container_width=True):
                    _pause_session()
                    for key in ["session_id","topic","response_type","chat_history",
                                "current_flashcards","roadmap_data","section_content",
                                "quiz_pending","quiz_answers","current_card_idx"]:
                        st.session_state[key] = [] if key in ("chat_history","current_flashcards","quiz_answers") else None
                    st.session_state.notes = []
                    st.session_state.notes_summary = ""
                    st.session_state.notes_search = ""
                    st.session_state.agent = None
                    st.session_state.phase = "setup"
                    st.rerun()
            with col2:
                if st.button("🏁 End Session", use_container_width=True):
                    st.session_state.phase = "journey"
                    st.rerun()


def _pause_session():
    sm = get_sm()
    if sm and st.session_state.session_id:
        try:
            sm.pause_session(st.session_state.session_id)
        except Exception:
            pass


# ─── Phase: Login ─────────────────────────────────────────────────────────────
def phase_login():
    st.markdown("<br>", unsafe_allow_html=True)
    col = st.columns([1, 2, 1])[1]
    with col:
        st.markdown("# 🎓 Prashiksha")
        st.markdown("*Your adaptive AI learning companion*")
        st.markdown("<br>", unsafe_allow_html=True)

        with st.form("login_form"):
            name  = st.text_input("Your name", placeholder="e.g. Rohan")
            email = st.text_input("Email", placeholder="rohan@example.com")
            lang  = st.selectbox("Preferred language",
                                  list(SUPPORTED_LANGUAGES.values()),
                                  index=0)
            submitted = st.form_submit_button("🚀 Start Learning", use_container_width=True)

        if submitted:
            if not name or not email:
                st.error("Please fill in your name and email.")
                return

            lang_code = [k for k,v in SUPPORTED_LANGUAGES.items() if v == lang][0]
            st.session_state.language = lang_code

            # Try DB; fallback to in-memory
            sm = get_sm()
            if sm:
                try:
                    user = sm.get_or_create_user(name, email, lang_code)
                    st.session_state.user = {
                        "id": user.id, "name": user.name,
                        "email": user.email, "language_pref": user.language_pref
                    }
                    # Check for active session to resume
                    active = sm.get_active_session(user.id)
                    if active:
                        st.session_state.session_id = active.id
                        st.session_state.topic = active.topic
                        st.session_state.response_type = active.response_type
                        history = sm.get_history(active.id)
                        st.session_state.chat_history = history
                        st.session_state.understanding_level = active.understanding_level
                        add_system_msg(f"✅ Resumed your session on **{active.topic}**! Picking up where you left off.")
                        st.session_state.phase = "chat"
                        st.rerun()
                        return
                except Exception as e:
                    st.warning(f"DB unavailable ({e}), running in demo mode.")
                    st.session_state.user = {"id": 1, "name": name, "email": email, "language_pref": lang_code}
            else:
                st.session_state.user = {"id": 1, "name": name, "email": email, "language_pref": lang_code}

            st.session_state.phase = "setup"
            st.rerun()


# ─── Phase: Setup (topic + optional resume) ───────────────────────────────────
def phase_setup():
    st.markdown(f"## 👋 Welcome back, {st.session_state.user['name']}!")
    st.markdown("**What do you want to learn today?**")
    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns([3, 1])
    with col1:
        topic = st.text_input("📚 Enter a topic or question",
                               placeholder="e.g. Recursion in Python, Photosynthesis, French Revolution...",
                               label_visibility="collapsed")
    with col2:
        go = st.button("Let's Go! →", use_container_width=True, type="primary")

    if go and topic.strip():
        st.session_state.topic = topic.strip()

        # Check for previous session on same topic
        sm = get_sm()
        if sm:
            try:
                prev = sm.get_last_session_for_topic(st.session_state.user["id"], topic.strip())
                if prev:
                    st.session_state["_prev_session"] = prev.id
            except Exception:
                pass

        st.session_state.phase = "type_select"
        st.rerun()

    # Quick topic suggestions
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Quick topics:**")
    cols = st.columns(5)
    suggestions = ["Machine Learning", "Photosynthesis", "World War II", "Python Basics", "Trigonometry"]
    for i, sug in enumerate(suggestions):
        with cols[i]:
            if st.button(sug, use_container_width=True):
                st.session_state.topic = sug
                st.session_state.phase = "type_select"
                st.rerun()


# ─── Phase: Response Type Selection ──────────────────────────────────────────
def phase_type_select():
    st.markdown(f"## 📚 Topic: *{st.session_state.topic}*")

    # Resume prompt if previous session found
    prev_id = st.session_state.get("_prev_session")
    if prev_id:
        st.info(f"🔄 You've studied this topic before! Want to resume your previous session?")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("▶️ Resume Previous Session"):
                sm = get_sm()
                if sm:
                    sm.resume_session(prev_id)
                    history = sm.get_history(prev_id)
                    st.session_state.session_id = prev_id
                    st.session_state.chat_history = history
                    add_system_msg(f"✅ Resumed! Continuing from where you left off on **{st.session_state.topic}**.")
                    st.session_state["_prev_session"] = None
                    st.session_state.phase = "chat"
                    st.rerun()
        with col2:
            if st.button("🆕 Start Fresh"):
                st.session_state["_prev_session"] = None
                st.rerun()
        return

    st.markdown("### How would you like to learn this?")
    st.markdown("<br>", unsafe_allow_html=True)

    TYPES = {
        "explanation": {
            "icon": "💡",
            "label": "Deep Explanation",
            "desc": "Comprehensive breakdown with examples and sub-topics"
        },
        "qa": {
            "icon": "❓",
            "label": "Q&A Mode",
            "desc": "Answer your specific question with concept elaboration"
        },
        "roadmap": {
            "icon": "🗺️",
            "label": "Roadmap Journey",
            "desc": "Step-by-step learning path from basics to advanced"
        },
        "summary": {
            "icon": "📋",
            "label": "Quick Summary",
            "desc": "Key points and definitions in a crisp format"
        },
        "practice": {
            "icon": "🏋️",
            "label": "Practice Problems",
            "desc": "Problems and exercises to apply your knowledge"
        }
    }

    cols = st.columns(3)
    type_keys = list(TYPES.keys())
    for i, (type_key, info) in enumerate(TYPES.items()):
        with cols[i % 3]:
            st.markdown(f"""
            <div style="background:#1e1e30;border:1px solid #2a2a40;border-radius:14px;padding:20px;margin:6px 0;text-align:center">
                <div style="font-size:36px">{info['icon']}</div>
                <div style="font-size:16px;font-weight:600;color:#c4b5fd;margin:8px 0">{info['label']}</div>
                <div style="font-size:13px;color:#94a3b8">{info['desc']}</div>
            </div>
            """, unsafe_allow_html=True)
            if st.button(f"Choose {info['label']}", key=f"type_{type_key}", use_container_width=True):
                _start_session(type_key)
                st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    note_col = st.columns(3)[0]
    with note_col:
        st.markdown("""
        <div style="background:#1e1e30;border:1px solid #2a2a40;border-radius:14px;padding:20px;margin:6px 0;text-align:center">
            <div style="font-size:36px">📝</div>
            <div style="font-size:16px;font-weight:600;color:#c4b5fd;margin:8px 0">Notes</div>
            <div style="font-size:13px;color:#94a3b8">Highlight generated text, click the pencil, and add a heading to save notes</div>
        </div>
        """, unsafe_allow_html=True)


def _start_session(response_type: str):
    st.session_state.response_type = response_type
    st.session_state.agent = None
    st.session_state.chat_history = []
    st.session_state.current_flashcards = []
    st.session_state.quiz_answers = []
    st.session_state.roadmap_data = None
    st.session_state.section_content = ""
    st.session_state.quiz_pending = False
    st.session_state.current_card_idx = 0
    st.session_state.current_roadmap_step = 0
    st.session_state.last_response = ""
    sm = get_sm()
    if sm:
        try:
            sess = sm.create_session(
                user_id=st.session_state.user["id"],
                topic=st.session_state.topic,
                response_type=response_type
            )
            st.session_state.session_id = sess.id
        except Exception:
            st.session_state.session_id = None

    # Prime the agent with initial content
    agent = get_agent()
    welcome = f"Great! Let's explore **{st.session_state.topic}**. I'll teach you using the {response_type} approach. Ready?"
    add_system_msg(welcome)

    # Auto-generate first response
    with st.spinner("Generating your personalized content..."):
        first_prompt = f"Please begin teaching me about: {st.session_state.topic}"
        response = agent.get_response(
            user_input=first_prompt,
            topic=st.session_state.topic,
            response_type=response_type,
            history=[]
        )
        # Translate if needed
        translator = get_translator()
        if st.session_state.language != "en":
            response = translator.translate(response, st.session_state.language)

        save_and_display_message("user", first_prompt)
        save_and_display_message("assistant", response)
        st.session_state.last_response = response
        st.session_state.section_content += response

        # Handle roadmap type specially
        if response_type == "roadmap":
            roadmap = agent.parse_roadmap(response)
            if roadmap:
                st.session_state.roadmap_data = roadmap
                sm = get_sm()
                if sm and st.session_state.session_id:
                    try:
                        sm.save_roadmap_steps(st.session_state.session_id, roadmap.get("steps", []))
                    except Exception:
                        pass

    st.session_state.phase = "chat"


# ─── Phase: Chat ──────────────────────────────────────────────────────────────
def phase_chat():
    render_highlight_toolbar()

    # Display chat history
    for idx, msg in enumerate(st.session_state.chat_history):
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-user">{msg["content"]}</div>', unsafe_allow_html=True)
        elif msg["role"] == "assistant":
            render_assistant_message(msg["content"], idx)
        elif msg["role"] == "system":
            st.markdown(f'<div class="chat-system">💬 {msg["content"]}</div>', unsafe_allow_html=True)

    # Voice play for last assistant message
    last_assistant = next(
        (m["content"] for m in reversed(st.session_state.chat_history) if m["role"] == "assistant"),
        None
    )
    if last_assistant:
        maybe_play_voice(last_assistant)

    st.markdown("<br>", unsafe_allow_html=True)

    # Roadmap progress bar
    if st.session_state.roadmap_data:
        render_roadmap_sidebar()

    # Quiz trigger button (show after enough content)
    content_len = len(st.session_state.section_content)
    if content_len > 300 and not st.session_state.quiz_pending:
        st.markdown("---")
        col1, col2, col3 = st.columns([2, 1, 1])
        with col2:
            if st.button("🃏 Test Yourself!", use_container_width=True):
                st.session_state.quiz_pending = True
                st.session_state.phase = "quiz"
                st.rerun()
        with col3:
            if st.button("🏁 End Session", use_container_width=True):
                st.session_state.phase = "journey"
                st.rerun()

    # Chat input
    st.markdown("---")
    with st.form("chat_form", clear_on_submit=True):
        col1, col2 = st.columns([5, 1])
        with col1:
            user_input = st.text_input(
                "Your message",
                placeholder="Ask a follow-up, say 'explain more', 'give an example', 'next topic'...",
                label_visibility="collapsed"
            )
        with col2:
            send = st.form_submit_button("Send →", use_container_width=True)

    if send and user_input.strip():
        _handle_chat(user_input.strip())
        st.rerun()


def _handle_chat(user_input: str):
    save_and_display_message("user", user_input)

    agent = get_agent()
    sm    = get_sm()

    # Check for special commands
    lower = user_input.lower()
    if any(k in lower for k in ["end session", "finish", "goodbye", "bye", "done learning"]):
        st.session_state.phase = "journey"
        return
    if any(k in lower for k in ["quiz", "test me", "flashcard", "test myself"]):
        st.session_state.quiz_pending = True
        st.session_state.phase = "quiz"
        return

    with st.spinner("Thinking..."):
        history = st.session_state.chat_history[:-1]  # exclude the message we just added
        response = agent.get_response(
            user_input=user_input,
            topic=st.session_state.topic,
            response_type=st.session_state.response_type,
            history=history
        )
        translator = get_translator()
        if st.session_state.language != "en":
            response = translator.translate(response, st.session_state.language)

        save_and_display_message("assistant", response)
        st.session_state.last_response = response
        st.session_state.section_content += "\n" + response

        # Every ~3 assistant messages, suggest a quiz
        assistant_msgs = sum(1 for m in st.session_state.chat_history if m["role"] == "assistant")
        if assistant_msgs > 0 and assistant_msgs % 3 == 0:
            add_system_msg("💡 You've covered a good chunk! Want to test yourself with some flashcards?")


def render_roadmap_sidebar():
    roadmap = st.session_state.roadmap_data
    if not roadmap:
        return
    steps = roadmap.get("steps", [])
    total = len(steps)
    done  = st.session_state.current_roadmap_step
    st.markdown(f"**🗺️ Roadmap: {roadmap.get('topic','')}** — Step {done+1}/{total}")
    st.progress(done / total if total else 0)
    if done < total and st.button(f"✅ Complete: {steps[done].get('title','')}", use_container_width=True):
        st.session_state.current_roadmap_step += 1
        sm = get_sm()
        if sm and st.session_state.session_id:
            try:
                sm.complete_roadmap_step(st.session_state.session_id, done + 1)
            except Exception:
                pass
        add_system_msg(f"✅ Completed step {done+1}: **{steps[done].get('title','')}**! Moving on...")
        st.rerun()
    st.markdown("---")


# ─── Phase: Quiz / Flashcards ─────────────────────────────────────────────────
def phase_quiz():
    st.markdown("## 🃏 Flashcard Quiz")
    st.markdown(f"*Testing your understanding of: **{st.session_state.topic}***")
    st.markdown("<br>", unsafe_allow_html=True)

    # Generate flashcards if not already done
    if not st.session_state.current_flashcards:
        with st.spinner("Generating flashcards..."):
            agent = get_agent()
            cards = agent.generate_flashcards(
                topic=st.session_state.topic,
                content=st.session_state.section_content
            )
            if not cards:
                st.error("Couldn't generate flashcards. Let's continue chatting!")
                st.session_state.phase = "chat"
                st.rerun()
                return
            st.session_state.current_flashcards = cards
            st.session_state.current_card_idx = 0
            st.session_state.quiz_answers = []

    cards = st.session_state.current_flashcards
    idx   = st.session_state.current_card_idx

    # All cards done
    if idx >= len(cards):
        _show_quiz_results()
        return

    # Current card
    card = cards[idx]
    st.markdown(f"**Question {idx+1} of {len(cards)}**")
    st.progress((idx) / len(cards))

    st.markdown(f"""
    <div class="flashcard">
        <div class="flashcard-question">{card['question']}</div>
    </div>
    """, unsafe_allow_html=True)

    with st.form(f"quiz_form_{idx}", clear_on_submit=True):
        answer = st.text_area("Your answer:", placeholder="Type your answer here...", height=100, label_visibility="collapsed")
        col1, col2 = st.columns(2)
        with col1:
            submit = st.form_submit_button("✅ Submit Answer", use_container_width=True)
        with col2:
            skip = st.form_submit_button("⏭️ Skip", use_container_width=True)

    if submit and answer.strip():
        with st.spinner("Evaluating..."):
            agent = get_agent()
            eval_result = agent.evaluate_answer(
                question=card["question"],
                correct_answer=card["answer"],
                user_answer=answer.strip()
            )

        is_correct = eval_result.get("is_correct", False)
        score      = eval_result.get("score", 0.0)
        feedback   = eval_result.get("feedback", "")
        explanation = eval_result.get("explanation", card["answer"])

        # Show result
        if is_correct:
            st.success(f"✅ {feedback}")
        elif score > 0.4:
            st.warning(f"🌟 Partially correct! {feedback}")
        else:
            st.error(f"❌ {feedback}")

        st.markdown(f"""
        <div class="flashcard">
            <div class="flashcard-question">{card['question']}</div>
            <div class="flashcard-answer">✅ Answer: {explanation}</div>
        </div>
        """, unsafe_allow_html=True)

        # Save attempt
        sm = get_sm()
        if sm and st.session_state.session_id:
            try:
                sm.save_quiz_attempt(
                    session_id=st.session_state.session_id,
                    topic=card.get("topic", st.session_state.topic),
                    question=card["question"],
                    correct_answer=card["answer"],
                    user_answer=answer.strip(),
                    is_correct=is_correct,
                    score=score
                )
            except Exception:
                pass

        st.session_state.quiz_answers.append({"card": card, "score": score, "is_correct": is_correct})

        time.sleep(0.5)
        st.session_state.current_card_idx += 1
        st.rerun()

    if skip:
        st.session_state.quiz_answers.append({"card": card, "score": 0.0, "is_correct": False})
        st.session_state.current_card_idx += 1
        st.rerun()


def _show_quiz_results():
    answers = st.session_state.quiz_answers
    if not answers:
        st.session_state.phase = "chat"
        st.rerun()
        return

    total   = len(answers)
    correct = sum(1 for a in answers if a["is_correct"])
    avg     = sum(a["score"] for a in answers) / total
    pct     = int(avg * 100)

    # Update understanding level
    agent = get_agent()
    scores = [a["score"] for a in answers]
    new_level = agent.update_understanding(scores)
    st.session_state.understanding_level = new_level
    sm = get_sm()
    if sm and st.session_state.session_id:
        try:
            sm.update_understanding(
                st.session_state.session_id, new_level,
                st.session_state.user["id"], st.session_state.topic
            )
        except Exception:
            pass

    # Results display
    st.markdown("## 📊 Quiz Results")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{correct}/{total}</div><div class="metric-label">Correct</div></div>', unsafe_allow_html=True)
    with col2:
        color = "score-good" if pct >= 70 else "score-ok" if pct >= 40 else "score-bad"
        st.markdown(f'<div class="metric-card"><div class="metric-value {color}">{pct}%</div><div class="metric-label">Score</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{new_level:.0%}</div><div class="metric-label">Understanding</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Identify weak topics
    weak = [a["card"].get("topic", st.session_state.topic) for a in answers if not a["is_correct"]]
    weak = list(set(weak))

    if pct >= 70:
        st.success("🎉 Excellent! You've got a strong understanding. Let's continue!")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("▶️ Continue Learning", use_container_width=True):
                st.session_state.current_flashcards = []
                st.session_state.quiz_answers = []
                st.session_state.section_content = ""
                st.session_state.quiz_pending = False
                st.session_state.phase = "chat"
                add_system_msg(f"🎯 Quiz done — {pct}% score! Great job! Let's keep going.")
                st.rerun()
        with col2:
            if st.button("🏁 End Session", use_container_width=True):
                st.session_state.phase = "journey"
                st.rerun()
    else:
        st.warning(f"📖 Some areas need more work ({100-pct}% of questions were tricky).")
        if weak:
            st.markdown(f"**Weak areas:** {', '.join(weak)}")

        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("🔄 Reteach Weak Topics", use_container_width=True):
                st.session_state.current_flashcards = []
                st.session_state.quiz_answers = []
                st.session_state.section_content = ""
                st.session_state.quiz_pending = False
                st.session_state.phase = "chat"
                # Trigger reteach
                with st.spinner("Preparing a new explanation..."):
                    for topic in weak[:2]:  # reteach top 2 weak topics
                        reteach_response = agent.reteach_topic(topic, st.session_state.chat_history)
                        translator = get_translator()
                        if st.session_state.language != "en":
                            reteach_response = translator.translate(reteach_response, st.session_state.language)
                        save_and_display_message("assistant", reteach_response)
                        st.session_state.section_content += reteach_response
                add_system_msg(f"🔄 Let's revisit the tricky parts with a fresh approach!")
                st.rerun()
        with col2:
            if st.button("▶️ Continue Anyway", use_container_width=True):
                st.session_state.current_flashcards = []
                st.session_state.quiz_answers = []
                st.session_state.section_content = ""
                st.session_state.quiz_pending = False
                st.session_state.phase = "chat"
                add_system_msg(f"Moving on! Feel free to ask if anything is still unclear.")
                st.rerun()
        with col3:
            if st.button("🏁 End Session", use_container_width=True):
                st.session_state.phase = "journey"
                st.rerun()


# ─── Phase: Journey Summary ───────────────────────────────────────────────────
def phase_journey():
    sm  = get_sm()
    if sm and st.session_state.session_id:
        try:
            sm.end_session(st.session_state.session_id)
        except Exception:
            pass

    st.markdown("## 🏁 Your Learning Journey")
    st.markdown(f"*Session on: **{st.session_state.topic}***")
    st.markdown("<br>", unsafe_allow_html=True)

    # Build progress data
    if sm and st.session_state.session_id:
        try:
            journey_data = sm.get_session_journey_data(
                session_id=st.session_state.session_id,
                user_id=st.session_state.user["id"],
                topic=st.session_state.topic or "General"
            )
        except Exception:
            journey_data = _build_local_journey_data()
    else:
        journey_data = _build_local_journey_data()

    # Summary metrics
    qr = journey_data.get("quiz_results", {})
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        mins = journey_data.get("session_duration_minutes", 0)
        st.markdown(f'<div class="metric-card"><div class="metric-value">{mins}</div><div class="metric-label">Minutes</div></div>', unsafe_allow_html=True)
    with col2:
        msgs = journey_data.get("messages_exchanged", len(st.session_state.chat_history))
        st.markdown(f'<div class="metric-card"><div class="metric-value">{msgs}</div><div class="metric-label">Messages</div></div>', unsafe_allow_html=True)
    with col3:
        acc = qr.get("accuracy_percent", 0)
        st.markdown(f'<div class="metric-card"><div class="metric-value">{acc:.0f}%</div><div class="metric-label">Quiz Accuracy</div></div>', unsafe_allow_html=True)
    with col4:
        level = journey_data.get("understanding_level", st.session_state.understanding_level)
        st.markdown(f'<div class="metric-card"><div class="metric-value">{level:.0%}</div><div class="metric-label">Mastery</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # AI-generated journey summary
    with st.spinner("Generating your personalized journey summary..."):
        agent = get_agent()
        summary = agent.generate_journey_summary(journey_data)
        translator = get_translator()
        if st.session_state.language != "en":
            summary = translator.translate(summary, st.session_state.language)

    st.markdown(f'<div class="chat-bot">{summary}</div>', unsafe_allow_html=True)
    maybe_play_voice(summary)

    st.markdown("<br>", unsafe_allow_html=True)

    # Roadmap completion
    if st.session_state.roadmap_data:
        steps = st.session_state.roadmap_data.get("steps", [])
        done  = st.session_state.current_roadmap_step
        st.markdown("### 🗺️ Roadmap Progress")
        for i, step in enumerate(steps):
            status = "completed" if i < done else "active" if i == done else ""
            icon   = "✅" if i < done else "🔵" if i == done else "⚪"
            st.markdown(f"""
            <div class="roadmap-step {status}">
                {icon} <strong>Step {i+1}: {step.get('title','')}</strong>
                <div style="font-size:13px;color:#94a3b8;margin-top:4px">{step.get('content','')[:100]}...</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("📚 Study Another Topic", use_container_width=True, type="primary"):
            for key in ["session_id","topic","response_type","chat_history","current_flashcards",
                        "roadmap_data","section_content","quiz_pending","quiz_answers",
                        "current_card_idx","current_roadmap_step","last_response",
                        "notes","notes_summary","notes_search"]:
                st.session_state[key] = (
                    [] if key in ("chat_history","current_flashcards","quiz_answers","notes") else
                    0  if key in ("current_card_idx","current_roadmap_step") else
                    "" if key in ("notes_summary","notes_search") else
                    None
                )
            st.session_state.section_content = ""
            st.session_state.agent = None
            st.session_state.phase = "setup"
            st.rerun()
    with col2:
        if st.button("🔚 Logout", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            init_state()
            st.rerun()


def _build_local_journey_data() -> dict:
    history = st.session_state.chat_history
    return {
        "topic": st.session_state.topic or "General",
        "session_duration_minutes": 0,
        "messages_exchanged": sum(1 for m in history if m["role"] in ("user","assistant")),
        "quiz_results": {
            "total_questions": len(st.session_state.quiz_answers),
            "correct_answers": sum(1 for a in st.session_state.quiz_answers if a.get("is_correct")),
            "average_score": sum(a.get("score",0) for a in st.session_state.quiz_answers) / max(len(st.session_state.quiz_answers),1),
            "accuracy_percent": round(
                sum(a.get("score",0) for a in st.session_state.quiz_answers) / max(len(st.session_state.quiz_answers),1) * 100, 1
            )
        },
        "understanding_level": st.session_state.understanding_level,
        "weak_topics": [],
        "roadmap_progress": {"total_steps": 0, "completed_steps": 0, "completed_titles": []},
        "overall_progress": []
    }


# ─── Main Router ──────────────────────────────────────────────────────────────
phase = st.session_state.phase

if phase != "login":
    render_sidebar_toggle()
    if st.session_state.sidebar_visible:
        render_sidebar()

if phase != "login":
    render_top_right_noop_button()

if phase == "login":
    phase_login()
elif phase == "setup":
    phase_setup()
elif phase == "type_select":
    phase_type_select()
elif phase == "chat":
    phase_chat()
elif phase == "quiz":
    phase_quiz()
elif phase == "journey":
    phase_journey()

if phase == "login":
    render_api_key_manager()

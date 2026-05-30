"""
app.py - Prashiksha | Flask Server Backend
Serves HTML, CSS, and JS frontend, and handles LLM + voice + database APIs.
"""
import os
import sys
import time
import html
import uuid
import re
from datetime import datetime
from flask import Flask, render_template, request, jsonify, Response, send_file
import io
from dotenv import load_dotenv

# Ensure backend package can be imported
sys.path.insert(0, os.path.dirname(__file__))

from backend.agent import AITutorAgent
from backend.session_manager import SessionManager
from backend.voice import VoiceModule
from backend.translator import TranslationModule, SUPPORTED_LANGUAGES

load_dotenv()

app = Flask(__name__, template_folder='templates')
app.secret_key = os.urandom(24)

# Global variables for singletons
_agent_instance = None
_voice_instance = None
_translator_instance = None
_sm_instance = None
_db_checked = False
_db_available = True

# Demo Mode In-Memory Store
demo_store = {
    "users": {},          # user_id (int) -> user_dict
    "emails": {},         # email -> user_id (int)
    "sessions": {},       # session_id (int) -> session_dict
    "progress": {},       # user_id (int) -> list of progress_dicts
    "notes": {},          # user_id (int) -> list of note_dicts
    "roadmap_steps": {},  # session_id (int) -> list of roadmap_steps
    "quiz_attempts": {},  # session_id (int) -> list of quiz_attempts
    "messages": {},       # session_id (int) -> list of message_dicts
    "user_id_counter": 1,
    "session_id_counter": 1
}

def get_sm():
    global _sm_instance, _db_checked, _db_available
    if not _db_checked:
        try:
            _sm_instance = SessionManager()
            _db_available = True
            print("✅ Database connected successfully.")
        except Exception as e:
            print(f"⚠️ Database connection failed: {e}. Running in Demo Mode (In-Memory).")
            _sm_instance = None
            _db_available = False
        finally:
            _db_checked = True
    return _sm_instance

def get_agent(understanding_level=0.5, language="en"):
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = AITutorAgent(understanding_level=understanding_level, language=language)
    else:
        _agent_instance.understanding_level = understanding_level
        _agent_instance.language = language
    return _agent_instance

def get_voice(language="en"):
    global _voice_instance
    if _voice_instance is None:
        _voice_instance = VoiceModule(language=language)
    else:
        _voice_instance.set_language(language)
    return _voice_instance

def get_translator():
    global _translator_instance
    if _translator_instance is None:
        _translator_instance = TranslationModule()
    return _translator_instance

def persist_gemini_api_key(api_key: str):
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    lines = []
    if os.path.exists(env_path):
        try:
            with open(env_path, "r", encoding="utf-8") as env_file:
                lines = env_file.read().splitlines()
        except Exception:
            pass

    updated = False
    for idx, line in enumerate(lines):
        if line.strip().startswith("GEMINI_API_KEY="):
            lines[idx] = f"GEMINI_API_KEY={api_key}"
            updated = True
            break

    if not updated:
        lines.append(f"GEMINI_API_KEY={api_key}")

    try:
        with open(env_path, "w", encoding="utf-8") as env_file:
            env_file.write("\n".join(lines) + "\n")
    except Exception as e:
        print(f"Failed to persist API Key to .env: {e}")

# ─── Static & Page Routing ───────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

# ─── Auth API ─────────────────────────────────────────────────────────────────

@app.route("/api/login", methods=["POST"])
def api_login():
    data = request.json or {}
    name = data.get("name", "").strip()
    email = data.get("email", "").strip().lower()
    language = data.get("language", "en").strip()

    if not name or not email:
        return jsonify({"error": "Please provide your name and email."}), 400

    sm = get_sm()
    user_info = {}
    active_session_info = None

    if _db_available and sm:
        try:
            user = sm.get_or_create_user(name, email, language)
            user_info = {
                "id": user.id,
                "name": user.name,
                "email": user.email,
                "language_pref": user.language_pref
            }
            # Check for active session to resume
            active = sm.get_active_session(user.id)
            if active:
                history = sm.get_history(active.id)
                # Roadmap steps check
                roadmap_steps = []
                if active.response_type == "roadmap":
                    roadmap_steps = sm.get_roadmap_steps(active.id)

                active_session_info = {
                    "session_id": active.id,
                    "topic": active.topic,
                    "response_type": active.response_type,
                    "understanding_level": active.understanding_level,
                    "chat_history": history,
                    "roadmap_steps": roadmap_steps
                }
        except Exception as e:
            print(f"DB Error during login, falling back to Demo Mode: {e}")
            user_info = None

    # In-memory Demo mode fallback
    if not user_info:
        if email in demo_store["emails"]:
            user_id = demo_store["emails"][email]
            user = demo_store["users"][user_id]
            # Update last login
            user["last_login"] = datetime.utcnow().isoformat()
            if language != "en":
                user["language_pref"] = language
        else:
            user_id = demo_store["user_id_counter"]
            demo_store["user_id_counter"] += 1
            user = {
                "id": user_id,
                "name": name,
                "email": email,
                "language_pref": language,
                "created_at": datetime.utcnow().isoformat(),
                "last_login": datetime.utcnow().isoformat()
            }
            demo_store["users"][user_id] = user
            demo_store["emails"][email] = user_id
            demo_store["progress"][user_id] = []
            demo_store["notes"][user_id] = []

        user_info = {
            "id": user["id"],
            "name": user["name"],
            "email": user["email"],
            "language_pref": user["language_pref"]
        }

        # Check in-memory for active sessions
        active_sess = None
        for s_id, s in demo_store["sessions"].items():
            if s["user_id"] == user["id"] and s["status"] == "active":
                active_sess = s
                break

        if active_sess:
            s_id = active_sess["id"]
            active_session_info = {
                "session_id": s_id,
                "topic": active_sess["topic"],
                "response_type": active_sess["response_type"],
                "understanding_level": active_sess["understanding_level"],
                "chat_history": demo_store["messages"].get(s_id, []),
                "roadmap_steps": demo_store["roadmap_steps"].get(s_id, [])
            }

    return jsonify({
        "user": user_info,
        "active_session": active_session_info,
        "db_mode": _db_available
    })

# ─── Setup API ────────────────────────────────────────────────────────────────

@app.route("/api/setup", methods=["POST"])
def api_setup():
    data = request.json or {}
    user_id = int(data.get("user_id", 0))
    topic = data.get("topic", "").strip()

    if not topic or not user_id:
        return jsonify({"error": "Missing user_id or topic."}), 400

    sm = get_sm()
    prev_session_id = None

    if _db_available and sm:
        try:
            prev = sm.get_last_session_for_topic(user_id, topic)
            if prev:
                prev_session_id = prev.id
        except Exception as e:
            print(f"DB Error checking topic, falling back: {e}")

    if prev_session_id is None:
        # Check in-memory fallback
        for s_id, s in demo_store["sessions"].items():
            if s["user_id"] == user_id and s["topic"].lower() == topic.lower():
                if s["status"] in ("paused", "completed"):
                    prev_session_id = s_id
                    break

    return jsonify({"prev_session_id": prev_session_id})

# ─── Resume Session API ───────────────────────────────────────────────────────

@app.route("/api/resume_session", methods=["POST"])
def api_resume_session():
    data = request.json or {}
    session_id = int(data.get("session_id", 0))

    if not session_id:
        return jsonify({"error": "Missing session_id."}), 400

    sm = get_sm()
    resumed_data = None

    if _db_available and sm:
        try:
            sess = sm.resume_session(session_id)
            if sess:
                history = sm.get_history(session_id)
                roadmap_steps = []
                if sess.response_type == "roadmap":
                    roadmap_steps = sm.get_roadmap_steps(session_id)

                resumed_data = {
                    "session_id": sess.id,
                    "topic": sess.topic,
                    "response_type": sess.response_type,
                    "understanding_level": sess.understanding_level,
                    "chat_history": history,
                    "roadmap_steps": roadmap_steps
                }
        except Exception as e:
            print(f"DB Error resuming session, falling back: {e}")

    if not resumed_data:
        # In-memory fallback
        sess = demo_store["sessions"].get(session_id)
        if sess:
            sess["status"] = "active"
            resumed_data = {
                "session_id": session_id,
                "topic": sess["topic"],
                "response_type": sess["response_type"],
                "understanding_level": sess["understanding_level"],
                "chat_history": demo_store["messages"].get(session_id, []),
                "roadmap_steps": demo_store["roadmap_steps"].get(session_id, [])
            }

    if not resumed_data:
        return jsonify({"error": "Session not found."}), 404

    return jsonify(resumed_data)

# ─── Start Session API ────────────────────────────────────────────────────────

@app.route("/api/start_session", methods=["POST"])
def api_start_session():
    data = request.json or {}
    user_id = int(data.get("user_id", 0))
    topic = data.get("topic", "").strip()
    response_type = data.get("response_type", "explanation").strip()
    language = data.get("language", "en").strip()

    if not user_id or not topic or not response_type:
        return jsonify({"error": "Missing required start parameters."}), 400

    sm = get_sm()
    session_id = None

    # Handle DB session creation
    if _db_available and sm:
        try:
            sess = sm.create_session(user_id=user_id, topic=topic, response_type=response_type)
            session_id = sess.id
        except Exception as e:
            print(f"DB Error creating session, using Demo Mode: {e}")

    # Fallback to In-Memory session creation
    if session_id is None:
        session_id = demo_store["session_id_counter"]
        demo_store["session_id_counter"] += 1
        demo_store["sessions"][session_id] = {
            "id": session_id,
            "user_id": user_id,
            "topic": topic,
            "response_type": response_type,
            "status": "active",
            "understanding_level": 0.5,
            "started_at": datetime.utcnow().isoformat(),
            "ended_at": None
        }
        demo_store["messages"][session_id] = []
        demo_store["roadmap_steps"][session_id] = []
        demo_store["quiz_attempts"][session_id] = []

        # Increment sessions count in progress
        found = False
        for p in demo_store["progress"][user_id]:
            if p["topic"].lower() == topic.lower():
                p["sessions_count"] += 1
                found = True
                break
        if not found:
            demo_store["progress"][user_id].append({
                "topic": topic,
                "mastery_score": 0.0,
                "sessions_count": 1,
                "last_visited": datetime.utcnow().isoformat()
            })

    # Prime Agent and get response
    agent = get_agent(understanding_level=0.5, language=language)
    first_prompt = f"Please begin teaching me about: {topic}"

    try:
        response = agent.get_response(
            user_input=first_prompt,
            topic=topic,
            response_type=response_type,
            history=[]
        )
        translator = get_translator()
        if language != "en":
            response = translator.translate(response, language)
    except Exception as e:
        print(f"Gemini API Error: {e}")
        response = f"Welcome! I am ready to teach you about **{topic}** using a **{response_type}** method. (Please check that your Gemini API Key is valid under settings 🔧)"

    # Build initial chat history
    chat_history = [
        {"role": "system", "content": f"Great! Let's explore **{topic}**. I'll teach you using the {response_type} approach. Ready?"},
        {"role": "user", "content": first_prompt},
        {"role": "assistant", "content": response}
    ]

    # Save to DB / memory
    if _db_available and sm:
        try:
            sm.save_message(session_id, "user", first_prompt, language)
            sm.save_message(session_id, "assistant", response, language)
        except Exception as e:
            print(f"DB Error saving initial messages: {e}")

    # Fallback to memory
    if not _db_available or not sm:
        demo_store["messages"][session_id].extend(chat_history)

    # Handle roadmap parsing and persistence
    roadmap_data = None
    if response_type == "roadmap":
        roadmap = agent.parse_roadmap(response)
        if roadmap:
            roadmap_data = roadmap
            steps = roadmap.get("steps", [])
            if _db_available and sm:
                try:
                    sm.save_roadmap_steps(session_id, steps)
                except Exception as e:
                    print(f"DB Error saving roadmap steps: {e}")
            else:
                for idx, s in enumerate(steps):
                    demo_store["roadmap_steps"][session_id].append({
                        "step": s.get("step", idx+1),
                        "title": s.get("title", ""),
                        "content": s.get("content", ""),
                        "is_completed": False
                    })

    # Return structured roadmap steps
    roadmap_steps = []
    if _db_available and sm:
        try:
            roadmap_steps = sm.get_roadmap_steps(session_id)
        except Exception:
            pass
    else:
        roadmap_steps = demo_store["roadmap_steps"].get(session_id, [])

    return jsonify({
        "session_id": session_id,
        "chat_history": chat_history,
        "roadmap_data": roadmap_data,
        "roadmap_steps": roadmap_steps,
        "understanding_level": 0.5
    })

# ─── Chat API ─────────────────────────────────────────────────────────────────

@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.json or {}
    session_id = int(data.get("session_id", 0))
    user_id = int(data.get("user_id", 0))
    topic = data.get("topic", "").strip()
    response_type = data.get("response_type", "explanation").strip()
    language = data.get("language", "en").strip()
    user_input = data.get("message", "").strip()
    chat_history = data.get("chat_history", [])
    understanding_level = float(data.get("understanding_level", 0.5))

    if not session_id or not user_input:
        return jsonify({"error": "Missing session_id or message."}), 400

    # Check for End/Quiz Commands
    lower = user_input.lower()
    if any(k in lower for k in ["end session", "finish", "goodbye", "bye", "done learning"]):
        return jsonify({"trigger_phase": "journey"})
    if any(k in lower for k in ["quiz", "test me", "flashcard", "test myself"]):
        return jsonify({"trigger_phase": "quiz"})

    sm = get_sm()

    # Save user message to database/memory
    if _db_available and sm:
        try:
            sm.save_message(session_id, "role", user_input, language)
        except Exception as e:
            print(f"DB Error saving user message: {e}")
    else:
        demo_store["messages"].setdefault(session_id, []).append({"role": "user", "content": user_input})

    # Generate chatbot response
    agent = get_agent(understanding_level=understanding_level, language=language)
    try:
        # Format history for agent (excluding system messages)
        agent_history = [m for m in chat_history if m["role"] in ("user", "assistant")]
        response = agent.get_response(
            user_input=user_input,
            topic=topic,
            response_type=response_type,
            history=agent_history
        )
        translator = get_translator()
        if language != "en":
            response = translator.translate(response, language)
    except Exception as e:
        print(f"Gemini API Chat Error: {e}")
        response = "I encountered an error trying to formulate my response. Please check your network connection or Gemini API key settings."

    # Save bot response
    if _db_available and sm:
        try:
            sm.save_message(session_id, "assistant", response, language)
        except Exception as e:
            print(f"DB Error saving bot response: {e}")
    else:
        demo_store["messages"].setdefault(session_id, []).append({"role": "assistant", "content": response})

    # Suggestions Trigger: If bot responses count is multiple of 3
    assistant_count = sum(1 for m in chat_history if m["role"] == "assistant") + 1
    system_suggestion = None
    if assistant_count > 0 and assistant_count % 3 == 0:
        system_suggestion = "💡 You've covered a good chunk! Want to test yourself with some flashcards?"
        if not _db_available or not sm:
            demo_store["messages"][session_id].append({"role": "system", "content": system_suggestion})

    return jsonify({
        "response": response,
        "system_suggestion": system_suggestion
    })

# ─── Flashcards API ───────────────────────────────────────────────────────────

@app.route("/api/get_flashcards", methods=["POST"])
def api_get_flashcards():
    data = request.json or {}
    topic = data.get("topic", "").strip()
    section_content = data.get("section_content", "").strip()

    if not topic or not section_content:
        return jsonify({"error": "Missing topic or content for flashcard generation."}), 400

    agent = get_agent()
    try:
        cards = agent.generate_flashcards(topic=topic, content=section_content)
        if not cards:
            return jsonify({"error": "Empty cards list received."}), 500
    except Exception as e:
        print(f"Failed to generate flashcards: {e}")
        return jsonify({"error": str(e)}), 500

    return jsonify({"flashcards": cards})

# ─── Evaluate Answer API ──────────────────────────────────────────────────────

@app.route("/api/evaluate_answer", methods=["POST"])
def api_evaluate_answer():
    data = request.json or {}
    session_id = int(data.get("session_id", 0))
    topic = data.get("topic", "").strip()
    question = data.get("question", "").strip()
    correct_answer = data.get("correct_answer", "").strip()
    user_answer = data.get("user_answer", "").strip()

    if not session_id or not question or not correct_answer:
        return jsonify({"error": "Missing parameters for evaluation."}), 400

    agent = get_agent()
    try:
        eval_result = agent.evaluate_answer(
            question=question,
            correct_answer=correct_answer,
            user_answer=user_answer
        )
    except Exception as e:
        print(f"Failed to evaluate answer: {e}")
        eval_result = {
            "is_correct": False,
            "score": 0.0,
            "feedback": "Evaluation failed. Assuming wrong answer.",
            "explanation": correct_answer
        }

    is_correct = eval_result.get("is_correct", False)
    score = eval_result.get("score", 0.0)
    feedback = eval_result.get("feedback", "")
    explanation = eval_result.get("explanation", correct_answer)

    sm = get_sm()
    if _db_available and sm:
        try:
            sm.save_quiz_attempt(
                session_id=session_id,
                topic=topic,
                question=question,
                correct_answer=correct_answer,
                user_answer=user_answer,
                is_correct=is_correct,
                score=score
            )
        except Exception as e:
            print(f"DB Error saving quiz attempt: {e}")
    else:
        demo_store["quiz_attempts"].setdefault(session_id, []).append({
            "topic": topic,
            "question": question,
            "correct_answer": correct_answer,
            "user_answer": user_answer,
            "is_correct": is_correct,
            "score": score
        })

    return jsonify({
        "is_correct": is_correct,
        "score": score,
        "feedback": feedback,
        "explanation": explanation
    })

# ─── Quiz Results API ─────────────────────────────────────────────────────────

@app.route("/api/quiz_results", methods=["POST"])
def api_quiz_results():
    data = request.json or {}
    session_id = int(data.get("session_id", 0))
    user_id = int(data.get("user_id", 0))
    topic = data.get("topic", "").strip()
    scores = data.get("scores", [])

    if not session_id or not user_id or not topic:
        return jsonify({"error": "Missing parameters."}), 400

    agent = get_agent()
    new_level = agent.update_understanding(scores)

    sm = get_sm()
    weak_topics = []

    if _db_available and sm:
        try:
            sm.update_understanding(session_id, new_level, user_id, topic)
            weak_topics = sm.get_weak_topics(session_id)
        except Exception as e:
            print(f"DB Error updating understanding: {e}")
    else:
        # Fallback in-memory
        sess = demo_store["sessions"].get(session_id)
        if sess:
            sess["understanding_level"] = new_level

        # Update mastery progress
        for p in demo_store["progress"][user_id]:
            if p["topic"].lower() == topic.lower():
                p["mastery_score"] = round((p["mastery_score"] * 0.6) + (new_level * 0.4), 2)
                p["last_visited"] = datetime.utcnow().isoformat()
                break

        # Calculate weak topics locally
        attempts = demo_store["quiz_attempts"].get(session_id, [])
        topic_scores = {}
        for a in attempts:
            topic_scores.setdefault(a["topic"], []).append(a["score"])
        weak_topics = [t for t, sc in topic_scores.items() if (sum(sc) / len(sc)) < 0.5]

    return jsonify({
        "new_level": new_level,
        "weak_topics": weak_topics
    })

# ─── Reteach API ──────────────────────────────────────────────────────────────

@app.route("/api/reteach", methods=["POST"])
def api_reteach():
    data = request.json or {}
    topic = data.get("topic", "").strip()
    chat_history = data.get("chat_history", [])
    language = data.get("language", "en").strip()

    if not topic:
        return jsonify({"error": "Missing topic."}), 400

    agent = get_agent()
    try:
        agent_history = [m for m in chat_history if m["role"] in ("user", "assistant")]
        response = agent.reteach_topic(topic, agent_history)
        translator = get_translator()
        if language != "en":
            response = translator.translate(response, language)
    except Exception as e:
        print(f"Reteach error: {e}")
        response = f"Let's review the concepts about **{topic}** from a different angle! What parts feel most confusing right now?"

    return jsonify({"response": response})

# ─── Complete Roadmap Step API ────────────────────────────────────────────────

@app.route("/api/complete_roadmap_step", methods=["POST"])
def api_complete_roadmap_step():
    data = request.json or {}
    session_id = int(data.get("session_id", 0))
    step_number = int(data.get("step_number", 0))

    if not session_id or not step_number:
        return jsonify({"error": "Missing session_id or step_number."}), 400

    sm = get_sm()
    if _db_available and sm:
        try:
            sm.complete_roadmap_step(session_id, step_number)
        except Exception as e:
            print(f"DB Error completing roadmap step: {e}")
    else:
        steps = demo_store["roadmap_steps"].get(session_id, [])
        for s in steps:
            if s["step"] == step_number:
                s["is_completed"] = True
                break

    return jsonify({"success": True})

# ─── TTS API ──────────────────────────────────────────────────────────────────

@app.route("/api/get_audio")
def api_get_audio():
    text = request.args.get("text", "").strip()
    language = request.args.get("language", "en").strip()

    if not text:
        return "Missing text.", 400

    voice = get_voice(language)
    if not voice.is_available:
        return "TTS Voice system unavailable.", 503

    try:
        audio_bytes = voice.text_to_audio_bytes(text)
        if not audio_bytes:
            return "Failed to convert text to audio.", 500

        mime = f"audio/{voice.audio_format}"
        return Response(io.BytesIO(audio_bytes), mimetype=mime)
    except Exception as e:
        print(f"TTS streaming error: {e}")
        return "Internal server error during TTS.", 500

# ─── Notes API ────────────────────────────────────────────────────────────────

@app.route("/api/save_note", methods=["POST"])
def api_save_note():
    data = request.json or {}
    user_id = int(data.get("user_id", 0))
    topic = data.get("topic", "General").strip()
    response_type = data.get("response_type", "General").strip()
    title = data.get("title", "").strip()
    content = data.get("content", "").strip()
    color = data.get("color", "#fff176").strip()

    if not user_id or not title or not content:
        return jsonify({"error": "Missing user_id, title, or content."}), 400

    new_note = {
        "title": title,
        "content": content,
        "category": "Highlight",
        "topic": topic,
        "mode": response_type,
        "color": color,
        "created_at": time.strftime("%H:%M")
    }

    # Notes are kept in demo memory for this user
    demo_store["notes"].setdefault(user_id, []).append(new_note)

    return jsonify({"notes": demo_store["notes"][user_id]})

@app.route("/api/get_notes", methods=["POST"])
def api_get_notes():
    data = request.json or {}
    user_id = int(data.get("user_id", 0))

    if not user_id:
        return jsonify({"error": "Missing user_id."}), 400

    notes = demo_store["notes"].get(user_id, [])
    return jsonify({"notes": notes})

@app.route("/api/summarize_notes", methods=["POST"])
def api_summarize_notes():
    data = request.json or {}
    user_id = int(data.get("user_id", 0))
    language = data.get("language", "en").strip()

    if not user_id:
        return jsonify({"error": "Missing user_id."}), 400

    notes = demo_store["notes"].get(user_id, [])
    if not notes:
        return jsonify({"summary": "Please save some notes before summarizing!"})

    agent = get_agent()
    try:
        summary = agent.summarize_notes(notes)
        translator = get_translator()
        if language != "en":
            summary = translator.translate(summary, language)
    except Exception as e:
        print(f"Notes summarization failed: {e}")
        summary = "I failed to synthesize your notes due to an API error."

    return jsonify({"summary": summary})

# ─── Wrench API Key API ───────────────────────────────────────────────────────

@app.route("/api/api_key_status", methods=["GET"])
def api_key_status():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    return jsonify({
        "is_configured": len(api_key) > 10,
        "masked_key": f"{api_key[:6]}...{api_key[-4:]}" if len(api_key) > 10 else ""
    })

@app.route("/api/save_api_key", methods=["POST"])
def api_save_api_key():
    data = request.json or {}
    password = data.get("password", "").strip()
    api_key = data.get("api_key", "").strip()

    if password != "krish2006":
        return jsonify({"error": "Incorrect password. Unlocking settings failed."}), 403

    if not api_key:
        return jsonify({"error": "Gemini API key cannot be empty."}), 400

    # Update current execution env
    os.environ["GEMINI_API_KEY"] = api_key

    # Re-initialize AITutorAgent so the client is updated
    global _agent_instance
    _agent_instance = None

    # Write key to .env file
    persist_gemini_api_key(api_key)

    return jsonify({"success": True})

# ─── Journey Summary API ──────────────────────────────────────────────────────

@app.route("/api/get_journey", methods=["POST"])
def api_get_journey():
    data = request.json or {}
    session_id = int(data.get("session_id", 0))
    user_id = int(data.get("user_id", 0))
    topic = data.get("topic", "General").strip()
    language = data.get("language", "en").strip()

    if not session_id or not user_id:
        return jsonify({"error": "Missing parameters."}), 400

    sm = get_sm()
    journey_data = None

    # Close active DB sessions if active
    if _db_available and sm:
        try:
            sm.end_session(session_id)
            journey_data = sm.get_session_journey_data(session_id, user_id, topic)
        except Exception as e:
            print(f"DB Error fetching journey details: {e}")

    if not journey_data:
        # Fallback local details
        sess = demo_store["sessions"].get(session_id, {})
        sess["status"] = "completed"
        sess["ended_at"] = datetime.utcnow().isoformat()

        attempts = demo_store["quiz_attempts"].get(session_id, [])
        total_q = len(attempts)
        correct_c = sum(1 for a in attempts if a["is_correct"])
        avg_sc = sum(a["score"] for a in attempts) / max(total_q, 1)

        steps = demo_store["roadmap_steps"].get(session_id, [])
        completed_steps = [s for s in steps if s["is_completed"]]

        # Clean past messages
        history = demo_store["messages"].get(session_id, [])
        history_len = len([m for m in history if m["role"] in ("user", "assistant")])

        journey_data = {
            "topic": topic,
            "session_duration_minutes": 0,  # Just zero in demo mode
            "messages_exchanged": history_len,
            "quiz_results": {
                "total_questions": total_q,
                "correct_answers": correct_c,
                "average_score": round(avg_sc, 2),
                "accuracy_percent": round(avg_sc * 100, 1)
            },
            "understanding_level": sess.get("understanding_level", 0.5),
            "weak_topics": [],
            "roadmap_progress": {
                "total_steps": len(steps),
                "completed_steps": len(completed_steps),
                "completed_titles": [s["title"] for s in completed_steps]
            },
            "overall_progress": demo_store["progress"].get(user_id, [])
        }

    # Generate journey summary via AI
    agent = get_agent()
    try:
        summary = agent.generate_journey_summary(journey_data)
        translator = get_translator()
        if language != "en":
            summary = translator.translate(summary, language)
    except Exception as e:
        print(f"Failed to generate journey summary: {e}")
        summary = f"Congratulations on finishing your studies on **{topic}** today! You solved {journey_data['quiz_results']['correct_answers']} questions correctly. Keep learning!"

    return jsonify({
        "journey_data": journey_data,
        "journey_summary": summary
    })

# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)

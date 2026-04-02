# ===============================
# main.py ✅ UNIFIED HOSTEL CHATBOT (SMART INTENT)
# ===============================

import gradio as gr
import api
import app
import re

# --------------------------------------------------
# 0. GREETING DETECTOR
# --------------------------------------------------
def is_greeting(text):
    return str(text).strip().lower() in {
        "hi", "hello", "hey", "hai",
        "good morning", "good afternoon", "good evening"
    }

# --------------------------------------------------
# 1. ROOM / METRIC DETECTORS
# --------------------------------------------------
def has_room_number(text):
    return bool(re.search(r'\broom\s*\d+\b', text.lower()))

def has_room_metric(text):
    metrics = [
        "total seats",
        "occupied",
        "vacant",
        "available",
        "student count",
        "capacity"
    ]
    return any(m in text.lower() for m in metrics)

# --------------------------------------------------
# 2. LOAD API SEMANTIC ENGINE
# --------------------------------------------------
print("🔄 Loading API semantic engine...")
model_api, df_api = api.load_api_engine()

def api_answer(question):
    """Fetch API answer if available and relevant."""
    result = api.answer_semantic_question(question, df_api, model_api, threshold=0.60)
    if not result:
        return None
    bad_phrases = ["sorry", "couldn't understand", "not available", "no data"]
    if any(b in result.lower() for b in bad_phrases):
        return None
    return result

def is_valid_app_answer(answer):
    """Checks if App answer is meaningful."""
    if not answer:
        return False
    bad_phrases = ["sorry", "couldn't understand", "not understand"]
    return not any(b in str(answer).lower() for b in bad_phrases)

# --------------------------------------------------
# 3. COUNT / NUMERIC QUERY DETECTOR
# --------------------------------------------------
def is_count_query(text):
    """Detects if user is asking a numeric/count question."""
    text = text.lower()
    # room number without metric is not numeric query
    if has_room_number(text) and not has_room_metric(text):
        return False
    # check for numeric intent in query
    numeric_words = ["count", "total", "number of", "how many", "students", "rooms", "occupied", "vacant", "seat", "capacity"]
    return any(k in text for k in numeric_words)

def is_vague_room_query(text):
    """Detects vague room queries without specific room number."""
    text = text.lower()
    vague_patterns = ["room count", "rooms count", "room total", "total rooms", "number of rooms"]
    if any(p in text for p in vague_patterns) and not has_room_number(text):
        return True
    return False

def is_explanatory_query(text):
    """Detects descriptive/explanatory intent."""
    text = text.lower()
    explanatory_words = ["what is", "explain", "means", "meaning", "purpose", "definition of", "details of", "describe", "information about", "tell me about", "clarify", "can you explain", "overview of", "how to understand", "what does", "give details", "explanation of"]
    return any(w in text for w in explanatory_words)

# --------------------------------------------------
# 4. UNIFIED CHATBOT LOGIC
# --------------------------------------------------
def unified_chatbot(user_query):
    # 0️⃣ Greeting
    if is_greeting(user_query):
        return "👋 Hello! How can I help you with hostel information?"

    # 1️⃣ Vague room questions
    if is_vague_room_query(user_query):
        try:
            excel_q, app_ans, app_link, app_img = app.hostel_chatbot(user_query)
        except Exception:
            excel_q, app_ans, app_link, app_img = "", None, None, None

        if is_valid_app_answer(app_ans):
            parts = []
            if excel_q:
                parts.append(f"🧠 Matched Question: {excel_q}")
            parts.append(app_ans)
            if app_link:
                parts.append(f"🔗 {app_link}")
            if app_img:
                parts.append(f"🖼️ {app_img}")
            return "\n\n".join(parts)
        else:
            return "❌ No matching hostel data found. Please clarify your room query."

    # 2️⃣ Specific room number → API numeric details
    if has_room_number(user_query):
        api_ans = api_answer(user_query)
        if api_ans:
            return api_ans
        return "❌ No data found for this specific room."

    # 3️⃣ Other numeric/count queries → API preferred
    api_ans = api_answer(user_query) if is_count_query(user_query) else None

    # 4️⃣ Descriptive / explanatory queries → App
    try:
        excel_q, app_ans, app_link, app_img = app.hostel_chatbot(user_query)
    except Exception:
        excel_q, app_ans, app_link, app_img = "", None, None, None

    app_valid = is_valid_app_answer(app_ans)
    explanatory = is_explanatory_query(user_query)

    # Explanatory question → App answer preferred
    if explanatory and app_valid:
        parts = []
        if excel_q:
            parts.append(f"🧠 Matched Question: {excel_q}")
        parts.append(app_ans)
        if app_link:
            parts.append(f"🔗 {app_link}")
        if app_img:
            parts.append(f"🖼️ {app_img}")
        return "\n\n".join(parts)

    # Numeric/count question → API preferred
    if is_count_query(user_query) and api_ans:
        return api_ans

    # Both API + App exist but query not clearly numeric → App answer
    if app_valid and api_ans:
        parts = []
        if excel_q:
            parts.append(f"🧠 Matched Question: {excel_q}")
        parts.append(app_ans)
        if app_link:
            parts.append(f"🔗 {app_link}")
        if app_img:
            parts.append(f"🖼️ {app_img}")
        return "\n\n".join(parts)

    # Only App answer exists
    if app_valid:
        parts = []
        if excel_q:
            parts.append(f"🧠 Matched Question: {excel_q}")
        parts.append(app_ans)
        if app_link:
            parts.append(f"🔗 {app_link}")
        if app_img:
            parts.append(f"🖼️ {app_img}")
        return "\n\n".join(parts)

    # Only API answer exists
    if api_ans:
        return api_ans

    # Nothing found
    return "❌ No matching hostel data found."


# --------------------------------------------------
# 5. GRADIO CHAT INTERFACE
# --------------------------------------------------
# --------------------------------------------------
# 5. GRADIO CHAT INTERFACE (BACKEND CONNECTED)
# --------------------------------------------------
import gradio as gr

def chat(user_message, history):
    history = history or []

    if not user_message.strip():
        return history, history, ""

    try:
        reply = unified_chatbot(user_message)
    except Exception:
        reply = "❌ An internal error occurred."

    history.append((user_message, reply))

    return history, history, ""



# -----------------------------
# Functions to switch views
# -----------------------------
def show_home():
    home_html = '<iframe src="https://impreserp.co.in/" style="width:100%; height:calc(100vh - 56px); border:none;"></iframe>'
    return gr.update(visible=True, value=home_html), gr.update(visible=False)

def show_chat():
    return gr.update(visible=False), gr.update(visible=True)

# -----------------------------
# Full UI
# -----------------------------
with gr.Blocks(css="""
html, body, #app { height: 100%; margin: 0; overflow: hidden; }
.chat-wrapper { height: calc(100vh - 112px); display: flex; flex-direction: column; }
#chatbot { flex: 1 1 auto; overflow-y: auto; padding: 12px; scrollbar-width: none; }
#chatbot::-webkit-scrollbar { display: none; }
#input-row { display: grid; grid-template-columns: 1fr 48px; gap: 8px; padding: 8px; border-top: 1px solid #eee; background: white;align-items: flex-end; }
#user-input textarea { resize: none; max-height: 140px; overflow-y: auto; scrollbar-width: none; min-height: 48px; }
#user-input textarea::-webkit-scrollbar { display: none; }
#send-btn button { width: 48px !important; height: 48px !important; padding: 0 !important; border-radius: 50%; align-self: flex-end; }
#bottom-nav { position: fixed; bottom: 0; left: 0; right: 0; height: 56px; background: white; border-top: 1px solid #ddd; display: flex; justify-content: space-evenly; align-items: center; z-index: 1000; }
#bottom-nav button { width: 48%; font-size: 18px; }
""") as demo:

    history = gr.State([])

    # ---------------- MAIN CONTENT ----------------
    with gr.Column():
        # Home page iframe (VISIBLE initially)
        home_area = gr.HTML(
            '<iframe src="https://impreserp.co.in/" style="width:100%; height:calc(100vh - 56px); border:none;"></iframe>',
            visible=True
        )

        # Chat area (HIDDEN initially)
        with gr.Column(elem_classes="chat-wrapper", visible=False) as chat_area:
            # Force render hidden first to prevent jump
           

            chatbot = gr.Chatbot(elem_id="chatbot", bubble_full_width=False)
            with gr.Row(elem_id="input-row"):
                user_input = gr.Textbox(
                    placeholder="Type a message...",
                    lines=1, max_lines=60,
                    show_label=False,
                    elem_id="user-input"
                )
                send_btn = gr.Button("➤", elem_id="send-btn")

    # Chat actions
    user_input.submit(chat, [user_input, history], [chatbot, history,user_input])
    send_btn.click(chat, [user_input, history], [chatbot,history, user_input])
    user_input.submit(lambda: "", None, user_input)
    send_btn.click(lambda: "", None, user_input)

    # ---------------- BOTTOM NAV ----------------
    with gr.Row(elem_id="bottom-nav"):
        home_btn = gr.Button("🏠 Home")
        chat_btn = gr.Button("💬 Chat")

        # Click events to switch views
        home_btn.click(show_home, [], [home_area, chat_area])
        chat_btn.click(show_chat, [], [home_area, chat_area])

demo.launch(share=True)




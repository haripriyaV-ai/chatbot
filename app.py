# ===============================
# hostel_chatbot.py ✅ Meaning-based Hostel Chatbot
# ===============================

import pandas as pd
import re
import gradio as gr
from datetime import datetime
from zoneinfo import ZoneInfo
from sentence_transformers import SentenceTransformer, util
from spellchecker import SpellChecker

# ----------------------------------------------------
# 1. LOAD DATASET
# ----------------------------------------------------
df = pd.read_excel(r"C:\Users\Nithra\Documents\hostel-chatbot\hostel_qa 1 (1).xlsx")
df = df.fillna("")
df.columns = df.columns.str.strip()

for col in ["Question", "Answer", "Link", "Image"]:
    df[col] = df[col].astype(str).str.strip()

# ----------------------------------------------------
# 2. TEXT CLEANING
# ----------------------------------------------------
def clean_text(text):
    text = text.lower()
    text = text.replace("||", " ")      # allow meaning expansion
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s?]", "", text)
    return text.strip()

df["Question"] = df["Question"].apply(clean_text)

# ----------------------------------------------------
# 3. SAFE SPELL CORRECTION
# ----------------------------------------------------
spell = SpellChecker()
DOMAIN_WORDS = {"sms", "erp", "biometric", "dashboard", "hostel",
                "warden", "attendance", "machineid", "student", "room", "fee", "mess"}

def spell_correct_safe(text):
    corrected_words = []
    for w in text.split():
        if len(w) <= 2 or w.isdigit() or w in DOMAIN_WORDS:
            corrected_words.append(w)
        else:
            corrected_words.append(spell.correction(w) or w)
    return " ".join(corrected_words)

# ----------------------------------------------------
# 4. LOAD SBERT MODEL
# ----------------------------------------------------
print("🔄 Loading SBERT model...")
model = SentenceTransformer("sentence-transformers/multi-qa-mpnet-base-dot-v1")
questions = df["Question"].tolist()
question_embeddings = model.encode(questions, convert_to_tensor=True)
print("✅ Model loaded & questions encoded")

# ----------------------------------------------------
# 5. SYSTEM INTENT EMBEDDINGS
# ----------------------------------------------------
SYSTEM_INTENTS = {
    "date": ["what is today's date", "current date", "today date", "show today's date", "tell me the date"],
    "time": ["what time is it", "current time", "time now", "show time", "tell me the time"],
    "day": ["what day is today", "today day", "current day", "show day"]
}

system_texts, system_labels = [], []
for label, texts in SYSTEM_INTENTS.items():
    for t in texts:
        system_texts.append(t)
        system_labels.append(label)

system_embeddings = model.encode(system_texts, convert_to_tensor=True)

def detect_system_intent(user_query, threshold=0.75):
    query_vec = model.encode(user_query, convert_to_tensor=True)
    scores = util.cos_sim(query_vec, system_embeddings)[0]
    best_idx = scores.argmax()
    if float(scores[best_idx]) >= threshold:
        return system_labels[int(best_idx)]
    return None

# ----------------------------------------------------
# 6. DYNAMIC THRESHOLD
# ----------------------------------------------------
def get_dynamic_threshold(query):
    length = len(query.split())
    if length <= 3:
        return 0.45
    elif length <= 6:
        return 0.50
    return 0.55

# ----------------------------------------------------
# 7. HOSTEL Q&A MATCHING
# ----------------------------------------------------
def find_best_answer(user_query):
    threshold = get_dynamic_threshold(user_query)
    query_vec = model.encode(user_query, convert_to_tensor=True)
    scores = util.cos_sim(query_vec, question_embeddings)[0]

    best_idx = scores.argmax()
    best_score = float(scores[best_idx])

    if best_score < threshold:
        return None, best_score

    return df.iloc[int(best_idx)], best_score

# ----------------------------------------------------
# 8. CORE CHATBOT LOGIC
# ----------------------------------------------------
def hostel_chatbot(user_query):
    ist = ZoneInfo("Asia/Kolkata")

    # ----------------------------------------------------
    # 1️⃣ SYSTEM INTENT HANDLING (DATE / TIME / DAY)
    # ----------------------------------------------------
    system_intent = detect_system_intent(user_query)

    if system_intent == "date":
        return (
            "What is today's date?",
            f"📅 Today's date is {datetime.now(ist).strftime('%d-%m-%Y')}.",
            "",
            ""
        )

    if system_intent == "time":
        return (
            "What is the current time?",
            f"⏰ Current time is {datetime.now(ist).strftime('%I:%M %p')} (IST).",
            "",
            ""
        )

    if system_intent == "day":
        return (
            "What day is today?",
            f"📆 Today is {datetime.now(ist).strftime('%A')}.",
            "",
            ""
        )

    # ----------------------------------------------------
    # 2️⃣ MEANING-BASED HOSTEL Q&A
    # ----------------------------------------------------
    corrected = spell_correct_safe(user_query.lower())
    cleaned_query = clean_text(corrected)

    row, score = find_best_answer(cleaned_query)
    print(f"DEBUG | Query: {cleaned_query} | Score: {score:.2f}")

    if row is None:
        return (
            "",
            "❌ I couldn't understand your question.",
            "",
            ""
        )

    # ----------------------------------------------------
    # 3️⃣ RETURN EXCEL QUESTION + ANSWER + LINK + IMAGE
    # ----------------------------------------------------
    return (
        row["Question"],
        row["Answer"],
        row["Link"],
        row["Image"]
    )


# ----------------------------------------------------
# 10. CONSOLE TEST LOOP
# ----------------------------------------------------
if __name__ == "__main__":
    while True:
        q = input("\nAsk a hostel question (type 'exit' to quit): ")
        if q.lower() == "exit":
            break

        real_q, ans, link, img = hostel_chatbot(q)

        print("\n--- CHATBOT OUTPUT ---")
        print("User Question       :", q)
        print("Matched Excel Question:", real_q)
        print("Answer              :", ans)
        if link:
            print("Link                :", link)
        if img:
            print("Image               :", img)

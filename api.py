import requests
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer, util
import re
import os

import re

def preprocess_text(text):
    text = str(text).lower()

    # -------------------------------
    # FOOD NORMALIZATION
    # -------------------------------
        # --- FOOD NORMALIZATION (FIRST) ---
    text = re.sub(r'\bnon[- ]?veg\b', 'non vegetarian', text)
    text = re.sub(r'\bnonvegetarian\b', 'non vegetarian', text)
    text = re.sub(r'\bvegeterian\b', 'vegetarian', text)
    text = re.sub(r'\bveg\b', 'vegetarian', text)

    # --- REMOVE EXTRA SPACES ---
    text = re.sub(r'\s+', ' ', text).strip()

    # -------------------------------
    # GENDER NORMALIZATION
    # -------------------------------
    text = re.sub(r'\bboys\b', 'male', text)
    text = re.sub(r'\bgents\b', 'male', text)
    text = re.sub(r'\bgirls\b', 'female', text)
    text = re.sub(r'\bladies\b', 'female', text)

    # -------------------------------
    # SEAT / BED NORMALIZATION
    # -------------------------------
    text = re.sub(r'\bbeds?\b', 'seat', text)
    text = re.sub(r'\bcapacity\b', 'seat', text)

    # -------------------------------
    # OCCUPANCY NORMALIZATION
    # -------------------------------
    text = re.sub(r'\bfilled\b', 'occupied', text)
    text = re.sub(r'\bbooked\b', 'occupied', text)
    text = re.sub(r'\bused\b', 'occupied', text)
    text = re.sub(r'\ballotted\b', 'occupied', text)

    text = re.sub(r'\bvacant\b', 'free', text)
    text = re.sub(r'\bempty\b', 'free', text)
    text = re.sub(r'\bopen\b', 'free', text)
    text = re.sub(r'\bavailable\b', 'free', text)
    # -------------------------------
    # HOSTEL / BLOCK NORMALIZATION
    # -------------------------------
    text = re.sub(r'\bbh\b', 'block', text)
    text = re.sub(r'\bhostel\b', 'block', text)
    text = re.sub(r'\bbuilding\b', 'block', text)

    # -------------------------------
    # STUDENT NORMALIZATION
    # -------------------------------
    text = re.sub(r'\bstudents\b', 'student', text)
    text = re.sub(r'\bstudent strength\b', 'student', text)
    text = re.sub(r'\bstudent count\b', 'student', text)
    text = re.sub(r'\bhostel students\b', 'student', text)


    # -------------------------------
    # SPLIT CAMELCASE & NUMBERS
    # -------------------------------
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    text = re.sub(r'([a-z]+)(\d+)', r'\1 \2', text)

    # -------------------------------
    # CLEAN SYMBOLS & EXTRA SPACES
    # -------------------------------
    text = re.sub(r'[^a-z0-9 ]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    return text



# -------------------------------
# FETCH API DATA

# -------------------------------
def get_hostel_data(api_url, token, hostel_id=0):
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }
    response = requests.post(
        api_url,
        headers=headers,
        json={"hostelId": hostel_id},
        timeout=15
    )
    response.raise_for_status()
    return response.json()

# -------------------------------
# GENERATE QA DATA
# -------------------------------
# -------------------------------
# GENERATE QA DATA
# -------------------------------
# -------------------------------
# -------------------------------
# GENERATE QA DATA (STRICT EXISTENCE MATCH)
# -------------------------------
def generate_qa_data(api_data):
    import pandas as pd
    rows = []

    # ---------------- Total Hostels ----------------
    hostel_count = api_data.get("hostelCount", {}).get("totalHostels", 0)
    if hostel_count > 0:
        for q in [
            "hostel count",
            "total hostels",
            "how many hostels are there"
        ]:
            rows.append((preprocess_text(q), hostel_count))

    # ---------------- Food Type ----------------
    food_types = api_data.get("foodTypeWise", [])
    for f in food_types:
        food = preprocess_text(f.get("foodType", ""))
        count = f.get("studentCount", 0)
        if food:
            for q in [
                f"{food} students",
                f"{food} student count",
                f"how many {food} students"
            ]:
                rows.append((preprocess_text(q), count))

    # ---------------- Gender ----------------
    genders = api_data.get("genderWise", [])
    for g in genders:
        gender = preprocess_text(g.get("gender", ""))
        count = g.get("studentCount", 0)
        if gender:
            for q in [
                f"{gender} students",
                f"{gender} student count",
                f"how many {gender} students"
            ]:
                rows.append((preprocess_text(q), count))

    # ---------------- Hostel Map ----------------
    hostel_map = {}
    for h in api_data.get("hostelList", []):
        hid = h.get("hostelId")
        name = preprocess_text(h.get("hostelName", ""))
        short = preprocess_text(h.get("shortName", ""))
        nospace = preprocess_text(short.replace(" ", ""))
        hostel_map[hid] = {"name": name, "short": short, "nospace": nospace}

    # ---------------- Hostel-wise Students ----------------
    for s in api_data.get("hostelWiseStudents", []):
        hid = s.get("hostelId")
        count = s.get("studentCount", 0)
        info = hostel_map.get(hid, {})
        for key in info.values():
            if key:
                for q in [
                    f"{key} student count",
                    f"students in {key}",
                    f"how many students in {key}"
                ]:
                    rows.append((preprocess_text(q), count))

    # ---------------- Total Students ----------------
    total_students = sum(
        s.get("studentCount", 0) for s in api_data.get("hostelWiseStudents", [])
    )
    if total_students > 0:
        for q in [
            "total students",
            "total student count",
            "how many students in hostel",
            "total hostel students"
        ]:
            rows.append((preprocess_text(q), total_students))

    # -------------------------------
    # ROOM CAPACITY (STRICT ROOM MATCH ONLY)
    # -------------------------------
    room_data = api_data.get("roomCapacity", [])
    hostel_seats = {}

    for r in room_data:
        hostel = preprocess_text(r.get("hn", ""))
        room_raw = r.get("rn", None)
        if not room_raw:  # skip rooms without a number
            continue
        room = preprocess_text(str(room_raw))

        seating = r.get("seating", 0)
        occupied = r.get("occupied", 0)
        free = r.get("freeSeats", 0)

        if hostel not in hostel_seats:
            hostel_seats[hostel] = {"seating": 0, "occupied": 0, "free": 0}

        hostel_seats[hostel]["seating"] += seating
        hostel_seats[hostel]["occupied"] += occupied
        hostel_seats[hostel]["free"] += free

        # Only generate room-level Q&A if room number exists
        room_qas = [
            (f"room {room} total seats", seating),
            (f"room {room} occupied seats", occupied),
            (f"room {room} free seats", free),
            (f"room {room} available seats", free)
        ]
        for q, a in room_qas:
            rows.append((preprocess_text(q), a))

    # ---------------- HOSTEL-WISE SEAT QUESTIONS ----------------
    for hostel, data in hostel_seats.items():
        if data["seating"] > 0:
            hostel_qas = [
                (f"{hostel} total number of seats in hostel", data["seating"]),
                (f"{hostel} how many number of seats in hostel", data["seating"]),
                (f"how many seats are in {hostel}", data["seating"]),
                (f"{hostel} total number of occupied seats", data["occupied"]),
                (f"{hostel} occupied seats", data["occupied"]),
                (f"{hostel} free seats", data["free"]),
                (f"{hostel} available seats", data["free"]),
                (f"how many free seats in {hostel}", data["free"])
            ]
            for q, a in hostel_qas:
                rows.append((preprocess_text(q), a))

    # -------------------------------
    # GENERAL HOSTEL LIST QUESTIONS
    # -------------------------------
    hostel_names = [preprocess_text(h.get("hostelName", "")) for h in api_data.get("hostelList", []) if h.get("hostelName")]
    if hostel_names:
        all_hostels_str = ", ".join(hostel_names)
        for q in [
            "list of hostels",
            "hostel names",
            "what are the hostels",
            "which hostels are there"
        ]:
            rows.append((preprocess_text(q), all_hostels_str))

    # -------------------------------
    # PLACEHOLDER FOR NON-EXISTENT ROOM QUERY
    # -------------------------------
    # If someone asks generic "room capacity" or invalid room, it should return None or "not available"
    rows.append((preprocess_text("room capacity"), "Not available"))

    return pd.DataFrame(rows, columns=["question", "answer"])



# -------------------------------
# PREPARE MODEL
# -------------------------------
def prepare_semantic_model(df):
    model = SentenceTransformer("sentence-transformers/multi-qa-mpnet-base-dot-v1")
    df["embedding"] = df["question"].apply(
        lambda x: model.encode(x, convert_to_numpy=True)
    )
    return model, df


# -------------------------------
# ANSWER FUNCTION
# -------------------------------
# -------------------------------
# -------------------------------
# ANSWER FUNCTION
# -------------------------------
def answer_semantic_question(user_question, df, model, threshold=0.60):
    DASHBOARD_LINK = "https://hostel.impreserp.co.in/dashboard"

    clean_q = preprocess_text(user_question)

    q_emb = model.encode(clean_q, convert_to_numpy=True)
    all_embs = np.vstack(df["embedding"].values)
    scores = util.cos_sim(q_emb, all_embs)[0]

    best_idx = scores.argmax().item()
    best_score = scores[best_idx].item()

    if best_score >= threshold:
        matched_question = df.iloc[best_idx]["question"]
        answer = df.iloc[best_idx]["answer"]
        return (
            f"🧠 You are asking: '{matched_question}'\n"
            f"✅ Answer: {answer}\n"
            f"🔗 Dashboard: {DASHBOARD_LINK}"
        )

    return None   # STRICT: no sorry / hallucination


# ===============================
# API ENGINE LOADER (SINGLE ENTRY)
# ===============================
API_URL = "https://api.hostelconfig.impreserp.co.in/hostelapi/api/HostelBasic/DashboardSummary"
TOKEN = "PASTE_YOUR_TOKEN_HERE"

def load_api_engine():
    """
    Loads API data, generates QA pairs, prepares the semantic model,
    and saves the QA CSV file.
    """
    print("🔄 Loading API semantic engine...")

    # Fetch API data
    api_data = get_hostel_data(API_URL, TOKEN)

    # Generate QA dataframe
    df = generate_qa_data(api_data)

    # Save CSV
    CSV_FILE = "hostel_qa_data.csv"
    df.to_csv(CSV_FILE, index=False)
    print(f"📁 QA data saved to {CSV_FILE} ({len(df)} rows)")

    # Prepare semantic model
    model, df = prepare_semantic_model(df)

    print("✅ API semantic engine ready")

    return model, df


# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":

    # 🔥 SINGLE CALL — NO API DETAILS HERE
    model, df = load_api_engine()

    print("\n🤖 Semantic Chatbot Ready")
    print("🔗 Dashboard: https://hostel.impreserp.co.in/dashboard")
    print("Type 'exit' to stop\n")

    # -------------------------------
    # CHAT LOOP
    # -------------------------------
    while True:
        user_q = input("You: ").strip()

        if user_q.lower() == "exit":
            break

        answer = answer_semantic_question(user_q, df, model)

        if answer:
            print("Bot:", answer)
        else:
            print("Bot: ❌ Data not available")


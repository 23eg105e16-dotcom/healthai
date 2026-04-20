from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import speech_recognition as sr
import joblib
import numpy as np
import os
import tempfile

import json

app = Flask(__name__)
CORS(app)

USERS_FILE = "users.json"

def load_users():
    if not os.path.exists(USERS_FILE):
        return []
    with open(USERS_FILE, "r") as f:
        return json.load(f)

def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)

# Load model and data
MODEL_PATH = "model/health_model.pkl"
SYMPTOMS_PATH = "model/symptoms.pkl"
RECO_PATH = "model/recommendations.pkl"

def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, None, None
    clf = joblib.load(MODEL_PATH)
    symptoms = joblib.load(SYMPTOMS_PATH)
    recommendations = joblib.load(RECO_PATH)
    return clf, symptoms, recommendations

clf, SYMPTOMS, RECOMMENDATIONS = load_model()

def extract_symptoms_from_text(text):
    """Match spoken words to known symptoms."""
    text = text.lower()
    symptom_keywords = {
        "fever": ["fever", "temperature", "high temperature", "hot", "burning"],
        "cough": ["cough", "coughing", "dry cough", "wet cough"],
        "headache": ["headache", "head pain", "head ache", "head hurts", "migraine"],
        "fatigue": ["fatigue", "tired", "exhausted", "weakness", "weak", "no energy", "lethargy"],
        "sore_throat": ["sore throat", "throat pain", "throat hurts", "throat infection"],
        "runny_nose": ["runny nose", "nose running", "nasal", "snot", "blocked nose", "stuffy nose"],
        "body_ache": ["body ache", "body pain", "muscle pain", "muscles hurt", "muscle ache", "body hurts"],
        "chills": ["chills", "shivering", "shiver", "cold feeling"],
        "nausea": ["nausea", "nauseous", "feel sick", "want to vomit", "queasy"],
        "vomiting": ["vomiting", "vomit", "throwing up", "puking"],
        "diarrhea": ["diarrhea", "loose motion", "loose stool", "watery stool"],
        "chest_pain": ["chest pain", "chest hurts", "chest tightness", "heart attack", "heart pain",
                       "pain in chest", "chest pressure", "chest discomfort", "heart ache",
                       "cardiac pain", "squeezing chest", "crushing chest"],
        "shortness_of_breath": ["shortness of breath", "breathing difficulty", "cant breathe",
                                  "breathless", "difficulty breathing", "hard to breathe",
                                  "out of breath", "breathing problem"],
        "dizziness": ["dizziness", "dizzy", "lightheaded", "vertigo", "spinning", "feeling faint", "faint"],
        "rash": ["rash", "skin rash", "itching", "itchy", "skin irritation", "hives"],
        "joint_pain": ["joint pain", "joints hurt", "arthritis", "knee pain", "joint ache"],
        "loss_of_appetite": ["loss of appetite", "not hungry", "no appetite", "cant eat", "not eating"],
        "sweating": ["sweating", "sweat", "night sweats", "excessive sweating", "cold sweat"],
        "sneezing": ["sneezing", "sneeze", "frequent sneezing"],
        "stomach_pain": ["stomach pain", "stomach ache", "abdominal pain", "belly pain", "tummy ache", "stomach cramps"],
        "back_pain": ["back pain", "back hurts", "lower back", "upper back pain", "spine pain"],
        "eye_redness": ["eye redness", "red eyes", "eyes red", "eye irritation", "pink eye"],
        "ear_pain": ["ear pain", "ear ache", "earache", "ear hurts", "ear infection"],
        "toothache": ["toothache", "tooth pain", "tooth hurts", "dental pain", "gum pain"],
        "weakness": ["weakness", "weak", "no strength", "feeling weak"],
        "itching": ["itching", "itchy", "itch", "skin itch"],
        "throat_pain": ["throat pain", "sore throat", "throat hurts", "throat infection"],
        "muscle_pain": ["muscle pain", "muscle ache", "muscles hurt", "muscle cramp"],
        "abdominal_pain": ["abdominal pain", "abdomen pain", "belly ache", "tummy pain"],
        "breathing_difficulty": ["breathing difficulty", "hard to breathe", "breathing problem", "cant breathe properly"],
        "high_blood_pressure": ["high blood pressure", "hypertension", "bp high", "blood pressure high"],
        "anxiety": ["anxiety", "anxious", "panic", "panic attack", "nervous", "stress"],
        "insomnia": ["insomnia", "cant sleep", "sleepless", "no sleep", "sleep problem"],
        "weight_loss": ["weight loss", "losing weight", "lost weight"],
        "hair_loss": ["hair loss", "hair fall", "losing hair", "baldness"],
        "constipation": ["constipation", "cant poop", "no bowel movement", "hard stool"],
        "bloating": ["bloating", "bloated", "stomach bloated", "swollen stomach"],
        "indigestion": ["indigestion", "upset stomach", "stomach upset", "poor digestion"],
        "heartburn": ["heartburn", "acid reflux", "burning stomach", "acidity"],
        "knee_pain": ["knee pain", "knee hurts", "knee ache"],
        "shoulder_pain": ["shoulder pain", "shoulder hurts", "shoulder ache"],
        "neck_pain": ["neck pain", "neck hurts", "stiff neck", "neck ache"],
        "leg_pain": ["leg pain", "leg hurts", "leg ache", "calf pain"],
        "acne": ["acne", "pimples", "breakout", "skin breakout"],
        "gas": ["gas", "flatulence", "passing gas", "stomach gas"],
    }

    detected = []
    for symptom, keywords in symptom_keywords.items():
        for kw in keywords:
            if kw in text:
                detected.append(symptom)
                break
    return detected

def predict_disease(detected_symptoms):
    """Convert symptoms to feature vector and predict."""
    if clf is None:
        return None, 0

    feature_vector = [1 if s in detected_symptoms else 0 for s in SYMPTOMS]

    if sum(feature_vector) == 0:
        return None, 0

    prediction = clf.predict([feature_vector])[0]
    probabilities = clf.predict_proba([feature_vector])[0]
    confidence = round(max(probabilities) * 100, 1)

    return prediction, confidence

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/login")
def login_page():
    return render_template("login.html")

@app.route("/register")
def register_page():
    return render_template("register.html")

@app.route("/dashboard")
def dashboard_page():
    return render_template("dashboard.html")

@app.route("/api/register", methods=["POST"])
def api_register():
    data = request.get_json()
    users = load_users()
    if any(u["username"] == data["username"] for u in users):
        return jsonify({"success": False, "message": "Username already taken."})
    user = {
        "id": len(users) + 1,
        "username": data["username"],
        "password": data["password"],
        "joined": __import__('datetime').date.today().strftime("%d %b %Y")
    }
    users.append(user)
    save_users(users)
    return jsonify({"success": True, "message": "Account created successfully!"})

@app.route("/api/login", methods=["POST"])
def api_login():
    data = request.get_json()
    users = load_users()
    user = next((u for u in users if u["username"] == data["username"] and u["password"] == data["password"]), None)
    if not user:
        return jsonify({"success": False, "message": "Invalid username or password."})
    safe_user = {k: v for k, v in user.items() if k != "password"}
    return jsonify({"success": True, "user": safe_user})

@app.route("/analyze-text", methods=["POST"])
def analyze_text():
    data = request.get_json()
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "No text provided"}), 400

    detected_symptoms = extract_symptoms_from_text(text)

    # Direct detection for critical conditions
    text_lower = text.lower()
    if any(kw in text_lower for kw in ["heart attack", "cardiac arrest", "heart pain", "heart ache", "crushing chest", "squeezing chest"]):
        return jsonify({
            "success": True,
            "transcribed_text": text,
            "detected_symptoms": ["chest pain", "shortness of breath", "sweating"],
            "disease": "Heart Attack",
            "confidence": 95.0,
            "severity": "High",
            "advice": "Call emergency services immediately (108). Chew aspirin if available. Lie down and stay calm. Do NOT drive yourself.",
            "doctor": "EMERGENCY — Call 108 immediately. Go to nearest hospital emergency room NOW.",
            "medicines": ["Aspirin (chew immediately)", "Nitroglycerin (if prescribed)"]
        })

    disease, confidence = predict_disease(detected_symptoms)

    if not disease:
        return jsonify({
            "success": False,
            "message": "Could not identify symptoms. Try describing like: 'I have fever and headache' or 'I have chest pain and dizziness'.",
            "detected_symptoms": detected_symptoms
        })

    reco = RECOMMENDATIONS.get(disease, {})
    return jsonify({
        "success": True,
        "transcribed_text": text,
        "detected_symptoms": [s.replace("_", " ") for s in detected_symptoms],
        "disease": disease,
        "confidence": confidence,
        "severity": reco.get("severity", "Unknown"),
        "advice": reco.get("advice", ""),
        "doctor": reco.get("doctor", ""),
        "medicines": reco.get("medicines", [])
    })

@app.route("/analyze-audio", methods=["POST"])
def analyze_audio():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    audio_file = request.files["audio"]
    recognizer = sr.Recognizer()

    # Save original uploaded file
    suffix = ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        audio_file.save(tmp.name)
        tmp_path = tmp.name

    # Convert to wav using pydub
    wav_path = tmp_path.replace(suffix, ".wav")
    try:
        from pydub import AudioSegment
        audio = AudioSegment.from_file(tmp_path)
        audio = audio.set_channels(1).set_frame_rate(16000)
        audio.export(wav_path, format="wav")
    except Exception as e:
        if os.path.exists(tmp_path): os.unlink(tmp_path)
        return jsonify({"error": f"Audio conversion error: {str(e)}"}), 500
    finally:
        if os.path.exists(tmp_path): os.unlink(tmp_path)

    try:
        with sr.AudioFile(wav_path) as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)
    except sr.UnknownValueError:
        return jsonify({"error": "Could not understand the audio. Please speak clearly."}), 400
    except sr.RequestError as e:
        return jsonify({"error": f"Speech recognition service error: {str(e)}"}), 500
    except Exception as e:
        return jsonify({"error": f"Audio processing error: {str(e)}"}), 500
    finally:
        if os.path.exists(wav_path): os.unlink(wav_path)

    detected_symptoms = extract_symptoms_from_text(text)
    disease, confidence = predict_disease(detected_symptoms)

    if not disease:
        return jsonify({
            "success": False,
            "transcribed_text": text,
            "message": "Could not identify symptoms from your speech.",
            "detected_symptoms": detected_symptoms
        })

    reco = RECOMMENDATIONS.get(disease, {})
    return jsonify({
        "success": True,
        "transcribed_text": text,
        "detected_symptoms": [s.replace("_", " ") for s in detected_symptoms],
        "disease": disease,
        "confidence": confidence,
        "severity": reco.get("severity", "Unknown"),
        "advice": reco.get("advice", ""),
        "doctor": reco.get("doctor", ""),
        "medicines": reco.get("medicines", [])
    })

NEARBY_HOSPITALS = [
    {"name": "Apollo Hospital", "address": "Jubilee Hills, Hyderabad", "phone": "+91-40-2360-7777", "distance": "1.2 km", "rating": "4.8", "beds": 650, "emergency": True, "open": "24/7"},
    {"name": "Yashoda Hospital", "address": "Somajiguda, Hyderabad", "phone": "+91-40-4567-4567", "distance": "2.1 km", "rating": "4.7", "beds": 450, "emergency": True, "open": "24/7"},
    {"name": "KIMS Hospital", "address": "Secunderabad, Hyderabad", "phone": "+91-40-4488-5000", "distance": "3.4 km", "rating": "4.6", "beds": 1000, "emergency": True, "open": "24/7"},
    {"name": "Sunshine Hospital", "address": "PG Road, Secunderabad", "phone": "+91-40-4455-6677", "distance": "4.0 km", "rating": "4.5", "beds": 300, "emergency": True, "open": "24/7"},
    {"name": "Care Hospital", "address": "Banjara Hills, Hyderabad", "phone": "+91-40-3041-8888", "distance": "5.2 km", "rating": "4.6", "beds": 500, "emergency": True, "open": "24/7"},
]

NEARBY_MEDICAL_SHOPS = [
    {"name": "MedPlus Pharmacy", "address": "Ameerpet, Hyderabad", "phone": "+91-98765-20001", "distance": "0.3 km", "open": "8AM-10PM", "delivery": True},
    {"name": "Apollo Pharmacy", "address": "Himayatnagar, Hyderabad", "phone": "+91-98765-20002", "distance": "0.6 km", "open": "24/7", "delivery": True},
    {"name": "Wellness Forever", "address": "SR Nagar, Hyderabad", "phone": "+91-98765-20003", "distance": "0.9 km", "open": "7AM-11PM", "delivery": True},
    {"name": "Netmeds Store", "address": "Kukatpally, Hyderabad", "phone": "+91-98765-20004", "distance": "1.4 km", "open": "9AM-9PM", "delivery": True},
    {"name": "Frank Ross Pharmacy", "address": "Begumpet, Hyderabad", "phone": "+91-98765-20005", "distance": "1.8 km", "open": "8AM-10PM", "delivery": False},
]

DOCTORS = {
    "Common Cold": [
        {"name": "Dr. Ramesh Kumar", "specialist": "General Physician", "hospital": "City Health Clinic", "phone": "+91-98765-11001", "available": "Mon-Sat, 9AM-6PM", "rating": "4.8", "experience": "12 yrs", "patients": 1500},
        {"name": "Dr. Priya Sharma", "specialist": "Family Medicine", "hospital": "Apollo Clinic", "phone": "+91-98765-11002", "available": "Mon-Fri, 10AM-5PM", "rating": "4.7", "experience": "9 yrs", "patients": 1200},
    ],
    "Influenza": [
        {"name": "Dr. Suresh Reddy", "specialist": "General Physician", "hospital": "Sunshine Hospital", "phone": "+91-98765-11003", "available": "Mon-Sat, 8AM-7PM", "rating": "4.9", "experience": "15 yrs", "patients": 2000},
        {"name": "Dr. Anita Verma", "specialist": "Internal Medicine", "hospital": "Care Hospital", "phone": "+91-98765-11004", "available": "Tue-Sun, 9AM-5PM", "rating": "4.6", "experience": "10 yrs", "patients": 1100},
    ],
    "COVID-19": [
        {"name": "Dr. Vikram Nair", "specialist": "Pulmonologist", "hospital": "AIIMS Hospital", "phone": "+91-98765-11005", "available": "Mon-Fri, 9AM-4PM", "rating": "4.9", "experience": "18 yrs", "patients": 3000},
        {"name": "Dr. Meena Iyer", "specialist": "Infectious Disease", "hospital": "Fortis Hospital", "phone": "+91-98765-11006", "available": "Mon-Sat, 10AM-6PM", "rating": "4.8", "experience": "14 yrs", "patients": 2200},
    ],
    "Malaria": [
        {"name": "Dr. Arun Patel", "specialist": "Infectious Disease", "hospital": "Government General Hospital", "phone": "+91-98765-11007", "available": "Mon-Sat, 8AM-2PM", "rating": "4.7", "experience": "11 yrs", "patients": 1800},
        {"name": "Dr. Kavitha Rao", "specialist": "Tropical Medicine", "hospital": "Manipal Hospital", "phone": "+91-98765-11008", "available": "Mon-Fri, 9AM-5PM", "rating": "4.8", "experience": "13 yrs", "patients": 1600},
    ],
    "Typhoid": [
        {"name": "Dr. Sanjay Gupta", "specialist": "Gastroenterologist", "hospital": "Max Hospital", "phone": "+91-98765-11009", "available": "Mon-Sat, 9AM-6PM", "rating": "4.8", "experience": "16 yrs", "patients": 2100},
        {"name": "Dr. Lakshmi Devi", "specialist": "Internal Medicine", "hospital": "Yashoda Hospital", "phone": "+91-98765-11010", "available": "Tue-Sun, 10AM-5PM", "rating": "4.6", "experience": "8 yrs", "patients": 900},
    ],
    "Gastroenteritis": [
        {"name": "Dr. Rajesh Menon", "specialist": "Gastroenterologist", "hospital": "Columbia Asia Hospital", "phone": "+91-98765-11011", "available": "Mon-Sat, 9AM-6PM", "rating": "4.7", "experience": "12 yrs", "patients": 1400},
        {"name": "Dr. Sunita Joshi", "specialist": "General Physician", "hospital": "Narayana Health", "phone": "+91-98765-11012", "available": "Mon-Fri, 8AM-4PM", "rating": "4.5", "experience": "7 yrs", "patients": 800},
    ],
    "Pneumonia": [
        {"name": "Dr. Harish Babu", "specialist": "Pulmonologist", "hospital": "Chest Disease Hospital", "phone": "+91-98765-11013", "available": "Mon-Sat, 9AM-5PM", "rating": "4.9", "experience": "20 yrs", "patients": 3500},
        {"name": "Dr. Deepa Krishnan", "specialist": "Respiratory Medicine", "hospital": "Fortis Hospital", "phone": "+91-98765-11014", "available": "Mon-Fri, 10AM-6PM", "rating": "4.7", "experience": "11 yrs", "patients": 1300},
    ],
    "Migraine": [
        {"name": "Dr. Prasad Rao", "specialist": "Neurologist", "hospital": "NIMHANS", "phone": "+91-98765-11015", "available": "Mon-Fri, 9AM-4PM", "rating": "4.9", "experience": "22 yrs", "patients": 4000},
        {"name": "Dr. Rekha Pillai", "specialist": "Neurology", "hospital": "Aster Hospital", "phone": "+91-98765-11016", "available": "Tue-Sat, 10AM-5PM", "rating": "4.8", "experience": "14 yrs", "patients": 1900},
    ],
    "Dengue": [
        {"name": "Dr. Mohan Das", "specialist": "Infectious Disease", "hospital": "Government Fever Hospital", "phone": "+91-98765-11017", "available": "Mon-Sat, 8AM-3PM", "rating": "4.8", "experience": "17 yrs", "patients": 2800},
        {"name": "Dr. Usha Nambiar", "specialist": "Internal Medicine", "hospital": "Amrita Hospital", "phone": "+91-98765-11018", "available": "Mon-Fri, 9AM-5PM", "rating": "4.6", "experience": "9 yrs", "patients": 1000},
    ],
    "Allergy": [
        {"name": "Dr. Kiran Shah", "specialist": "Allergist & Immunologist", "hospital": "Allergy Care Center", "phone": "+91-98765-11019", "available": "Mon-Sat, 10AM-6PM", "rating": "4.7", "experience": "13 yrs", "patients": 1700},
        {"name": "Dr. Padma Venkat", "specialist": "Dermatologist", "hospital": "Skin & Allergy Clinic", "phone": "+91-98765-11020", "available": "Mon-Fri, 9AM-5PM", "rating": "4.6", "experience": "10 yrs", "patients": 1100},
    ],
    "Ear Infection": [
        {"name": "Dr. Sunil Mathew", "specialist": "ENT Specialist", "hospital": "ENT Care Hospital", "phone": "+91-98765-11021", "available": "Mon-Sat, 9AM-6PM", "rating": "4.8", "experience": "15 yrs", "patients": 2300},
        {"name": "Dr. Geetha Nair", "specialist": "Otolaryngologist", "hospital": "Hearing & ENT Clinic", "phone": "+91-98765-11022", "available": "Tue-Sun, 10AM-5PM", "rating": "4.7", "experience": "11 yrs", "patients": 1400},
    ],
    "Dental Issue": [
        {"name": "Dr. Ravi Shankar", "specialist": "Dentist", "hospital": "Smile Dental Clinic", "phone": "+91-98765-11023", "available": "Mon-Sat, 9AM-7PM", "rating": "4.9", "experience": "18 yrs", "patients": 3200},
        {"name": "Dr. Anjali Mehta", "specialist": "Oral Surgeon", "hospital": "Dental Care Center", "phone": "+91-98765-11024", "available": "Mon-Fri, 10AM-6PM", "rating": "4.7", "experience": "12 yrs", "patients": 1500},
    ],
    "Hypertension": [
        {"name": "Dr. Venkat Raman", "specialist": "Cardiologist", "hospital": "Heart Care Institute", "phone": "+91-98765-11025", "available": "Mon-Fri, 9AM-4PM", "rating": "4.9", "experience": "25 yrs", "patients": 5000},
        {"name": "Dr. Sarala Devi", "specialist": "Internal Medicine", "hospital": "Apollo Hospital", "phone": "+91-98765-11026", "available": "Mon-Sat, 10AM-5PM", "rating": "4.7", "experience": "14 yrs", "patients": 2000},
    ],
    "Heart Attack": [
        {"name": "Dr. Venkat Raman", "specialist": "Cardiologist", "hospital": "Heart Care Institute", "phone": "+91-98765-11025", "available": "Mon-Fri, 9AM-4PM", "rating": "4.9", "experience": "25 yrs", "patients": 5000},
        {"name": "Dr. Kiran Reddy", "specialist": "Interventional Cardiologist", "hospital": "Apollo Heart Centre", "phone": "+91-98765-11029", "available": "24/7 Emergency", "rating": "5.0", "experience": "28 yrs", "patients": 6000},
    ],
    "Anemia": [
        {"name": "Dr. Prakash Hegde", "specialist": "Hematologist", "hospital": "Blood & Cancer Center", "phone": "+91-98765-11027", "available": "Mon-Fri, 9AM-5PM", "rating": "4.8", "experience": "16 yrs", "patients": 2600},
        {"name": "Dr. Vimala Rao", "specialist": "General Physician", "hospital": "Wellness Clinic", "phone": "+91-98765-11028", "available": "Mon-Sat, 8AM-6PM", "rating": "4.6", "experience": "10 yrs", "patients": 1200},
    ],
}

@app.route("/symptoms", methods=["GET"])
def get_symptoms():
    all_symptoms = [
        # Original
        "fever", "cough", "headache", "fatigue", "sore throat",
        "runny nose", "body ache", "chills", "nausea", "vomiting",
        "diarrhea", "chest pain", "shortness of breath", "dizziness",
        "rash", "joint pain", "loss of appetite", "sweating", "sneezing",
        "stomach pain", "back pain", "eye redness", "ear pain", "toothache",
        # New
        "heart attack", "weakness", "itching", "throat pain",
        "muscle pain", "abdominal pain", "breathing difficulty",
        "high blood pressure", "anxiety", "insomnia",
        "weight loss", "hair loss", "constipation", "bloating",
        "indigestion", "heartburn", "knee pain", "shoulder pain",
        "neck pain", "leg pain", "cold", "acne", "gas"
    ]
    return jsonify({"symptoms": all_symptoms})

@app.route("/doctors/<disease>", methods=["GET"])
def get_doctors(disease):
    doctors = DOCTORS.get(disease, [])
    return jsonify({"disease": disease, "doctors": doctors})

HOME_VISIT_DOCTORS = [
    {"name": "Dr. Arjun Mehta", "specialist": "General Physician", "phone": "+91-98765-30001", "fee": "₹500", "eta": "30-45 mins", "rating": "4.9", "visits": 320},
    {"name": "Dr. Sneha Kapoor", "specialist": "Family Medicine", "phone": "+91-98765-30002", "fee": "₹600", "eta": "20-30 mins", "rating": "4.8", "visits": 210},
    {"name": "Dr. Ravi Teja", "specialist": "Internal Medicine", "phone": "+91-98765-30003", "fee": "₹700", "eta": "45-60 mins", "rating": "4.7", "visits": 180},
]

@app.route("/home-visit-doctors", methods=["GET"])
def home_visit_doctors():
    return jsonify({"doctors": HOME_VISIT_DOCTORS})

@app.route("/request-home-visit", methods=["POST"])
def request_home_visit():
    data = request.get_json()
    return jsonify({
        "success": True,
        "message": f"Home visit requested successfully! Dr. {data.get('doctor')} will arrive in {data.get('eta')}.",
        "booking_id": f"HV{os.urandom(3).hex().upper()}",
        "patient_name": data.get("name"),
        "address": data.get("address"),
        "doctor": data.get("doctor"),
        "eta": data.get("eta")
    })

@app.route("/nearby-hospitals", methods=["GET"])
def nearby_hospitals():
    return jsonify({"hospitals": NEARBY_HOSPITALS})

@app.route("/nearby-medical-shops", methods=["GET"])
def nearby_medical_shops():
    return jsonify({"shops": NEARBY_MEDICAL_SHOPS})

if __name__ == "__main__":
    if clf is None:
        print("[WARNING] Model not found. Run 'python train_model.py' first!")
    else:
        print("[OK] Model loaded successfully!")
    app.run(debug=True, port=5000)

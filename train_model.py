import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# All possible symptoms (features)
SYMPTOMS = [
    "fever", "cough", "headache", "fatigue", "sore_throat",
    "runny_nose", "body_ache", "chills", "nausea", "vomiting",
    "diarrhea", "chest_pain", "shortness_of_breath", "dizziness",
    "rash", "joint_pain", "loss_of_appetite", "sweating", "sneezing",
    "stomach_pain", "back_pain", "eye_redness", "ear_pain", "toothache",
    "heart_attack", "cold", "weakness", "itching", "skin_rash",
    "throat_pain", "muscle_pain", "abdominal_pain", "breathing_difficulty",
    "high_blood_pressure", "low_blood_pressure", "anxiety", "depression",
    "insomnia", "weight_loss", "weight_gain", "hair_loss", "acne",
    "constipation", "bloating", "gas", "indigestion", "heartburn",
    "knee_pain", "shoulder_pain", "neck_pain", "leg_pain", "foot_pain"
]

# Disease dataset: each row = symptom pattern, label = disease
DATASET = [
    # fever, cough, headache, fatigue, sore_throat, runny_nose, body_ache, chills, nausea, vomiting,
    # diarrhea, chest_pain, shortness_of_breath, dizziness, rash, joint_pain, loss_of_appetite,
    # sweating, sneezing, stomach_pain, back_pain, eye_redness, ear_pain, toothache

    # Common Cold
    ([0,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0], "Common Cold"),
    ([0,1,0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0], "Common Cold"),
    ([0,1,1,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0], "Common Cold"),

    # Flu (Influenza)
    ([1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0], "Influenza"),
    ([1,1,1,1,0,0,1,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0], "Influenza"),
    ([1,1,1,1,1,0,1,1,0,0,0,0,0,0,0,0,1,1,0,0,0,0,0,0], "Influenza"),

    # COVID-19
    ([1,1,1,1,1,0,1,1,0,0,0,1,1,0,0,0,1,0,0,0,0,0,0,0], "COVID-19"),
    ([1,1,0,1,0,0,0,1,0,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0], "COVID-19"),
    ([1,1,1,1,0,0,1,0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,0], "COVID-19"),

    # Malaria
    ([1,0,1,1,0,0,1,1,1,1,0,0,0,0,0,1,0,1,0,0,0,0,0,0], "Malaria"),
    ([1,0,1,1,0,0,1,1,1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0], "Malaria"),

    # Typhoid
    ([1,0,1,1,0,0,1,0,1,0,1,0,0,0,0,0,1,0,0,1,0,0,0,0], "Typhoid"),
    ([1,0,1,1,0,0,0,0,1,1,1,0,0,0,0,0,1,0,0,1,0,0,0,0], "Typhoid"),

    # Gastroenteritis
    ([1,0,1,1,0,0,0,0,1,1,1,0,0,0,0,0,1,0,0,1,0,0,0,0], "Gastroenteritis"),
    ([0,0,1,1,0,0,0,0,1,1,1,0,0,0,0,0,1,0,0,1,0,0,0,0], "Gastroenteritis"),

    # Pneumonia
    ([1,1,1,1,0,0,1,1,0,0,0,1,1,0,0,0,0,1,0,0,0,0,0,0], "Pneumonia"),
    ([1,1,0,1,0,0,0,1,0,0,0,1,1,0,0,0,0,1,0,0,0,0,0,0], "Pneumonia"),

    # Migraine
    ([0,0,1,1,0,0,0,0,1,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0], "Migraine"),
    ([0,0,1,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0], "Migraine"),

    # Dengue
    ([1,0,1,1,0,0,1,0,1,0,0,0,0,0,1,1,0,1,0,0,0,0,0,0], "Dengue"),
    ([1,0,1,1,0,0,1,1,1,0,0,0,0,0,1,1,0,0,0,0,0,0,0,0], "Dengue"),

    # Allergy
    ([0,1,1,1,1,1,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,1,0,0], "Allergy"),
    ([0,1,0,0,1,1,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,1,0,0], "Allergy"),

    # Ear Infection
    ([1,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0], "Ear Infection"),
    ([1,0,1,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,1,0], "Ear Infection"),

    # Toothache / Dental
    ([0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1], "Dental Issue"),
    ([1,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1], "Dental Issue"),

    # Hypertension
    ([0,0,1,1,0,0,0,0,0,0,0,1,0,1,0,0,0,0,0,0,0,0,0,0], "Hypertension"),
    ([0,0,1,0,0,0,0,0,0,0,0,1,1,1,0,0,0,0,0,0,0,0,0,0], "Hypertension"),

    # Anemia
    ([0,0,1,1,0,0,0,0,0,0,0,0,1,1,0,0,1,0,0,0,0,0,0,0], "Anemia"),
    ([0,0,0,1,0,0,0,0,0,0,0,0,0,1,0,0,1,0,0,0,0,0,0,0], "Anemia"),
]

RECOMMENDATIONS = {
    "Common Cold": {
        "advice": "Rest, stay hydrated, and take OTC cold medicine.",
        "doctor": "Visit a doctor if symptoms last more than 10 days.",
        "medicines": ["Paracetamol", "Antihistamines", "Decongestants"],
        "severity": "Low"
    },
    "Influenza": {
        "advice": "Rest, drink fluids, and take antiviral medication if prescribed.",
        "doctor": "See a doctor within 48 hours for antiviral treatment.",
        "medicines": ["Oseltamivir (Tamiflu)", "Paracetamol", "Ibuprofen"],
        "severity": "Medium"
    },
    "COVID-19": {
        "advice": "Isolate immediately, monitor oxygen levels, stay hydrated.",
        "doctor": "Get tested and consult a doctor immediately.",
        "medicines": ["Paracetamol", "Vitamin C", "Zinc supplements"],
        "severity": "High"
    },
    "Malaria": {
        "advice": "Seek immediate medical attention. Avoid mosquito exposure.",
        "doctor": "Visit a doctor immediately for blood test and antimalarial drugs.",
        "medicines": ["Chloroquine", "Artemisinin-based therapy"],
        "severity": "High"
    },
    "Typhoid": {
        "advice": "Drink clean water, eat light food, complete antibiotic course.",
        "doctor": "See a doctor for blood/stool test and antibiotics.",
        "medicines": ["Ciprofloxacin", "Azithromycin", "Ceftriaxone"],
        "severity": "High"
    },
    "Gastroenteritis": {
        "advice": "Stay hydrated with ORS, eat bland food, rest.",
        "doctor": "See a doctor if vomiting/diarrhea persists over 2 days.",
        "medicines": ["ORS", "Probiotics", "Loperamide"],
        "severity": "Medium"
    },
    "Pneumonia": {
        "advice": "Rest, stay warm, take prescribed antibiotics completely.",
        "doctor": "See a doctor immediately for chest X-ray and antibiotics.",
        "medicines": ["Amoxicillin", "Azithromycin", "Paracetamol"],
        "severity": "High"
    },
    "Migraine": {
        "advice": "Rest in a dark quiet room, apply cold compress, avoid triggers.",
        "doctor": "See a neurologist if migraines are frequent.",
        "medicines": ["Ibuprofen", "Sumatriptan", "Paracetamol"],
        "severity": "Medium"
    },
    "Dengue": {
        "advice": "Rest, drink plenty of fluids, monitor platelet count.",
        "doctor": "Visit a doctor immediately for blood test.",
        "medicines": ["Paracetamol (avoid Aspirin/Ibuprofen)", "ORS"],
        "severity": "High"
    },
    "Allergy": {
        "advice": "Avoid allergens, keep windows closed, use air purifier.",
        "doctor": "See an allergist for allergy testing.",
        "medicines": ["Cetirizine", "Loratadine", "Nasal sprays"],
        "severity": "Low"
    },
    "Ear Infection": {
        "advice": "Keep ear dry, apply warm compress, take prescribed antibiotics.",
        "doctor": "See an ENT doctor for proper diagnosis.",
        "medicines": ["Amoxicillin", "Ear drops", "Paracetamol"],
        "severity": "Medium"
    },
    "Dental Issue": {
        "advice": "Rinse with warm salt water, avoid very hot/cold foods.",
        "doctor": "Visit a dentist as soon as possible.",
        "medicines": ["Ibuprofen", "Clove oil (temporary relief)"],
        "severity": "Medium"
    },
    "Hypertension": {
        "advice": "Reduce salt intake, exercise regularly, manage stress.",
        "doctor": "See a cardiologist for blood pressure management.",
        "medicines": ["Amlodipine", "Lisinopril", "Metoprolol"],
        "severity": "High"
    },
    "Anemia": {
        "advice": "Eat iron-rich foods (spinach, meat), take iron supplements.",
        "doctor": "See a doctor for blood test and iron therapy.",
        "medicines": ["Iron supplements", "Vitamin B12", "Folic acid"],
        "severity": "Medium"
    },
    "Heart Attack": {
        "advice": "Call emergency services immediately (108). Chew aspirin if available. Lie down and stay calm. Do NOT drive yourself.",
        "doctor": "EMERGENCY — Call 108 immediately. Go to nearest hospital emergency room NOW.",
        "medicines": ["Aspirin (chew immediately)", "Nitroglycerin (if prescribed)"],
        "severity": "High"
    },
}

def train_and_save():
    X = [row[0] for row in DATASET]
    y = [row[1] for row in DATASET]

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X, y)

    os.makedirs("model", exist_ok=True)
    joblib.dump(clf, "model/health_model.pkl")
    joblib.dump(SYMPTOMS, "model/symptoms.pkl")
    joblib.dump(RECOMMENDATIONS, "model/recommendations.pkl")
    print("[OK] Model trained and saved successfully!")

if __name__ == "__main__":
    train_and_save()

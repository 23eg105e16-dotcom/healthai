# 🏥 Health AI - Smart Symptom Analyzer

An AI-powered health assistant web app built with Python Flask and Machine Learning.

## ✨ Features

- 🤖 **AI Symptom Analysis** - Detect diseases from symptoms using Machine Learning
- 🎙️ **Voice Recognition** - Speak your symptoms using AI Speaker
- 👨‍⚕️ **Doctor Consultants** - Get specialist doctor recommendations with ratings
- 🏠 **Doctor Home Visit** - Request a doctor to visit your home
- 🏥 **Nearby Hospitals** - Find hospitals near you with directions
- 💊 **Nearby Pharmacies** - Find medical shops with home delivery
- 📊 **Health Dashboard** - Track your health history and analyses
- 🔐 **Login & Register** - Secure user authentication

## 🦠 Diseases Detected

Common Cold, Influenza, COVID-19, Malaria, Typhoid, Gastroenteritis,
Pneumonia, Migraine, Dengue, Allergy, Ear Infection, Dental Issue,
Hypertension, Anemia, Heart Attack

## 🛠️ Tech Stack

- **Backend**: Python, Flask, Flask-CORS
- **ML Model**: Scikit-learn (Random Forest Classifier)
- **Speech**: SpeechRecognition, pydub, ffmpeg
- **Frontend**: HTML, CSS, JavaScript
- **Storage**: JSON (users), Joblib (model)

## 🚀 How to Run

### Option 1 - One Click
Double click `setup_and_run.bat`

### Option 2 - Manual
```bash
# Install packages
pip install flask flask-cors SpeechRecognition scikit-learn numpy joblib pydub

# Train the model (only once)
python train_model.py

# Start the server
python app.py
```

Open browser → `http://127.0.0.1:5000`

## 📁 Project Structure

```
Health AI/
├── app.py              ← Flask backend server
├── train_model.py      ← ML model training
├── requirements.txt    ← Python dependencies
├── setup_and_run.bat   ← One-click setup
├── templates/
│   ├── index.html      ← Main app page
│   ├── login.html      ← Login page
│   ├── register.html   ← Register page
│   └── dashboard.html  ← User dashboard
├── static/
│   ├── style.css       ← Main styles
│   ├── auth.css        ← Login/Register styles
│   ├── dashboard.css   ← Dashboard styles
│   └── script.js       ← Frontend logic
└── model/              ← Saved ML model (auto-generated)
```

## 👤 Default Login

After registering, login with your username and password.

## ⚠️ Disclaimer

This app is for informational purposes only. Always consult a qualified doctor for medical advice.

## 📄 License

MIT License - Free to use and modify.

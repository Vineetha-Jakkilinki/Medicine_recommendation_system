# 🩺 AI Health Assistant

An AI-powered web application that predicts possible diseases based on user symptoms and provides personalized recommendations like medications, diet plans, precautions, and workout suggestions.

---

## 🚀 Live Demo
🔗 [Click Here to View the App](https://medicinerecommendationsystembyvineetha-pt2i9blptqjbj3hfsaa2ig.streamlit.app/#know-what-your-symptoms-mean)

---

## Features

- Disease Prediction using Machine Learning
- Symptom Input (Dropdown + Natural Language)
- Medication Suggestions
- Diet Recommendations
- Precautions & Safety Tips
- Workout Guidance
- AI Doctor Chatbot (LLM Integration)
- Instant Results with Confidence Score

---

##  How It Works

1. User selects or types symptoms  
2. Symptoms are converted into a structured format  
3. Machine Learning model predicts the disease  
4. System displays:
   - Disease name
   - Description
   - Medications
   - Diet
   - Precautions
   - Workout  
5. AI chatbot answers user queries about the condition  

---

## 🛠️ Tech Stack

- **Frontend**: Streamlit + Custom CSS
- **Backend**: Python
- **Machine Learning**: Scikit-learn
- **Data Handling**: Pandas, NumPy
- **Model Storage**: Pickle
- **AI Chatbot**: Groq API (LLM)
- **Deployment**: Streamlit Cloud / Render

---

## 📊 Dataset

- 41 Diseases
- 132 Symptoms
- Additional datasets for:
  - Descriptions
  - Medications
  - Diet plans
  - Precautions
  - Workout recommendations

---

## ⚙️ Installation & Setup

```bash
# Clone the repository
git clone https://github.com/Vineetha-Jakkilinki/Medicine_recommendation_system.git

# Navigate to project
cd Medicine_recommendation_system

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py

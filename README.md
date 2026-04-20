# Churn Prediction System

A complete end-to-end Customer Churn Prediction system featuring an XGBoost model, a FastAPI backend, and an interactive Streamlit dashboard.

## 🚀 Features
- **Predictive Modeling**: XGBoost model trained on telecom churn data.
- **FastAPI Backend**: Robust API for single and batch predictions.
- **Explainability**: SHAP integration to show why customers are likely to churn.
- **Retention Engine**: Automated rule-based suggestions for customer retention.
- **Interactive Dashboard**: Streamlit UI for data visualization and real-time testing.

---

## 🛠️ Setup and Installation

Follow these steps to set up the project on your local machine.

### 1. Prerequisites
- Python 3.9 or higher installed.
- Git installed.

### 2. Clone the Repository
```bash
git clone https://github.com/ANAND060218/churn_prediction.git
cd churn_prediction
```

### 3. Create a Virtual Environment (Recommended)
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🏃 How to Run

You need to run both the **Backend** and the **Frontend** simultaneously.

### Step 1: Start the Backend (FastAPI)
In your first terminal:
```bash
python -m uvicorn app:app --port 8000
```
- The API will be available at: `http://localhost:8000`
- API documentation (Swagger UI) at: `http://localhost:8000/docs`

### Step 2: Start the Frontend (Streamlit)
In a second terminal:
```bash
python -m streamlit run dashboard.py
```
- The dashboard will open in your browser at: `http://localhost:8501`

---

## 📊 Project Structure
- `app.py`: FastAPI backend implementation.
- `dashboard.py`: Streamlit frontend code.
- `train_model.py`: Script to train and save the XGBoost model.
- `model.pkl`: The trained model artifact.
- `requirements.txt`: List of required Python packages.
- `data/`: Directory containing dataset files.

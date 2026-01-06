# RiskLens – Credit Default Predictor 💳📊

A full-stack **Machine Learning–powered credit default risk prediction platform** built with:

- Flask backend
- Scikit-learn ML model
- Admin-style professional dashboard UI
- Explainable AI (XAI) insights
- Batch CSV prediction support
- Interactive animated risk gauge

This application predicts **probability of loan default** and explains the drivers behind risk using model feature contributions.

---

## 🏷️ Project Badges

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Flask](https://img.shields.io/badge/Framework-Flask-black)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest-green)
![Status](https://img.shields.io/badge/Status-Production%20Ready-success)
![UI](https://img.shields.io/badge/UI-Admin%20Dashboard-blueviolet)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 🔗 Notebooks & Dataset Links

[![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://kaggle.com/)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/)

> Replace these links with your actual public assets when ready.

---

## 🛠 Tech Stack

<p align="left">
<img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white&style=for-the-badge"/>
<img src="https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white&style=for-the-badge"/>
<img src="https://img.shields.io/badge/Scikit%20Learn-F7931E?logo=scikitlearn&logoColor=white&style=for-the-badge"/>
<img src="https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white&style=for-the-badge"/>
<img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white&style=for-the-badge"/>
<img src="https://img.shields.io/badge/Matplotlib-11557c?style=for-the-badge"/>
<img src="https://img.shields.io/badge/Bootstrap-7952B3?logo=bootstrap&logoColor=white&style=for-the-badge"/>
<img src="https://img.shields.io/badge/Gunicorn-499848?logo=gunicorn&logoColor=white&style=for-the-badge"/>
</p>

---


---

## 🖼️ Screenshots

### 🏠 Home Dashboard
![Home Dashboard](screenshots/home_dashboard.png)

### 🧍 Single Prediction Form
![Single Prediction Form](screenshots/single_prediction_form.png)

### 🗂 Batch Prediction Page
![Batch Prediction](screenshots/batch_prediction.png)

### 🎯 Prediction Result Gauge
![Prediction Gauge](screenshots/prediction_gauge.png)

### 🧠 Explainability (XAI) Page
![Explainability Page](screenshots/explainability_xai.png)

### 📊 Model Dashboard
![Model Dashboard](screenshots/model_dashboard.png)

> These images are included with the project. If moving the project to GitHub, place these in a `screenshots/` folder and update paths if required.


---

## 🚀 Features

- ✔️ Machine learning credit risk model
- ✔️ Professional **admin dashboard UI**
- ✔️ Sidebar navigation + top bar
- ✔️ **Single applicant** default prediction
- ✔️ **Batch prediction** via CSV upload
- ✔️ Explainability dashboard
- ✔️ Animated gradient gauge meter
- ✔️ Model training pipeline included
- ✔️ Class distribution & feature importance charts
- ✔️ Deployment-ready (Render / Railway / Heroku)

---

## 🧠 Machine Learning Model

Algorithm used:

- Random Forest Classifier
- Class imbalance handling
- StandardScaler normalization pipeline

Training workflow:

1. load dataset  
2. clean missing & text data  
3. encode categorical attributes  
4. split train-test  
5. fit Random Forest  
6. save model + scaler (`joblib`)  
7. export charts to `/static/`  

Artifacts generated:

```
models/risklens_model.pkl
models/scaler.pkl
static/class_distribution.png
static/feature_importance.png
```

---

## 🗂 Project Structure

```
RiskLens – Credit Default Predictor
│
├── app.py
├── train_model.py
├── requirements.txt
├── Procfile
├── runtime.txt
│
├── models/
│   ├── risklens_model.pkl
│   └── scaler.pkl
│
├── data/
│   └── credit_risk_dataset.csv
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── class_distribution.png
│   └── feature_importance.png
│
├── screenshots/
│   ├── screenshots/home_dashboard.png
│   ├── screenshots/single_prediction_form.png
│   ├── screenshots/prediction_gauge.png
│   ├── screenshots/explainability_xai.png
│   ├── screenshots/model_dashboard.png
│   └── screenshots/batch_prediction.png
│
└── templates/
    ├── base.html
    ├── index.html
    ├── predict_single.html
    ├── result.html
    ├── batch_upload.html
    ├── explain.html
    └── dashboard.html
```

---

## ⚙️ Installation & Running Locally

### 1️⃣ Clone repository

```
git clone <your-repo-url>
cd RiskLens - Credit Default Predictor
```

### 2️⃣ Create virtual environment

```
python -m venv venv
```

Activate:

Windows:

```
venv\Scripts\activate
```

Linux / Mac:

```
source venv/bin/activate
```

### 3️⃣ Install dependencies

```
pip install -r requirements.txt
```

### 4️⃣ Train the model (optional re-train)

```
python train_model.py
```

### 5️⃣ Run application

```
python app.py
```

Visit:

```
http://127.0.0.1:5000/
```

---

## 📦 Batch Prediction CSV Format

Upload CSV must include the same **five features** used by the model:

- Income  
- Loan Amount  
- Interest Rate  
- Employment Length  
- Credit History Length  

Output file provides:

- risk label  
- default probability %  
- original input data  

---

## ☁️ Deployment

App is configured for platforms like:

- Render  
- Railway  
- Heroku  

Already included:

```
Procfile
runtime.txt
gunicorn
```

---

## 🧭 Use Cases

- lending & fintech  
- credit scoring research  
- ML model interpretability demos  
- analytics dashboard projects  
- portfolio showcase app  

---

## 👤 Author

**Tonumay Bhattacharya**  
📍 India  

### 📫 Contact

<p align="left">
<a href="mailto:tonumayworkspace@gmail.com"><img src="https://img.shields.io/badge/Email-D14836?style=for-the-badge&logo=gmail&logoColor=white"/></a>
<a href="[https://www.linkedin.com/](https://www.linkedin.com/in/tonumay-bhattacharya-049887365/)"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white"/></a>
<a href="[https://github.com/](https://github.com/tonumayworkspace-creator?tab=repositories)"><img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white"/></a>
</p>

> Replace LinkedIn/GitHub links above with your actual profile URLs when ready.

---

## 📜 License

This project is licensed under the **MIT License**.


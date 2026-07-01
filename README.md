# 🚗 Car Price Prediction System

An end-to-end machine learning web application that predicts the resale price of a car based on its specifications and history. The system trains a Random Forest Regressor on the CarDekho vehicle dataset and serves real-time predictions through a Flask web app.
🔗 **Live Demo:** [car-price-prediction-app.onrender.com](https://car-price-prediction-app.onrender.com)

🔗 **Live Demo:** [car-price-prediction-app.onrender.com](https://car-price-prediction-app.onrender.com)

---

## 👤 Developer

- **Name:** Krishangee Handique
- **Registration Number:** 23BEC10030

---

## 🛠️ Tech Stack

- **Language:** Python 3.10
- **ML & Data Processing:** Scikit-learn, Pandas, NumPy
- **Web Framework:** Flask
- **Production Server:** Gunicorn (WSGI)
- **Model Serialization:** Pickle
- **Dataset:** [Vehicle Dataset from CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho) (Kaggle)

---

## 📂 Project Structure

```
car-price-prediction-app/
│
├── static/
│   └── style.css            # Frontend styling
│
├── templates/
│   └── index.html           # Web form UI
│
├── app.py                   # Flask application
├── train.py                 # Data pipeline + model training script
├── car_price_model.pkl      # Trained Random Forest model
├── requirements.txt         # Python dependencies
├── Procfile                 # Deployment config (Render/Heroku)
├── runtime.txt              # Python runtime version
└── .gitignore
```

---

## 📊 Features Used

| Feature            | Type        | Notes                                              |
|---------------------|-------------|-----------------------------------------------------|
| Present Price        | Continuous  | Current showroom price (in Lakhs)                  |
| Kilometers Driven     | Discrete    | Total mileage                                       |
| Fuel Type             | Categorical | Petrol: 0, Diesel: 1, CNG: 2                        |
| Seller Type            | Categorical | Dealer: 0, Individual: 1                            |
| Transmission           | Categorical | Manual: 0, Automatic: 1                             |
| Owner                  | Discrete    | Number of previous owners                           |
| Car Age                | Continuous  | Derived from manufacturing year                     |

**Model performance:** R² ≈ 0.96, RMSE ≈ 0.98 Lakhs on the held-out test set.

---

## ⚙️ How to Run Locally

### 1. Set up the environment

```bash
conda create -n carprice python=3.10 -y
conda activate carprice
pip install -r requirements.txt
```

### 2. (Optional) Retrain the model

The trained model is already included (`car_price_model.pkl`), but you can retrain it yourself:

```bash
pip install opendatasets
python train.py
```
This downloads the dataset from Kaggle (you'll be prompted for your Kaggle username and API key) and regenerates `car_price_model.pkl`.

### 3. Run the app

```bash
python app.py
```

Then open `http://127.0.0.1:5000` in your browser.

---

## 🚀 Deployment

The project is ready to deploy on platforms like **Render** or **Heroku**:
- `Procfile` runs the app with Gunicorn: `web: gunicorn app:app`
- `requirements.txt` and `runtime.txt` pin the dependencies and Python version
- Just connect the GitHub repo to Render/Heroku and deploy — no extra config needed

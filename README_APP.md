# Road Accident Severity Prediction — Web App

## Setup (one time only)

```
pip install flask flask-cors
```

## Run the app

```
python app.py
```

Then open in your browser:
- **Laptop:** http://localhost:5000
- **Phone (same WiFi):** http://<your-laptop-ip>:5000

To find your laptop IP on Windows:
```
ipconfig
```
Look for "IPv4 Address" under your WiFi adapter.

## Pages
- **Dashboard** — Model comparison, accuracy chart, feature importances
- **Predictor** — Enter accident details → get real prediction from trained model
- **EDA** — Charts showing patterns in the 1.5M accident dataset

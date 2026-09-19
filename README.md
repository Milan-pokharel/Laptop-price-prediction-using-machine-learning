💻 Laptop Price Predictor

A machine learning web app that predicts the market price of a laptop based on its specifications — brand, RAM, CPU, GPU, storage,
display, and more. Built with scikit-learn, XGBoost, and Streamlit.



Repo: Laptop-price-prediction-using-machine-learning 
Live demo: https://laptop-price-prediction-using-machine-learning.streamlit.app/



Overview:
Buying a laptop means juggling a dozen specs at once — RAM, CPU generation, SSD vs HDD, display resolution, GPU — and it's hard
to tell whether a listed price is fair. This project trains a regression model on real laptop listings to estimate a fair market price
from those specs, and wraps it in a simple Streamlit interface so anyone can get an instant estimate.



Features:
 - Predicts laptop price from 12 specification inputs (brand, type, RAM, weight, touchscreen, IPS display, resolution, CPU, storage, GPU, OS)
 - Interactive Streamlit UI — no coding required to get a prediction
 - End-to-end preprocessing pipeline (screen resolution → PPI, memory string parsing → HDD/SSD, CPU/GPU brand extraction) built directly into the app
 - Trained on a real-world laptop pricing dataset with log-transformed target for better regression stability



Tech Stack:
Layer      	         Tools
Language	        Python
Data processing	  Pandas, NumPy
Modeling	        Scikit-learn, XGBoost
App / UI	        Streamlit
Deployment	      Heroku (Procfile + setup.sh)



How It Works:
1.Input: User selects laptop specs (brand, RAM, CPU, storage, screen size/resolution, GPU, OS, etc.) through the sidebar.
2.Feature engineering: Raw inputs are converted into model-ready features:
  - Screen resolution + size → PPI (pixels per inch)
  - ScreenResolution string → Touchscreen and IPS flags
  - Memory string (e.g. "256GB SSD + 1TB HDD") → separate HDD and SSD capacity columns
  - Cpu → simplified CPU brand buckets (i7 / i5 / i3 / Other Intel / AMD)
  - Gpu → GPU brand
  - OpSys → simplified OS category (Windows / Mac / Others)
3.Prediction: The engineered feature vector is passed through a trained scikit-learn pipeline. The model predicts log(price),
   which is exponentiated back to an actual price estimate.
4.Output: Predicted price is displayed instantly in the UI (in NPR).


Dataset:
The model is trained on laptop_data.csv, a laptop listings dataset containing specs such as company, type, RAM, weight, screen resolution,
CPU, memory (HDD/SSD), GPU, operating system, and price. Preprocessing and feature engineering are handled in laptop-price-predictor.ipynb.



Project Structure:
├── app.py                        # Streamlit app (preprocessing + prediction UI)
├── laptop-price-predictor.ipynb  # EDA, feature engineering, model training & evaluation
├── laptop_data.csv               # Raw dataset
├── pipe.pkl                      # Trained scikit-learn pipeline (serialized model)
├── requirements.txt              # Python dependencies
├── Procfile                      # Heroku process file
├── setup.sh                      # Streamlit config for Heroku deployment
└── .gitignore



Getting Started:
1.Prerequisites
  - Python 3.9+

2.Installation
  git clone https://github.com/Milan-pokharel/Laptop-price-prediction-using-machine-learning.git
  cd Laptop-price-prediction-using-machine-learning
  pip install -r requirements.txt
  
3.Run locally:
streamlit run app.py

The app will open in your browser at http://localhost:8501.



Deployment:

This app is configured for Heroku deployment out of the box:
  - setup.sh writes the Streamlit server config on startup
  - Procfile runs sh setup.sh && streamlit run app.py as the web process

To deploy your own copy, push this repo to a Heroku app with the Python buildpack enabled.



Model Performance:

Add your model's evaluation metrics here, e.g.

  Algorithm: [XGBoost Regressor / Random Forest / etc. — fill in the one used in the notebook]
  R² score: __
  MAE: __


Future Improvements
 - Add a FastAPI backend to separate inference from the UI layer
 - Containerize with Docker for consistent, portable deployment
 - Add automated model retraining and versioning
 - Expand dataset with more recent laptop listings for better generalization

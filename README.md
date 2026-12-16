# Crime Prediction Application

A Python and Streamlit application that takes date/time and geographic details from a user and uses saved preprocessing and machine-learning artifacts to generate a crime prediction.

> **Note:** This is a project/demo prediction tool, not an official crime report or a reliable basis for real-world safety decisions. Predictions depend on the training data and model quality.

## Features

- Streamlit-based user interface.
- Login flow using Streamlit Authenticator.
- Input fields for date/time, latitude, longitude, city, and state.
- Date feature extraction (year, month, and day).
- Categorical preprocessing using a saved one-hot encoder.
- Prediction using a saved KNN-named model artifact.

## Technology

- Python
- Streamlit
- Pandas
- Streamlit Authenticator
- Pickle-based model and encoder artifacts

## Repository files

- `app.py` — Streamlit application and prediction workflow.
- `generate_keys.py` — helper for generating password hashes.
- `knn_model_crime_name2.pkl` — saved prediction model.
- `one_hot_encoder.pkl` — saved categorical encoder.
- `hashed_pw.pkl` — saved authentication hashes.
- `Dataset.zip` — project dataset archive.
- `requirements.txt` — Python dependencies.

## Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/Sangeetha2224/Crime_Prediction.git
   cd Crime_Prediction
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   Windows:

   ```bash
   .venv\Scripts\activate
   ```

   macOS/Linux:

   ```bash
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the application:

   ```bash
   streamlit run app.py
   ```

## Important security and maintenance notes

- Do not commit real passwords, API keys, or other credentials. Use environment variables or a local secrets file excluded by `.gitignore`.
- The current repository contains serialized model files and a dataset archive. Only load pickle files from trusted sources.
- Before using this application, review the model training process, input validation, encoder compatibility, and prediction quality.
- Replace demo authentication credentials with securely managed user accounts before any deployment.

## Future improvements

- Document the dataset source, training steps, target variable, and evaluation metrics.
- Add input validation and clearer error messages for invalid coordinates and dates.
- Add automated tests for preprocessing and prediction.
- Provide a reproducible model-training notebook with a descriptive filename.

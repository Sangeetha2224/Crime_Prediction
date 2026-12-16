# Crime Prediction Application

A Python and Streamlit demonstration application that accepts date/time and geographic inputs and uses saved preprocessing and machine-learning artifacts to produce a crime prediction.

> **Important:** This is an academic/demo project only. It is not an official crime report, a validated risk assessment, or a reliable basis for personal safety or law-enforcement decisions. Model output depends on the training dataset, feature processing, and model quality.

## Features
- Streamlit-based user interface.
- Login flow using Streamlit Authenticator.
- Input fields for date/time, latitude, longitude, city, and state.
- Date feature extraction (year, month, and day).
- Categorical preprocessing using a saved one-hot encoder.
- Prediction using a saved model artifact.

## Technology
- Python
- Streamlit
- Pandas
- Streamlit Authenticator
- Pickle-based model and encoder artifacts

## Repository files
| File | Purpose |
|---|---|
| app.py | Streamlit application and prediction workflow |
| Untitled.ipynb | Project notebook |
| generate_keys.py | Generates password hashes from local environment input |
| knn_model_crime_name2.pkl | Saved prediction model |
| one_hot_encoder.pkl | Saved categorical encoder |
| hashed_pw.pkl | Existing authentication hash artifact |
| Dataset.zip | Dataset archive |
| requirements.txt | Python dependencies |

## Run locally
1. Clone: git clone https://github.com/Sangeetha2224/Crime_Prediction.git
2. Enter the project directory: cd Crime_Prediction
3. Create a virtual environment: python -m venv .venv
4. Activate it:
   - Windows: .venv\Scripts\Activate.ps1
   - macOS/Linux: source .venv/bin/activate
5. Install dependencies: pip install -r requirements.txt
6. Start the app: streamlit run app.py

## Security and limitations
- Only load pickle files from sources you trust.
- Replace demo authentication and cookie configuration before any deployment.
- Do not use real passwords, API keys, or production credentials in source control.
- The model-training workflow, dataset provenance, target definition, and evaluation metrics are not fully documented yet.
- Validate input ranges and confirm that the encoder and model were trained with the same feature order before relying on predictions.

## Recommended improvements
- Rename the notebook to a descriptive filename and document the training workflow.
- Document the dataset source, target variable, train/test split, and model evaluation metrics.
- Add input validation for dates and geographic coordinates.
- Add tests for preprocessing and prediction.
- Move authentication configuration to environment-based settings and remove demo credentials.
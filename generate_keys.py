"""Generate Streamlit Authenticator password hashes from local environment values.

Set APP_USER_PASSWORDS to three semicolon-separated passwords before running:
APP_USER_PASSWORDS="password-for-siva;password-for-sarika;password-for-sangee" python generate_keys.py

Do not commit the environment variable or generated local secrets.
"""

import os
import pickle
from pathlib import Path

import streamlit_authenticator as stauth

passwords_value = os.environ.get("APP_USER_PASSWORDS", "")
passwords = passwords_value.split(";") if passwords_value else []

if len(passwords) != 3 or any(not password for password in passwords):
    raise SystemExit(
        "Set APP_USER_PASSWORDS to three non-empty semicolon-separated passwords."
    )

hashed_passwords = stauth.Hasher(passwords).generate()

file_path = Path(__file__).parent / "hashed_pw.pkl"
with file_path.open("wb") as file:
    pickle.dump(hashed_passwords, file)

print(f"Password hashes saved to {file_path}")


import requests

import os
import requests

from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

# ==========================================
# 1. COMMON HTTP REQUEST FUNCTION
# ==========================================

def api_request(method, endpoint, **kwargs):

    response = requests.request(

        method=method,

        url=f"{BASE_URL}{endpoint}",

        timeout=120,

        **kwargs

    )

    response.raise_for_status()

    return response.json()

# ==========================================
# 2. BACKEND HEALTH CHECK
# ==========================================

def check_health():

    return api_request(
        "GET",
        "/health"
    )

# ==========================================
# 3. MODEL INFORMATION
# ==========================================

def fetch_model_info():

    return api_request(
        "GET",
        "/model-info"
    )

# ==========================================
# 4. SINGLE PREDICTION
# ==========================================

def predict_single(message, save_history=False):

    return api_request(

        "POST",

        "/predict",

        json={

            "message": message,

            "save_history": save_history

        }

    )

# ==========================================
# 5. BULK PREDICTION
# ==========================================

def predict_multiple(messages, save_history=False):

    return api_request(

        "POST",

        "/predict/bulk",

        json={

            "messages": messages,

            "save_history": save_history

        }

    )

# ==========================================
# 6. GET HISTORY
# ==========================================

def fetch_history():

    return api_request(
        "GET",
        "/history"
    )

# ==========================================
# 7. GET ANALYTICS
# ==========================================

def fetch_analytics():

    return api_request(
        "GET",
        "/analytics"
    )

# ==========================================
# 8. DELETE ONE RECORD
# ==========================================

def remove_record(prediction_id):

    return api_request(

        "DELETE",

        f"/history/{prediction_id}"

    )

# ==========================================
# 9. CLEAR HISTORY
# ==========================================

def remove_all_records():

    return api_request(

        "DELETE",

        "/history",

        params={"confirm": True}

    )
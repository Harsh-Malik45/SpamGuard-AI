import os

from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException

from pydantic import (
    BaseModel,
    Field,
    field_validator
)

from contextlib import asynccontextmanager

from backend.ml_engine import (
    load_model,
    predict_message,
    predict_bulk,
    get_model_info
)
from backend.database import (
    create_table,
    save_prediction,
    save_bulk_predictions,
    get_history,
    get_statistics,
    delete_prediction,
    clear_history
)


# ==========================================
# 1. ENVIRONMENT CONFIGURATION
# ==========================================

load_dotenv()

ENABLE_HISTORY = (
    os.getenv("ENABLE_HISTORY", "false").lower()
    == "true"
)


# ==========================================
# 2. HISTORY ACCESS PROTECTION
# ==========================================

def require_history():

    if not ENABLE_HISTORY:

        raise HTTPException(

            status_code=403,

            detail="Prediction history is disabled."

        )


# ==========================================
# 3. APPLICATION STARTUP
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    create_table()

    load_model()

    print("SpamGuard AI backend started!")

    print(f"History Enabled: {ENABLE_HISTORY}")

    yield

    print("SpamGuard AI backend stopped!")


# ==========================================
# 4. FASTAPI CONFIGURATION
# ==========================================

app = FastAPI(

    title="SpamGuard AI API",

    description=(
        "Machine Learning REST API for SMS "
        "spam detection and analytics"
    ),

    version="1.0.0",

    lifespan=lifespan

)


# ==========================================
# 5. REQUEST SCHEMAS
# ==========================================

class PredictionRequest(BaseModel):

    message: str = Field(

        min_length=1,

        max_length=10000

    )

    save_history: bool = False

    @field_validator("message")
    @classmethod
    def validate_message(cls, value):

        if not value.strip():

            raise ValueError(
                "Message cannot be blank."
            )

        return value


class BulkPredictionRequest(BaseModel):

    messages: list[str] = Field(

        min_length=1,

        max_length=5000

    )

    save_history: bool = False

    @field_validator("messages")
    @classmethod
    def validate_messages(cls, values):

        for message in values:

            if not message.strip():

                raise ValueError(
                    "Messages cannot be blank."
                )

            if len(message) > 10000:

                raise ValueError(
                    "Message exceeds 10000 characters."
                )

        return values


# ==========================================
# 6. HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {

        "application": "SpamGuard AI",

        "version": "1.0.0",

        "status": "Running",

        "history_enabled": ENABLE_HISTORY,

        "documentation": "/docs"

    }


# ==========================================
# 7. HEALTH CHECK
# ==========================================

@app.get("/health")
def health_check():

    return {

        "status": "healthy",

        "model_loaded": True,

        "history_enabled": ENABLE_HISTORY

    }


# ==========================================
# 8. MODEL INFORMATION
# ==========================================

@app.get("/model-info")
def model_information():

    return get_model_info()


# ==========================================
# 9. SINGLE PREDICTION
# ==========================================

@app.post("/predict")
def single_prediction(request: PredictionRequest):

    result = predict_message(
        request.message
    )

    should_save = (
        request.save_history and ENABLE_HISTORY
    )

    if should_save:

        save_prediction(

            message=result["message"],

            prediction=result["prediction"],

            spam_probability=result["spam_probability"],

            ham_probability=result["ham_probability"],

            source="Single"

        )

    result["saved_to_history"] = should_save

    return result


# ==========================================
# 10. BULK PREDICTION
# ==========================================

@app.post("/predict/bulk")
def bulk_prediction(request: BulkPredictionRequest):

    results = predict_bulk(
        request.messages
    )

    should_save = (
        request.save_history and ENABLE_HISTORY
    )

    if should_save:

        records = [

            (

                result["message"],

                result["prediction"],

                result["spam_probability"],

                result["ham_probability"]

            )

            for result in results

        ]

        save_bulk_predictions(records)

    total = len(results)

    spam = sum(

        result["prediction"] == "Spam"

        for result in results

    )

    ham = total - spam

    return {

        "total": total,

        "spam": spam,

        "ham": ham,

        "spam_rate": round(

            spam / total * 100
            if total > 0 else 0,

            2

        ),

        "saved_to_history": should_save,

        "results": results

    }


# ==========================================
# 11. PREDICTION HISTORY
# ==========================================

@app.get("/history")
def prediction_history():

    require_history()

    df = get_history()

    return {

        "total": len(df),

        "records": df.to_dict(
            orient="records"
        )

    }


# ==========================================
# 12. ANALYTICS
# ==========================================

@app.get("/analytics")
def analytics():

    require_history()

    stats = get_statistics()

    total = stats["total"]

    spam = stats["spam"]

    stats["spam_rate"] = round(

        spam / total * 100
        if total > 0 else 0,

        2

    )

    return stats


# ==========================================
# 13. DELETE INDIVIDUAL RECORD
# ==========================================

@app.delete("/history/{prediction_id}")
def remove_prediction(prediction_id: int):

    require_history()

    df = get_history()

    if prediction_id not in df["id"].tolist():

        raise HTTPException(

            status_code=404,

            detail="Prediction record not found."

        )

    delete_prediction(prediction_id)

    return {

        "status": "success",

        "message": "Prediction deleted.",

        "id": prediction_id

    }


# ==========================================
# 14. CLEAR COMPLETE HISTORY
# ==========================================

@app.delete("/history")
def remove_all_history(confirm: bool = False):

    require_history()

    if not confirm:

        raise HTTPException(

            status_code=400,

            detail="Deletion requires confirmation."

        )

    clear_history()

    return {

        "status": "success",

        "message": "Prediction history cleared."

    }

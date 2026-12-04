
import sqlite3
import pandas as pd

from pathlib import Path
from datetime import datetime
from contextlib import closing

import os
from dotenv import load_dotenv

load_dotenv()


BASE_DIR = Path(__file__).resolve().parent.parent

DB_NAME = Path(
    os.getenv(
        "DATABASE_PATH",
        str(BASE_DIR / "spamguard.db")
    )
)

if not DB_NAME.is_absolute():
    DB_NAME = BASE_DIR / DB_NAME

DB_NAME.parent.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 1. DATABASE CONNECTION
# ==========================================

def get_connection():

    conn = sqlite3.connect(
        DB_NAME,
        timeout=10
    )

    return conn


# ==========================================
# 2. CREATE TABLE
# ==========================================

def create_table():

    with closing(get_connection()) as conn:

        with conn:

            conn.execute("""
                CREATE TABLE IF NOT EXISTS predictions (

                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    message TEXT NOT NULL,

                    prediction TEXT NOT NULL,

                    spam_probability REAL NOT NULL,

                    ham_probability REAL NOT NULL,

                    source TEXT NOT NULL,

                    created_at TEXT NOT NULL

                )
            """)


# ==========================================
# 3. SAVE SINGLE PREDICTION
# ==========================================

def save_prediction(
    message,
    prediction,
    spam_probability,
    ham_probability,
    source="Single"
):

    created_at = datetime.now().isoformat(
        sep=" ",
        timespec="seconds"
    )

    with closing(get_connection()) as conn:

        with conn:

            conn.execute("""

                INSERT INTO predictions (

                    message,
                    prediction,
                    spam_probability,
                    ham_probability,
                    source,
                    created_at

                )

                VALUES (?, ?, ?, ?, ?, ?)

            """, (

                message,
                prediction,
                float(spam_probability),
                float(ham_probability),
                source,
                created_at

            ))


# ==========================================
# 4. SAVE BULK PREDICTIONS
# ==========================================

def save_bulk_predictions(records):

    created_at = datetime.now().isoformat(
        sep=" ",
        timespec="seconds"
    )

    rows = [

        (
            str(message),
            prediction,
            float(spam_probability),
            float(ham_probability),
            "Bulk",
            created_at
        )

        for (
            message,
            prediction,
            spam_probability,
            ham_probability
        ) in records

    ]

    with closing(get_connection()) as conn:

        with conn:

            conn.executemany("""

                INSERT INTO predictions (

                    message,
                    prediction,
                    spam_probability,
                    ham_probability,
                    source,
                    created_at

                )

                VALUES (?, ?, ?, ?, ?, ?)

            """, rows)


# ==========================================
# 5. FETCH PREDICTION HISTORY
# ==========================================

def get_history():

    with closing(get_connection()) as conn:

        df = pd.read_sql_query("""

            SELECT * FROM predictions

            ORDER BY id DESC

        """, conn)

    return df


# ==========================================
# 6. FETCH STATISTICS
# ==========================================

def get_statistics():

    with closing(get_connection()) as conn:

        cursor = conn.execute("""

            SELECT

                COUNT(*),

                SUM(
                    CASE WHEN prediction = 'Spam'
                    THEN 1 ELSE 0 END
                ),

                SUM(
                    CASE WHEN prediction = 'Not Spam'
                    THEN 1 ELSE 0 END
                )

            FROM predictions

        """)

        total, spam, ham = cursor.fetchone()

    return {

        "total": total or 0,
        "spam": spam or 0,
        "ham": ham or 0

    }


# ==========================================
# 7. DELETE SINGLE RECORD
# ==========================================

def delete_prediction(prediction_id):

    with closing(get_connection()) as conn:

        with conn:

            conn.execute(

                "DELETE FROM predictions WHERE id = ?",

                (int(prediction_id),)

            )


# ==========================================
# 8. CLEAR COMPLETE HISTORY
# ==========================================

def clear_history():

    with closing(get_connection()) as conn:

        with conn:

            conn.execute(
                "DELETE FROM predictions"
            )


# ==========================================
# 9. DATABASE INITIALIZATION
# ==========================================

if __name__ == "__main__":

    create_table()

    print("Database created successfully!")

    print("Database location:", DB_NAME)

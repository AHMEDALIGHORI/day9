from typing import List

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

app = FastAPI(title="Day 9 - Smart Expense Categorization API")


class ExpenseInput(BaseModel):
    note: str = Field(..., min_length=2, max_length=200)
    amount: float = Field(..., ge=0, le=100000000)
    payment_mode: str = Field(..., min_length=2, max_length=30)


class CategoryScore(BaseModel):
    category: str
    confidence: float


class CategorizationResponse(BaseModel):
    predicted_category: str
    confidence: float
    top_suggestions: List[CategoryScore]


TRAINING_DATA = [
    {"note": "electricity bill payment", "amount": 12000, "payment_mode": "bank", "category": "Utilities"},
    {"note": "water bill", "amount": 3500, "payment_mode": "cash", "category": "Utilities"},
    {"note": "internet monthly package", "amount": 4200, "payment_mode": "bank", "category": "Utilities"},
    {"note": "gas bill for shop", "amount": 5100, "payment_mode": "cash", "category": "Utilities"},
    {"note": "mobile load for business", "amount": 1000, "payment_mode": "cash", "category": "Utilities"},
    {"note": "buy rice sacks wholesale", "amount": 56000, "payment_mode": "bank", "category": "Inventory"},
    {"note": "purchase grocery stock", "amount": 38000, "payment_mode": "bank", "category": "Inventory"},
    {"note": "buy detergent cartons", "amount": 17000, "payment_mode": "cash", "category": "Inventory"},
    {"note": "new beverage supply", "amount": 22000, "payment_mode": "bank", "category": "Inventory"},
    {"note": "snacks inventory restock", "amount": 14500, "payment_mode": "cash", "category": "Inventory"},
    {"note": "fuel for delivery bike", "amount": 2200, "payment_mode": "cash", "category": "Transport"},
    {"note": "rickshaw transport expense", "amount": 900, "payment_mode": "cash", "category": "Transport"},
    {"note": "truck unloading transport", "amount": 4300, "payment_mode": "cash", "category": "Transport"},
    {"note": "courier delivery charges", "amount": 1500, "payment_mode": "bank", "category": "Transport"},
    {"note": "petrol refill", "amount": 2600, "payment_mode": "cash", "category": "Transport"},
    {"note": "monthly staff salary", "amount": 30000, "payment_mode": "bank", "category": "Salary"},
    {"note": "cash salary helper", "amount": 12000, "payment_mode": "cash", "category": "Salary"},
    {"note": "salesman commission payout", "amount": 8000, "payment_mode": "bank", "category": "Salary"},
    {"note": "advance wage payment", "amount": 5000, "payment_mode": "cash", "category": "Salary"},
    {"note": "employee overtime", "amount": 4500, "payment_mode": "bank", "category": "Salary"},
    {"note": "shop rent payment", "amount": 45000, "payment_mode": "bank", "category": "Rent"},
    {"note": "warehouse rent", "amount": 25000, "payment_mode": "bank", "category": "Rent"},
    {"note": "office monthly rent", "amount": 32000, "payment_mode": "bank", "category": "Rent"},
    {"note": "security deposit installment", "amount": 15000, "payment_mode": "cash", "category": "Rent"},
    {"note": "stall rent fee", "amount": 7000, "payment_mode": "cash", "category": "Rent"},
    {"note": "facebook ad campaign", "amount": 6000, "payment_mode": "bank", "category": "Marketing"},
    {"note": "banner printing", "amount": 3500, "payment_mode": "cash", "category": "Marketing"},
    {"note": "flyers distribution", "amount": 2000, "payment_mode": "cash", "category": "Marketing"},
    {"note": "shop signboard", "amount": 7800, "payment_mode": "bank", "category": "Marketing"},
    {"note": "whatsapp sponsored message", "amount": 2500, "payment_mode": "bank", "category": "Marketing"},
    {"note": "tea for customers", "amount": 650, "payment_mode": "cash", "category": "Misc"},
    {"note": "cleaning supplies", "amount": 1200, "payment_mode": "cash", "category": "Misc"},
    {"note": "shop maintenance repair", "amount": 5400, "payment_mode": "cash", "category": "Misc"},
    {"note": "stationery purchase", "amount": 900, "payment_mode": "cash", "category": "Misc"},
    {"note": "drinking water can", "amount": 450, "payment_mode": "cash", "category": "Misc"},
]


def build_model() -> tuple[Pipeline, dict]:
    df = pd.DataFrame(TRAINING_DATA)
    df["note"] = df["note"].str.lower().str.strip()
    df["payment_mode"] = df["payment_mode"].str.lower().str.strip()

    x = df[["note", "amount", "payment_mode"]]
    y = df["category"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )

    preprocess = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(ngram_range=(1, 2)), "note"),
            ("amount", StandardScaler(), ["amount"]),
            ("mode", OneHotEncoder(handle_unknown="ignore"), ["payment_mode"]),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocess", preprocess),
            (
                "classifier",
                LogisticRegression(max_iter=2000),
            ),
        ]
    )

    model.fit(x_train, y_train)
    _ = accuracy_score(y_test, model.predict(x_test))
    training_accuracy = accuracy_score(y, model.predict(x))

    metadata = {
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "training_accuracy": round(float(training_accuracy), 4),
        "categories": sorted(y.unique().tolist()),
    }

    return model, metadata


MODEL, MODEL_INFO = build_model()

KEYWORD_HINTS = {
    "Utilities": ["bill", "electricity", "gas", "internet", "water", "utility"],
    "Inventory": ["stock", "wholesale", "purchase", "supply", "cartons", "restock"],
    "Transport": ["fuel", "petrol", "delivery", "courier", "transport", "truck"],
    "Salary": ["salary", "wage", "overtime", "commission", "employee", "staff"],
    "Rent": ["rent", "deposit", "stall", "warehouse", "office"],
    "Marketing": ["ad", "campaign", "banner", "flyers", "sponsored", "signboard"],
    "Misc": ["tea", "cleaning", "stationery", "maintenance", "water can"],
}


@app.get("/")
def home() -> dict:
    return {"message": "Smart Expense Categorization API is running."}


@app.get("/model-info")
def model_info() -> dict:
    return MODEL_INFO


@app.post("/categorize", response_model=CategorizationResponse)
def categorize_expense(expense: ExpenseInput) -> dict:
    note_text = expense.note.lower().strip()

    for category, keywords in KEYWORD_HINTS.items():
        if any(keyword in note_text for keyword in keywords):
            return {
                "predicted_category": category,
                "confidence": 0.95,
                "top_suggestions": [
                    {"category": category, "confidence": 0.95},
                    {"category": "Review", "confidence": 0.03},
                    {"category": "Manual Override", "confidence": 0.02},
                ],
            }

    input_df = pd.DataFrame(
        [
            {
                "note": note_text,
                "amount": expense.amount,
                "payment_mode": expense.payment_mode.lower().strip(),
            }
        ]
    )

    probabilities = MODEL.predict_proba(input_df)[0]
    labels = MODEL.classes_
    top_indexes = np.argsort(probabilities)[::-1][:3]

    top_scores = [
        {
            "category": str(labels[i]),
            "confidence": round(float(probabilities[i]), 4),
        }
        for i in top_indexes
    ]

    best = top_scores[0]
    return {
        "predicted_category": best["category"],
        "confidence": best["confidence"],
        "top_suggestions": top_scores,
    }

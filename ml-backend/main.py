from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import pandas as pd
import os
from typing import Any, Dict, List, Optional, Tuple
from pymongo import MongoClient
from bson import ObjectId

# 1. Class to define the input data
class UserData(BaseModel):
    SeniorCitizen: int
    Dependents: int
    tenure: int
    OnlineSecurity: int
    OnlineBackup: int
    DeviceProtection: int
    TechSupport: int
    Contract: int
    PaperlessBilling: int
    MonthlyCharges: float
    TotalCharges: float

# Initialize FastAPI app
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# MongoDB connection (reads from model_train.User_Data)
# Note: Prefer setting MONGODB_URI in environment; falls back to provided URI for convenience.
MONGODB_URI = os.getenv(
    "MONGODB_URI",
    "mongodb+srv://tridipyza90:tridip@cluster.y4fpa.mongodb.net/LumenQuest?retryWrites=true&w=majority&appName=Cluster",
)
DB_NAME = os.getenv("MONGODB_DB", "model_train")
COLLECTION_NAME = os.getenv("MONGODB_COLLECTION", "User_Data")
mongo_client: MongoClient = MongoClient(MONGODB_URI)
mongo_db = mongo_client[DB_NAME]
user_collection = mongo_db[COLLECTION_NAME]

# Features expected by the model, in order
FEATURES: List[str] = [
    "SeniorCitizen",
    "Dependents",
    "tenure",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "Contract",
    "PaperlessBilling",
    "MonthlyCharges",
    "TotalCharges",
]

# Candidate user id fields that might exist in the collection
ID_FIELDS: List[str] = [
    "User_Id",
    "UserId",
    "user_id",
    "userId",
    "User ID",
    "User_ID",
    "user ID",
    "UID",
    "id",
    "ID",
    # common customer id variants
    "CustomerID",
    "Customer_Id",
    "customer_id",
    "customerID",
    "CustID",
    "custId",
]

def _coerce_numeric(value: Any) -> float:
    """Best-effort numeric coercion for ints/floats/strings; raises ValueError if impossible."""
    if value is None:
        raise ValueError("value is None")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        s = value.strip()
        if s == "":
            raise ValueError("empty string")
        # Remove common formatting like commas
        s = s.replace(",", "")
        return float(s)
    # Last resort: try to cast
    return float(value)

def _find_user_doc(user_id: int) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Try to locate a user document by a variety of id fields and value types.
    Returns the document and the field name used if found, else (None, None).
    """
    # 1) Try numeric lookup
    for field in ID_FIELDS:
        doc = user_collection.find_one({field: user_id})
        if doc:
            return doc, field
    # 2) Try string lookup
    sid = str(user_id)
    for field in ID_FIELDS:
        doc = user_collection.find_one({field: sid})
        if doc:
            return doc, field
    # 3) Try _id if the string looks like an ObjectId
    try:
        oid = ObjectId(sid)
        doc = user_collection.find_one({"_id": oid})
        if doc:
            return doc, "_id"
    except Exception:
        pass
    return None, None

def fetch_user_features(user_id: int) -> Dict[str, float]:
    """
    Fetch a user's feature values from MongoDB and coerce to numeric.
    Looks up by User_Id (int) and falls back to UserId if needed.
    Returns a dict keyed by FEATURES.
    """
    doc, matched_field = _find_user_doc(user_id)
    if not doc:
        raise KeyError("User not found")

    missing: List[str] = []
    features: Dict[str, float] = {}
    for key in FEATURES:
        if key not in doc:
            missing.append(key)
            continue
        try:
            val = _coerce_numeric(doc[key])
        except Exception:
            missing.append(key)
            continue
        features[key] = val

    if missing:
        raise ValueError(f"Missing or invalid fields: {', '.join(missing)}")

    return features


@app.get("/users/{user_id}/raw")
def get_user_raw(user_id: int):
    """Debug endpoint: returns the raw document (with _id stringified) for inspection."""
    doc, matched_field = _find_user_doc(user_id)
    if not doc:
        return {"error": "User not found"}
    # Convert ObjectId to string for JSON
    if "_id" in doc and isinstance(doc["_id"], ObjectId):
        doc["_id"] = str(doc["_id"])
    return {"matched_field": matched_field, "keys": sorted(list(doc.keys())), "doc": doc}


@app.get("/users/sample")
def get_users_sample(limit: int = 3):
    """Debug endpoint: show a few documents' key shapes to help align field names."""
    samples: List[Dict[str, Any]] = []
    for d in user_collection.find({}, limit=limit):
        d = dict(d)
        if "_id" in d and isinstance(d["_id"], ObjectId):
            d["_id"] = str(d["_id"])
        samples.append({"keys": sorted(list(d.keys())), "preview": {k: d[k] for k in list(d)[:10]}})
    return {"count": len(samples), "samples": samples}


def _predict_from_doc(doc: Dict[str, Any]):
    missing: List[str] = []
    features: List[float] = []
    for k in FEATURES:
        if k not in doc:
            missing.append(k)
            continue
        try:
            features.append(_coerce_numeric(doc[k]))
        except Exception:
            missing.append(k)
    if missing:
        return {"error": f"Missing or invalid fields: {', '.join(missing)}"}
    df = pd.DataFrame([features])
    pred = model.predict(df.values)[0]
    if pred == 1:
        recommendation = {
            "message": "This user is likely to churn. Here are some retention offers:",
            "offers": [
                "Offer a 20% discount on the current plan.",
                "Provide a free upgrade to a premium plan for 3 months.",
                "Offer a dedicated support agent.",
            ],
        }
    else:
        recommendation = {
            "message": "This user is not likely to churn. Here are some up-sell offers:",
            "offers": [
                "Upgrade to a faster internet plan.",
                "Add a new streaming service to the package.",
                "Get a discount on a new device.",
            ],
        }
    return {"churn_prediction": int(pred), "recommendation": recommendation}


@app.get("/predict/by-email/{email}")
def predict_by_email(email: str):
    doc = user_collection.find_one({"Email": email})
    if not doc:
        return {"error": "User not found by email"}
    return _predict_from_doc(doc)


@app.get("/predict/by-field")
def predict_by_field(field: str, value: str):
    # Try both exact string and numeric versions
    doc = user_collection.find_one({field: value})
    if not doc:
        try:
            num = _coerce_numeric(value)
            doc = user_collection.find_one({field: num})
        except Exception:
            pass
    if not doc:
        return {"error": f"User not found by {field}={value}"}
    return _predict_from_doc(doc)

# Load the machine learning model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

# 3. Prediction Endpoint
@app.post("/predict/{user_id}")
def predict_churn(user_id: int):
    # Fetch features from MongoDB
    try:
        features = fetch_user_features(user_id)
    except KeyError:
        return {"error": "User not found"}
    except ValueError as e:
        return {"error": str(e)}
    except Exception as e:
        return {"error": f"Unexpected error while fetching data: {e}"}

    # Prepare data for the model in the exact feature order
    row = [features[k] for k in FEATURES]
    model_input = pd.DataFrame([row])

    # Predict churn (pass only values to avoid feature-name warning)
    prediction = model.predict(model_input.values)[0]

    # Recommend offers based on prediction
    if prediction == 1:
        recommendation = {
            "message": "This user is likely to churn. Here are some retention offers:",
            "offers": [
                "You get 10% discount on the current plan if you subscribe for 3 months and 20% discount for the next 6 months",
                "Provide a free upgrade to a premium plan for 3 months.",
                "Offer a dedicated support agent.",
            ],
        }
    else:
        recommendation = {
            "message": "This user is not likely to churn. Here are some up-sell offers:",
            "offers": [
                "Upgrade to a better plan, One tier above and get a discount of 20% for the first 2 months.",
                "Add a new streaming service to the package.",
                "Get a discount on a new device.",
            ],
        }

    return {"user_id": user_id, "churn_prediction": int(prediction), "recommendation": recommendation}

# 4. Run the API with uvicorn
if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

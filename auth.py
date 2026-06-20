from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, EmailStr
from pymongo import MongoClient
from jose import jwt
from datetime import datetime, timedelta
import bcrypt
import os

router = APIRouter()

client = MongoClient(os.getenv("MONGO_URI"))
db = client["qrious"]
users = db["users"]

SECRET = os.getenv("JWT_SECRET", "qrioussecretkey999")

class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str

class LoginRequest(BaseModel):
    email: str
    password: str

def make_token(email: str, name: str):
    payload = {
        "email": email,
        "name": name,
        "exp": datetime.utcnow() + timedelta(days=30)
    }
    return jwt.encode(payload, SECRET, algorithm="HS256")

def decode_token(token: str):
    try:
        return jwt.decode(token, SECRET, algorithms=["HS256"])
    except:
        return None

@router.post("/register")
def register(req: RegisterRequest):
    if users.find_one({"email": req.email}):
        raise HTTPException(status_code=400, detail="Email already registered")
    hashed = bcrypt.hashpw(req.password.encode(), bcrypt.gensalt())
    users.insert_one({
        "name": req.name,
        "email": req.email,
        "password": hashed.decode()
    })
    token = make_token(req.email, req.name)
    return {"token": token, "name": req.name, "email": req.email}

@router.post("/login")
def login(req: LoginRequest):
    user = users.find_one({"email": req.email})
    if not user:
        raise HTTPException(status_code=400, detail="Invalid email or password")
    if not bcrypt.checkpw(req.password.encode(), user["password"].encode()):
        raise HTTPException(status_code=400, detail="Invalid email or password")
    token = make_token(req.email, user["name"])
    return {"token": token, "name": user["name"], "email": req.email}
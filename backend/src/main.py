from .loaders import load_contract
from .pipeline import index_docs, answer_question

from fastapi import FastAPI
from pydantic import BaseModel, EmailStr
from typing import List, Optional
from pymongo import MongoClient
from bson import ObjectId
from fastapi import HTTPException
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from langchain_core.documents import Document

from typing import List
import shutil
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

client = MongoClient(os.getenv("MONGO_URI"))
db = client["contract-analyser"]
users_collection = db["users"]

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)



class User(BaseModel):
    email: EmailStr
    password: str
    uploaded_files: Optional[List[str]] = []

class AskRequest(BaseModel):
    user_id: str
    pdf_id: str
    question: str


@app.get("/")
def read_root():
    return {"Hello": "World"}

    # MongoDB setup


@app.post("/register")
def register_user(user: User):
    if users_collection.find_one({"email": user.email}):
        raise HTTPException(status_code=400, detail="Email already registered")
    
    # Let MongoDB create ObjectId automatically
    user_dict = user.dict()
    result = users_collection.insert_one(user_dict)
    
    # MongoDB ObjectId
    created_user_id = str(result.inserted_id)
    
    return {"message": "User registered successfully", "userid": created_user_id}

class LoginRequest(BaseModel):
    email: str
    password: str



@app.post("/login")
def login_user(login_request: LoginRequest):
    user = users_collection.find_one({"email": login_request.email})
    
    if not user or user["password"] != login_request.password:
        raise HTTPException(status_code=401, detail="Invalid email or password")
    
    return {
        "message": "Login successful",
        "data": {
            "userid": str(user["_id"]),  # convert ObjectId to string
            "email": user["email"],
            "uploaded_files": user.get("uploaded_files", [])
        }
    }



@app.post("/upload-pdf/{user_id}")
async def upload_pdf(user_id: str, file: UploadFile = File(...)):
    pdf_path = os.path.join(UPLOAD_DIR, file.filename)
    try:
        # Save uploaded file temporarily
        with open(pdf_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Use filename (without extension) as pdf_id
        pdf_id = os.path.splitext(file.filename)[0]
        logger.info(f"Processing PDF for user_id: {user_id}, pdf_id: {pdf_id}")
        
        # Load & process PDF into Documents
        docs: List[Document] = load_contract(pdf_path)
        logger.info(f"Loaded {len(docs)} document chunks from PDF.")

        # Index the chunks with user_id + pdf_id
        index_docs(docs, user_id=user_id, pdf_id=pdf_id)

        # Update user's uploaded files in the database
        result = users_collection.update_one(
            {"_id": ObjectId(user_id)},
            {"$addToSet": {"uploaded_files": pdf_id}}
        )
        if result.matched_count == 0:
            raise HTTPException(status_code=404, detail="User not found")

        return JSONResponse(
            content={
                "message": "PDF uploaded, processed, and indexed successfully",
                "user_id": user_id,
                "pdf_id": pdf_id,
                "chunks_indexed": len(docs)
            },
            status_code=200,
        )
    except Exception as e:
        return JSONResponse(
            content={"error": str(e)},
            status_code=500,
        )
    finally:
        # Always try to delete the file at the end
        if os.path.exists(pdf_path):
            os.remove(pdf_path)

@app.post("/ask/")
def ask_question(request: AskRequest):
    answer = answer_question(request.question, request.user_id, request.pdf_id)
    return {"answer": answer}


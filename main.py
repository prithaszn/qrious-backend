from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from agent import graph
from langchain_core.messages import HumanMessage
from auth import router as auth_router
import base64
import httpx
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router, prefix="/auth")

sessions = {}

class ChatRequest(BaseModel):
    session_id: str
    message: str

@app.post("/chat")
async def chat(req: ChatRequest):
    history = sessions.get(req.session_id, [])
    history.append(HumanMessage(content=req.message))
    result = graph.invoke({"messages": history})
    history = result["messages"]
    sessions[req.session_id] = history
    return {"response": history[-1].content}

@app.post("/chat-with-image")
async def chat_with_image(
    session_id: str = Form(...),
    message: str = Form(...),
    image: UploadFile = File(...)
):
    image_bytes = await image.read()
    image_b64 = base64.standard_b64encode(image_bytes).decode("utf-8")

    content_type = image.content_type or "image/jpeg"
    if content_type not in ["image/jpeg", "image/png", "image/gif", "image/webp"]:
        return {"response": "⚠️ Unsupported image format. Please upload a JPG, PNG, GIF, or WebP image."}

    groq_api_key = os.getenv("GROQ_API_KEY")

    # Step 1 — Safety check
    safety_payload = {
        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{content_type};base64,{image_b64}"
                        }
                    },
                    {
                        "type": "text",
                        "text": (
                            "You are a content moderation system. "
                            "Analyze this image ONLY for safety. "
                            "Reply with exactly one word: SAFE or UNSAFE. "
                            "UNSAFE means: nudity, sexual content, graphic violence, gore, "
                            "hate symbols, or any obscene/disturbing content. "
                            "If in doubt, say SAFE."
                        )
                    }
                ]
            }
        ],
        "max_tokens": 10,
        "temperature": 0
    }

    async with httpx.AsyncClient(timeout=30) as client:
        safety_res = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {groq_api_key}",
                "Content-Type": "application/json"
            },
            json=safety_payload
        )
        safety_data = safety_res.json()

    safety_verdict = safety_data["choices"][0]["message"]["content"].strip().upper()

    if "UNSAFE" in safety_verdict:
        return {
            "response": (
                "🚫 Content Warning: This image contains obscene, explicit, or inappropriate content. "
                "Qrious cannot process or respond to such material. "
                "Please upload a safe, appropriate image."
            ),
            "warning": True
        }

    # Step 2 — Answer the user's question
    user_question = message.strip() or "Describe this image in detail."

    vision_payload = {
        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are Qrious, a helpful AI assistant. "
                    "Analyze the provided image carefully and answer the user's question accurately and helpfully. "
                    "Be detailed but concise. Format your response clearly."
                )
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{content_type};base64,{image_b64}"
                        }
                    },
                    {
                        "type": "text",
                        "text": user_question
                    }
                ]
            }
        ],
        "max_tokens": 1024,
        "temperature": 0.3
    }

    async with httpx.AsyncClient(timeout=60) as client:
        vision_res = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {groq_api_key}",
                "Content-Type": "application/json"
            },
            json=vision_payload
        )
        vision_data = vision_res.json()

    answer = vision_data["choices"][0]["message"]["content"]

    history = sessions.get(session_id, [])
    history.append(HumanMessage(content=f"[User uploaded an image and asked]: {user_question}"))
    sessions[session_id] = history

    return {"response": answer, "warning": False}

@app.post("/reset")
async def reset(req: ChatRequest):
    sessions[req.session_id] = []
    return {"message": "Session cleared"}

@app.get("/")
def root():
    return {"status": "Qrious backend running ✦"}
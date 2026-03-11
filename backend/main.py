"""
FastAPI application — WebSocket orchestrator for the AI Voice Agent pipeline.

Run with:
    cd backend
    uvicorn main:app --reload
"""
import json
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from core.config import settings
from core.guardrails import GuardrailsService
from services.llm import LLMService
from services.rag import RAGService

# ── Service singletons ───────────────────────────────────────────────────────
rag = RAGService()
llm = LLMService()
guardrails = GuardrailsService()

# ── Conversation memory store  (session_id → message list) ───────────────────
conversations: dict[str, list[dict]] = {}

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


# ── Lifespan: initialise RAG at startup ──────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    rag.initialize()
    yield


app = FastAPI(title="AI Voice Agent", lifespan=lifespan)

# ── Serve frontend static files ──────────────────────────────────────────────
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


# ── WebSocket pipeline ──────────────────────────────────────────────────────
@app.websocket("/ws")
async def ws_pipeline(websocket: WebSocket):
    await websocket.accept()
    session_id = str(uuid.uuid4())
    conversations[session_id] = []

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)

            if msg.get("type") != "user_message":
                continue

            user_text: str = msg.get("text", "").strip()
            latency: dict[str, float] = {}

            # ── 1. Guardrails ────────────────────────────────────────────
            t0 = time.perf_counter()
            safety = guardrails.check_input(user_text)
            latency["guardrails"] = round(time.perf_counter() - t0, 3)

            if not safety["safe"]:
                await websocket.send_json({
                    "type": "response_end",
                    "text": safety["message"],
                    "intent": "blocked",
                    "documents": [],
                    "confidence": 0,
                    "latency": latency,
                })
                continue

            # ── 2. Intent detection ──────────────────────────────────────
            t0 = time.perf_counter()
            intent = await llm.detect_intent(user_text)
            latency["intent_detection"] = round(time.perf_counter() - t0, 3)

            await websocket.send_json({"type": "intent", "intent": intent})

            # ── 3. RAG retrieval (conditional) ───────────────────────────
            documents: list[dict] = []
            confidence: float = 0.0
            knowledge_intents = {
                "general_question", "pricing_question",
                "refund_request", "technical_issue",
            }

            if intent in knowledge_intents:
                t0 = time.perf_counter()
                rag_result = rag.query(user_text)
                documents = rag_result["documents"]
                confidence = rag_result["confidence"]
                latency["vector_retrieval"] = round(time.perf_counter() - t0, 3)

                await websocket.send_json({
                    "type": "retrieval",
                    "documents": documents,
                    "confidence": confidence,
                })

            # ── 4. Escalation check ──────────────────────────────────────
            if (
                intent in knowledge_intents
                and guardrails.should_escalate(confidence, settings.CONFIDENCE_THRESHOLD)
            ):
                await websocket.send_json({
                    "type": "escalation",
                    "message": "Escalating to human support…",
                })
                esc_text = guardrails.ESCALATION_MESSAGE
                conversations[session_id].append({"role": "user", "content": user_text})
                conversations[session_id].append({"role": "assistant", "content": esc_text})
                await websocket.send_json({
                    "type": "response_end",
                    "text": esc_text,
                    "intent": intent,
                    "documents": documents,
                    "confidence": confidence,
                    "latency": latency,
                })
                continue

            # ── 5. Tool call check (account_help) ────────────────────────
            tool_result = None
            if intent == "account_help":
                t0 = time.perf_counter()
                tool_result = await llm.check_tool_call(user_text, conversations[session_id])
                latency["tool_call"] = round(time.perf_counter() - t0, 3)

                if tool_result:
                    await websocket.send_json({
                        "type": "tool_result",
                        "data": tool_result,
                    })

            # ── 6. Streaming LLM response ────────────────────────────────
            conversations[session_id].append({"role": "user", "content": user_text})

            context = "\n\n".join(d["content"] for d in documents) if documents else ""

            t0 = time.perf_counter()
            full_response = ""
            async for token in llm.generate_response(
                user_text,
                conversations[session_id][:-1],   # history without current turn
                context,
                intent,
                tool_result,
            ):
                full_response += token
                await websocket.send_json({"type": "response_chunk", "text": token})

            latency["llm_response"] = round(time.perf_counter() - t0, 3)

            conversations[session_id].append({"role": "assistant", "content": full_response})

            # Trim memory
            if len(conversations[session_id]) > settings.MAX_MEMORY_MESSAGES:
                conversations[session_id] = conversations[session_id][
                    -settings.MAX_MEMORY_MESSAGES:
                ]

            # ── 7. Final summary frame ───────────────────────────────────
            await websocket.send_json({
                "type": "response_end",
                "text": full_response,
                "intent": intent,
                "documents": documents,
                "confidence": confidence,
                "latency": latency,
            })

    except WebSocketDisconnect:
        conversations.pop(session_id, None)

"""FastAPI 服务：游戏攻略知识库问答（非流式 + WebSocket 流式 + 历史会话）。"""

import asyncio
import json
import os
import re
import time
import uuid
from typing import Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from base import Config, logger
from game_rag.core.catalog import get_games

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = FastAPI(title="游戏攻略知识库问答 API", description="基于 Milvus + BGE-M3 + BM25 + RRF + BGE-Reranker 的游戏攻略 RAG 系统")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_static_dir = os.path.join(BASE_DIR, "static")
os.makedirs(_static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=_static_dir), name="static")

_qa_system = None


def get_qa_system():
    global _qa_system
    if _qa_system is None:
        from game_rag.qa_system import IntegratedQASystem
        _qa_system = IntegratedQASystem()
    return _qa_system


GREETING_PATTERNS = [
    (r"^(你好|您好|hi|hello|嗨)", "你好！我是游戏攻略知识库客服助手，请先选择游戏和版本，然后告诉我你想查的攻略问题。"),
    (r"^(你是谁|你叫什么|你的名字|who are you)", "我是游戏攻略知识库客服助手，支持原神、崩坏：星穹铁道和黑神话：悟空的版本化攻略检索，并会标明引用来源。"),
    (r"^(在吗|在不在|有人吗)", "我在！请选择游戏与版本后直接提问。"),
]


def check_greeting(query: str) -> Optional[str]:
    for pattern, response in GREETING_PATTERNS:
        if re.match(pattern, query.strip(), re.IGNORECASE):
            return response
    return None


class QueryRequest(BaseModel):
    query: str
    game_id: str
    version: Optional[str] = None
    session_id: Optional[str] = None


@app.get("/")
async def read_root():
    return FileResponse(os.path.join(_static_dir, "index.html"))


@app.get("/health")
async def health_check():
    try:
        qa = await run_in_threadpool(get_qa_system)
        stats = qa.get_stats()
        return {"status": "healthy", "chunks": stats["chunks"], "faq_count": stats["faq_count"]}
    except Exception as e:
        return {"status": "degraded", "error": str(e)}


@app.post("/api/create_session")
async def create_session():
    return {"session_id": str(uuid.uuid4())}


@app.get("/api/games")
async def api_games():
    return {"games": get_games()}


@app.get("/api/sources")
async def api_sources():
    # 兼容 EduRAG 前端字段
    return {"sources": [g["game_id"] for g in get_games()], "games": get_games()}


@app.get("/api/stats")
async def api_stats():
    qa = await run_in_threadpool(get_qa_system)
    return qa.get_stats()


@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    try:
        qa = await run_in_threadpool(get_qa_system)
        return {"session_id": session_id, "history": qa.get_history(session_id)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取历史记录失败: {e}")


@app.delete("/api/history/{session_id}")
async def clear_history(session_id: str):
    qa = await run_in_threadpool(get_qa_system)
    ok = qa.clear_history(session_id)
    if not ok:
        raise HTTPException(status_code=500, detail="清除历史记录失败")
    return {"status": "success", "message": "历史记录已清除"}


@app.post("/api/query")
async def query(request: QueryRequest):
    start = time.time()
    session_id = request.session_id or str(uuid.uuid4())
    greeting = check_greeting(request.query)
    if greeting:
        return {
            "answer": greeting, "refused": False, "match_type": "chat", "sources": [],
            "verification": None, "game_id": request.game_id, "version": request.version,
            "session_id": session_id, "processing_time": round(time.time() - start, 3),
        }
    try:
        qa = await run_in_threadpool(get_qa_system)
        result = await run_in_threadpool(qa.query, request.query, request.game_id, request.version, session_id)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"查询失败: {e}")
        raise HTTPException(status_code=500, detail=f"查询失败: {e}")


@app.websocket("/api/stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            raw = await websocket.receive_text()
            data = json.loads(raw)
            query = (data.get("query") or "").strip()
            game_id = data.get("game_id")
            version = data.get("version")
            session_id = data.get("session_id") or str(uuid.uuid4())
            start = time.time()
            await websocket.send_json({"type": "start", "session_id": session_id})
            if not query:
                await websocket.send_json({"type": "error", "error": "问题不能为空"})
                continue
            greeting = check_greeting(query)
            if greeting:
                await websocket.send_json({"type": "token", "token": greeting, "session_id": session_id})
                await websocket.send_json({
                    "type": "end", "session_id": session_id, "is_complete": True,
                    "refused": False, "match_type": "chat", "sources": [], "verification": None,
                    "processing_time": round(time.time() - start, 3),
                })
                continue
            try:
                qa = get_qa_system()
                result = await run_in_threadpool(qa.query, query, game_id, version, session_id)
            except ValueError as e:
                await websocket.send_json({"type": "error", "error": str(e)})
                continue
            except Exception as e:
                logger.error(f"WebSocket 查询失败: {e}")
                await websocket.send_json({"type": "error", "error": str(e)})
                continue

            # 验证通过后才把答案分片推给前端，保证不输出未核验内容
            answer = result["answer"]
            step = 6
            for i in range(0, len(answer), step):
                await websocket.send_json({"type": "token", "token": answer[i:i + step], "session_id": session_id})
                await asyncio.sleep(0.01)
            await websocket.send_json({
                "type": "end",
                "session_id": session_id,
                "is_complete": True,
                "answer": answer,
                "refused": result.get("refused", False),
                "match_type": result.get("match_type", "rag"),
                "sources": result.get("sources", []),
                "verification": result.get("verification"),
                "refusal_reason": result.get("refusal_reason"),
                "game_id": result.get("game_id"),
                "version": result.get("version"),
                "processing_time": round(time.time() - start, 3),
            })
    except WebSocketDisconnect:
        logger.info("WebSocket 客户端断开")
    except Exception as e:
        logger.error(f"WebSocket 错误: {e}")
        try:
            await websocket.send_json({"type": "error", "error": str(e)})
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("rag_api:app", host="0.0.0.0", port=8000, reload=False)

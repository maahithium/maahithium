"""Local API; not an authenticated public upload or inference service."""
from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from retrieval import load_index
from generation import answer, select_local

@asynccontextmanager
async def lifespan(app):
    app.state.index=load_index(os.getenv("EI_MODEL_PATH"))
    port=os.getenv("EI_LOCAL_MODEL_PORT")
    app.state.selector=(lambda q,p: select_local(q,p,int(port))) if port else None
    try: yield
    finally: app.state.index.close()

app=FastAPI(title="Engineering Intelligence",lifespan=lifespan)
class Query(BaseModel):
    query: str = Field(min_length=1,max_length=500)
    mode: Literal["bm25","tfidf","hybrid","dense"]="hybrid"
    k: int = Field(default=3,ge=1,le=10,strict=True)

@app.get("/health")
def health(): return {"status":"ok","dense_enabled":bool(app.state.index.embed),"model_enabled":app.state.selector is not None}

@app.get("/",response_class=HTMLResponse)
def home(): return Path(__file__).with_name("index.html").read_text()

@app.post("/search")
def search(q:Query):
    try: return answer(app.state.index,q.query,q.mode,q.k,app.state.selector)
    except ValueError as e: raise HTTPException(400,str(e)) from None

"""HTTP API. Run: uv run python tasks.py serve  ->  http://127.0.0.1:8000/docs"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from recsys.data.split import Histories
from recsys.service import FeedbackStore, Recommender

K = Annotated[int, Query(ge=1, le=50)]


class Item(BaseModel):
    item_id: str
    title: str
    category: str
    price: float | None
    image: str | None
    score: float


class RecommendedItem(Item):
    reason: str
    reason_source: str
    sources: list[str]
    because_of: str | None


class Recommendations(BaseModel):
    model_version: str
    segment: Literal["warm", "cold", "new"]
    items: list[RecommendedItem]


class ItemList(BaseModel):
    model_version: str
    items: list[Item]


class Session(BaseModel):
    item_ids: list[str] = Field(max_length=100, description="Items clicked, oldest first")
    k: int = Field(10, ge=1, le=50)


class Feedback(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    item_id: str
    event: Literal["click", "purchase"]


class Health(BaseModel):
    status: str
    model_version: str
    items: int
    users: int
    semantic_search: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = os.environ.get("RECSYS_BUNDLE")
    app.state.rec = Recommender.load(Path(path) if path else None)
    app.state.feedback = FeedbackStore()
    yield


app = FastAPI(title="Hybrid recommender", version="1.0.0", lifespan=lifespan)


def recommender(request: Request) -> Recommender:
    return request.app.state.rec


def feedback_store(request: Request) -> FeedbackStore:
    return request.app.state.feedback


Rec = Annotated[Recommender, Depends(recommender)]


def recommendations(rec: Recommender, hist: Histories, items: list[dict[str, Any]]) -> Recommendations:
    return Recommendations.model_validate(
        {"model_version": rec.b.version, "segment": rec.segment(hist), "items": items}
    )


def item_list(rec: Recommender, items: list[dict[str, Any]]) -> ItemList:
    return ItemList.model_validate({"model_version": rec.b.version, "items": items})


@app.get("/health")
def health(rec: Rec) -> Health:
    return Health(
        status="ok",
        model_version=rec.b.version,
        items=len(rec.titles),
        users=len(rec.b.user_ids),
        semantic_search=rec.encoder is not None,
    )


@app.get("/recommend/{user_id}")
def recommend(user_id: str, rec: Rec, k: K = 10) -> Recommendations:
    """Unknown users are not an error: they get the new-user list."""
    hist = rec.user_history(user_id)
    return recommendations(rec, hist, rec.recommend(hist, k))


@app.post("/recommend/session")
def recommend_session(body: Session, rec: Rec) -> Recommendations:
    hist = rec.session_history(body.item_ids)
    return recommendations(rec, hist, rec.recommend(hist, body.k, verb="viewed"))


@app.get("/similar/{item_id}")
def similar(item_id: str, rec: Rec, k: K = 10) -> ItemList:
    if item_id not in rec.item_of:
        raise HTTPException(404, "unknown item")
    return item_list(rec, rec.similar(item_id, k))


@app.get("/search")
def search(
    rec: Rec,
    q: Annotated[str, Query(min_length=1, max_length=200)],
    k: K = 10,
    mode: Literal["vector", "bm25", "hybrid"] = "vector",
) -> ItemList:
    return item_list(rec, rec.search(q, k, mode))


@app.post("/feedback", status_code=201)
def feedback(body: Feedback, rec: Rec, store: Annotated[FeedbackStore, Depends(feedback_store)]) -> dict:
    if body.item_id not in rec.item_of:
        raise HTTPException(404, "unknown item")
    return {"stored": store.add(body.user_id, body.item_id, body.event, rec.b.version)}

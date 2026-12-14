import asyncio
import os
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException

from coordinator.schemas import (
    HealthResponse,
    InsertRequest,
    InsertResponse,
    SearchHit,
    SearchRequest,
    SearchResponse
)
from vectordb import BruteForceIndex, Metric

def create_app(dim: int = 128, metric: Metric = Metric.L2) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.dim = dim
        app.state.metric_name = "L2" if metric == Metric.L2 else "COSINE"
        app.state.index = BruteForceIndex(dim, metric)
        yield
        app.state.index = None

    app = FastAPI(title="VectorDB Single-Node API", lifespan=lifespan)
    
    @app.get("/health", response_model=HealthResponse)
    async def health():
        return HealthResponse(
            status="ok",
            dim=app.state.dim,
            metric=app.state.metric_name,
            total_vectors=len(app.state.index),
        )

    @app.post("/insert", response_model=InsertResponse)
    async def insert(req: InsertRequest):
        vec = np.asarray(req.vector, dtype=np.float32)

        try:
            await asyncio.to_thread(app.state.index.insert, req.id, vec)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return InsertResponse(
            status="inserted",
            id=req.id,
            total_vectors=len(app.state.index)
        )

    @app.post("/search", response_model=SearchResponse)
    async def search(req: SearchRequest):
        query = np.asarray(req.vector, dtype=np.float32)

        try:
            raw_results = await asyncio.to_thread(app.state.index.search, query, req.k)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        hits = [SearchHit(id=r.id, distance=r.distance) for r in raw_results]
        return SearchResponse(results=hits)

    return app

_default_dim = int(os.getenv("VECTOR_DIM", "4"))
_default_metric = Metric.COSINE if os.getenv("VECTOR_METRIC", "L2").upper() == "COSINE" else Metric.L2
app = create_app(dim=_default_dim, metric=_default_metric)
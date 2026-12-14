import asyncio
import httpx
import pytest

from coordinator.app import create_app
from vectordb import Metric


@pytest.mark.asyncio
async def test_health_insert_and_search():
    app = create_app(dim=3, metric=Metric.L2)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Check initial health
            res = await client.get("/health")
            assert res.status_code == 200
            assert res.json() == {
                "status": "ok",
                "dim": 3,
                "metric": "L2",
                "total_vectors": 0,
            }

            # 2. Insert 3 vectors
            vectors = [
                (10, [1.0, 0.0, 0.0]),
                (20, [0.0, 1.0, 0.0]),
                (30, [1.0, 0.1, 0.0]),
            ]
            for vec_id, vec in vectors:
                r = await client.post("/insert", json={"id": vec_id, "vector": vec})
                assert r.status_code == 200
                assert r.json()["id"] == vec_id

            # 3. Search near [1.0, 0.0, 0.0] -> expect ID 10 first, then ID 30
            search_res = await client.post(
                "/search", json={"vector": [1.0, 0.0, 0.0], "k": 2}
            )
            assert search_res.status_code == 200
            hits = search_res.json()["results"]

            assert len(hits) == 2
            assert hits[0]["id"] == 10
            assert hits[0]["distance"] == pytest.approx(0.0, abs=1e-5)
            assert hits[1]["id"] == 30


@pytest.mark.asyncio
async def test_validation_and_error_handling():
    app = create_app(dim=3, metric=Metric.L2)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Wrong vector dimension -> C++ throws ValueError -> HTTP 400
            r = await client.post("/insert", json={"id": 1, "vector": [1.0, 2.0]})
            assert r.status_code == 400

            # Valid insert, then duplicate ID -> HTTP 400
            await client.post("/insert", json={"id": 1, "vector": [1.0, 2.0, 3.0]})
            dup = await client.post("/insert", json={"id": 1, "vector": [1.0, 2.0, 3.0]})
            assert dup.status_code == 400

            # Invalid k=0 -> caught by Pydantic -> HTTP 422
            bad_k = await client.post("/search", json={"vector": [1.0, 2.0, 3.0], "k": 0})
            assert bad_k.status_code == 422


@pytest.mark.asyncio
async def test_concurrent_searches():
    app = create_app(dim=3, metric=Metric.L2)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            await client.post("/insert", json={"id": 1, "vector": [1.0, 0.0, 0.0]})
            await client.post("/insert", json={"id": 2, "vector": [0.0, 1.0, 0.0]})

            # Fire 10 searches concurrently
            tasks = [
                client.post("/search", json={"vector": [1.0, 0.0, 0.0], "k": 1})
                for _ in range(10)
            ]
            responses = await asyncio.gather(*tasks)

            for r in responses:
                assert r.status_code == 200
                assert r.json()["results"][0]["id"] == 1
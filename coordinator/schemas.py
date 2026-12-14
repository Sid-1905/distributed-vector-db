from pydantic import BaseModel, Field

class InsertRequest(BaseModel):
    id: int = Field(..., ge=0, description="Unique vector ID")
    vector: list[float] = Field(..., min_length=1, description="Vector values")

class InsertResponse(BaseModel):
    status: str
    id: int
    total_vectors: int

class SearchRequest(BaseModel):
    vector: list[float] = Field(..., min_length=1, description="Query vector")
    k: int = Field(default=5, ge=1, description="Number of nearest neighbours")

class SearchHit(BaseModel):
    id: int
    distance: float

class SearchResponse(BaseModel):
    results: list[SearchHit]

class HealthResponse(BaseModel):
    status: str
    dim: int
    metric: str
    total_vectors: int


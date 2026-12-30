from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from src.recommendation.hybrid_recommender_v2 import (
    recommend,
    product_lookup
)

app = FastAPI(
    title="E-Commerce Product Recommendation API",
    description="Hybrid recommendation engine using Collaborative Filtering and Content-Based Filtering.",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


@app.get("/")
def home():
    return {
        "project": "E-Commerce Product Recommendation Engine",
        "version": "V2",
        "status": "running",
        "documentation": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "total_products": len(product_lookup)
    }


@app.get("/products")
def get_products(
    limit: int = Query(default=20, ge=1, le=100)
):
    results = []

    for item_id, metadata in list(product_lookup.items())[:limit]:
        results.append({
            "item_id": item_id,
            "title": metadata.get("title", ""),
            "category": metadata.get("category", ""),
            "brand": metadata.get("brand", ""),
            "price": float(metadata.get("price", 0))
        })

    return {
        "total_returned": len(results),
        "products": results
    }


@app.get("/products/{item_id}")
def get_product(item_id: str):

    metadata = product_lookup.get(item_id)

    if metadata is None:
        raise HTTPException(
            status_code=404,
            detail="Product not found"
        )

    return {
        "item_id": item_id,
        **metadata
    }


@app.get("/recommendations/{item_id}")
def get_recommendations(
    item_id: str,
    top_n: int = Query(default=10, ge=1, le=50)
):

    if item_id not in product_lookup:
        raise HTTPException(
            status_code=404,
            detail="Product not found"
        )

    results = recommend(
        item_id=item_id,
        top_n=top_n
    )

    return {
        "input_product": item_id,
        "recommendation_count": len(results),
        "recommendations": results
    }


@app.get("/recommendations/{item_id}/cold-start")
def cold_start_recommendations(
    item_id: str,
    top_n: int = Query(default=10, ge=1, le=50)
):

    if item_id not in product_lookup:
        raise HTTPException(
            status_code=404,
            detail="Product not found"
        )

    results = recommend(
        item_id=item_id,
        top_n=top_n
    )

    return {
        "input_product": item_id,
        "recommendation_type": "Cold-Start Content-Based Fallback",
        "recommendation_count": len(results),
        "recommendations": results
    }
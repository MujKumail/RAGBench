"""Collects every route module under the /api prefix."""

from fastapi import APIRouter

from app.api import datasets, documents, evaluation, experiments, health, rag, retrieval, workflow

api_router = APIRouter(prefix="/api")
api_router.include_router(health.router)
api_router.include_router(documents.router)
api_router.include_router(retrieval.router)
api_router.include_router(rag.router)
api_router.include_router(datasets.router)
api_router.include_router(evaluation.router)
api_router.include_router(experiments.router)
api_router.include_router(workflow.router)

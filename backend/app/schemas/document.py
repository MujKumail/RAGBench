from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.ingestion.chunker import MAX_CHUNK_SIZE, MIN_CHUNK_SIZE
from app.models import Chunk


class ChunkSetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    strategy: str
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    created_at: datetime


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    file_size_bytes: int
    page_count: int
    empty_page_count: int
    created_at: datetime
    chunk_sets: list[ChunkSetOut]


class PageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    page_number: int
    char_count: int
    is_empty: bool
    text: str


class ChunkOut(BaseModel):
    chunk_id: str
    document_id: int
    page_number: int
    chunk_index: int
    start_char: int
    end_char: int
    content: str
    metadata: dict[str, Any]

    @classmethod
    def from_model(cls, chunk: Chunk) -> "ChunkOut":
        return cls(
            chunk_id=chunk.chunk_key,
            document_id=chunk.document_id,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
            start_char=chunk.start_char,
            end_char=chunk.end_char,
            content=chunk.content,
            metadata=chunk.metadata_json,
        )


class ChunkListOut(BaseModel):
    chunk_set: ChunkSetOut
    total: int
    limit: int
    offset: int
    items: list[ChunkOut]


class ChunkSetCreate(BaseModel):
    chunk_size: int = Field(ge=MIN_CHUNK_SIZE, le=MAX_CHUNK_SIZE)
    chunk_overlap: int = Field(ge=0)

    @model_validator(mode="after")
    def overlap_smaller_than_size(self) -> "ChunkSetCreate":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

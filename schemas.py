"""Stage 3: the shapes of the data."""
from typing import Literal, Optional

from pydantic import BaseModel, Field

ItemType = Literal["decisions", "rules", "warnings", "changes"]


class Item(BaseModel):
    title: str = Field(description="Short name")
    summary: str = Field(description="One or two sentences, only from the file")
    tags: list[str] = Field(description="Topic words in English, e.g. ui, rtl, db, auth")
    severity: Optional[Literal["low", "medium", "high"]] = Field(None, description="Only for warnings")
    start_line: int = Field(description="First line number of the item")
    end_line: int = Field(description="Last line number of the item")


class Extraction(BaseModel):
    decisions: list[Item] = Field(default_factory=list, description="Technical or design decisions")
    rules: list[Item] = Field(default_factory=list, description="Rules and guidelines")
    warnings: list[Item] = Field(default_factory=list, description="Sensitive parts, do-not-touch")
    changes: list[Item] = Field(default_factory=list, description="Changes made, e.g. to DB fields")


class StructuredQuery(BaseModel):
    """What to pull out of the JSON file."""

    types: list[ItemType] = Field(description="Which item types to return")
    tool: Optional[Literal["kiro", "cursor"]] = Field(None, description="Only if the question names a tool")
    keywords: list[str] = Field(default_factory=list, description="Topic words; empty for 'all'")
    since: Optional[str] = Field(None, description="YYYY-MM-DD, only if the question limits the time")
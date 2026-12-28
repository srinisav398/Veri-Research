"""
schemas.py - Core Pydantic Models for Multi-Agent Research System
Includes ConfigDict(extra="allow") and backward-compatible property getters.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, ConfigDict

class SectionOutline(BaseModel):
    model_config = ConfigDict(extra="allow")
    title: str = Field(..., description="Title of the research section")
    description: str = Field(..., description="Focus area and analytical scope")
    search_queries: List[str] = Field(default_factory=list, description="Targeted literature queries")

class ResearchOutline(BaseModel):
    model_config = ConfigDict(extra="allow")
    topic: str = Field(..., description="Main research topic")
    sections: List[SectionOutline] = Field(..., description="Ordered list of section plans")

class SectionDraft(BaseModel):
    model_config = ConfigDict(extra="allow")
    section_title: str = Field(..., description="Title of the draft section")
    raw_markdown: str = Field(..., description="Synthesized initial draft text")
    sub_queries_used: List[str] = Field(default_factory=list, description="Queries used during retrieval")

    @property
    def title(self) -> str:
        return self.section_title

    @property
    def content(self) -> str:
        return self.raw_markdown

class AtomicClaim(BaseModel):
    model_config = ConfigDict(extra="allow")
    claim_id: str = Field(..., description="Unique claim identifier")
    claim_text: str = Field(..., description="Isolated factual proposition")
    original_sentence: str = Field(..., description="Source sentence in draft")

class ClaimVerification(BaseModel):
    model_config = ConfigDict(extra="allow")
    claim_id: str
    claim_text: str
    status: str = Field(..., description="SUPPORTED, REFUTED, or UNGROUNDED")
    confidence: float = Field(..., ge=0.0, le=1.0)
    evidence: str = Field(..., description="Extracted literature evidence text")
    source_title: str = Field(..., description="Authoritative reference source citation")
    reasoning: str = Field(..., description="NLI entailment/contradiction justification")

class VerifiedSection(BaseModel):
    model_config = ConfigDict(extra="allow")
    section_title: str
    verified_markdown: str
    raw_markdown: str
    claim_verifications: List[ClaimVerification] = Field(default_factory=list)
    was_edited: bool = Field(default=False)
    edit_summary: Optional[str] = Field(default="")

    @property
    def title(self) -> str:
        return self.section_title

    @property
    def content(self) -> str:
        return self.verified_markdown

class ResearchReport(BaseModel):
    model_config = ConfigDict(extra="allow")
    topic: str
    title: str
    sections: List[VerifiedSection]
    total_claims: int = 0
    supported_claims: int = 0
    refuted_claims: int = 0
    hallucination_rate: float = 0.0
    sources_cited: List[str] = Field(default_factory=list)
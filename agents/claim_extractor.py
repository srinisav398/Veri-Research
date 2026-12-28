"""
agents/claim_extractor.py - Atomic Claim Decomposition Agent
Breaks synthesized text into discrete, testable factual propositions.
"""

import re
from typing import List
from schemas import AtomicClaim

class ClaimExtractorAgent:
    def __init__(self):
        self.role = "Lead Claim Extraction Specialist"

    def extract_claims(self, text: str) -> List[AtomicClaim]:
        claims = []
        raw_sentences = re.split(r"(?<=[.!?])\s+", text)
        idx = 1

        for sentence in raw_sentences:
            s = sentence.strip()
            if not (25 <= len(s) <= 240):
                continue
            if s.startswith(("•", "Where:", "Key ", "Practical ", "Mathematical ", "Rearranged ")):
                continue
            if "=" in s and len(s) < 45:
                continue

            claims.append(
                AtomicClaim(
                    claim_id=f"claim_{idx}",
                    claim_text=s,
                    original_sentence=s
                )
            )
            idx += 1
            if len(claims) >= 5:
                break

        return claims

    def extract_atomic_claims(self, text: str) -> List[AtomicClaim]:
        return self.extract_claims(text)
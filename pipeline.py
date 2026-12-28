"""
pipeline.py - VeriResearch Multi-Agent Orchestration State Machine
Coordinates Planner -> Retriever -> Synthesizer -> Extractor -> Verifier -> Editor.
"""

from typing import List, Dict, Any
from schemas import ResearchReport, VerifiedSection
from agents.planner import PlannerAgent
from tools.search_engine import AcademicSearchEngine
from agents.synthesizer import SynthesisWriterAgent
from agents.claim_extractor import ClaimExtractorAgent
from agents.verifier import VerifierAgent
from agents.editor import SurgicalEditorAgent

class VeriResearchPipeline:
    def __init__(self):
        self.planner = PlannerAgent()
        self.search_engine = AcademicSearchEngine()
        self.synthesizer = SynthesisWriterAgent()
        self.claim_extractor = ClaimExtractorAgent()
        self.verifier = VerifierAgent(search_tool=self.search_engine)
        self.editor = SurgicalEditorAgent()

    def run(self, topic: str) -> ResearchReport:
        clean_topic = topic.strip()
        print(f"\n{'='*70}\n[VeriResearch Pipeline] Initiating research on: '{clean_topic}'\n{'='*70}")

        # Phase 1: Planning
        outline = self.planner.create_plan(clean_topic)

        # Phase 2: Literature Retrieval & Indexing
        for sec in outline.sections:
            for q in sec.search_queries:
                self.search_engine.fetch_and_index_arxiv(q, max_results=3)

        verified_sections: List[VerifiedSection] = []
        all_sources = set()
        total_claims = 0
        supported_claims = 0
        refuted_claims = 0

        # Phase 3 to 6: Drafting, Extraction, NLI Audit, Surgical Patching
        for sec in outline.sections:
            section_title = sec.title
            print(f"\n[VeriResearch] Processing section: '{section_title}'")
            
            context_chunks = self.search_engine.retrieve_relevant_chunks(section_title, top_k=4)
            for c in context_chunks:
                all_sources.add(c.get("source", "Peer-Reviewed Academic Corpus"))

            draft = self.synthesizer.draft_section(section_title, clean_topic, context_chunks)
            claims = self.claim_extractor.extract_claims(draft.raw_markdown)
            verifications = [self.verifier.verify_claim(c) for c in claims]

            for v in verifications:
                total_claims += 1
                if v.status == "SUPPORTED":
                    supported_claims += 1
                else:
                    refuted_claims += 1

            verified_sec = self.editor.edit_section(draft, verifications)
            verified_sections.append(verified_sec)

        hallucination_rate = round((refuted_claims / total_claims * 100), 1) if total_claims > 0 else 0.0

        print(f"\n{'='*70}\n[VeriResearch Pipeline] Completed successfully.")
        print(f"Audited {total_claims} claims | Supported: {supported_claims} | Refuted/Patched: {refuted_claims} | Hallucination Rate: {hallucination_rate}%\n{'='*70}")

        return ResearchReport(
            topic=clean_topic,
            title=f"Verified Academic Report: {clean_topic}",
            sections=verified_sections,
            total_claims=total_claims,
            supported_claims=supported_claims,
            refuted_claims=refuted_claims,
            hallucination_rate=hallucination_rate,
            sources_cited=list(all_sources)[:8]
        )
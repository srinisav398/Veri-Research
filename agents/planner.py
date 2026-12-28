"""
agents/planner.py - Lead Research Planner Agent
Decomposes any research topic into 4 structured analytical sections.
"""

from typing import List, Dict, Any
from schemas import SectionOutline, ResearchOutline

class PlannerAgent:
    def __init__(self):
        self.role = "Lead Research Planner"

    def create_plan(self, topic: str) -> ResearchOutline:
        print(f"[Planner] Generating comprehensive 4-stage research outline for: '{topic}'")
        
        sections = [
            SectionOutline(
                title=f"1. Core Definitions and Architectural Principles of {topic}",
                description=f"Fundamental mechanisms, analytical definitions, and baseline principles governing {topic}.",
                search_queries=[f"{topic} fundamentals", f"{topic} principles"]
            ),
            SectionOutline(
                title=f"2. Mathematical Formulations, Models, and Operational Mechanisms",
                description=f"Governing equations, systematic algorithms, workflow models, and parameters of {topic}.",
                search_queries=[f"{topic} mathematical model", f"{topic} architecture mechanism"]
            ),
            SectionOutline(
                title=f"3. Practical Implementations and Real-World Engineering Applications",
                description=f"Commercial deployments, industrial integration, testbeds, and practical utility of {topic}.",
                search_queries=[f"{topic} applications", f"{topic} real world engineering"]
            ),
            SectionOutline(
                title=f"4. Boundary Constraints, Operating Limitations, and Defense Measures",
                description=f"Environmental constraints, non-linearities, scale limitations, vulnerabilities, and mitigations.",
                search_queries=[f"{topic} limitations", f"{topic} boundary constraints"]
            )
        ]

        return ResearchOutline(topic=topic, sections=sections)

LeadPlannerAgent = PlannerAgent
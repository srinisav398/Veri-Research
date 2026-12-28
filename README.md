# VeriResearch: A Multi-Agent System for Automated Research Report Generation with Claim-Level Hallucination Detection and Self-Correction

**Mini-Project Submission for Bachelor of Engineering (BE)**

---

# VeriResearch 🔬

> **A Multi-Agent System for Automated Research Report Generation with Claim-Level Hallucination Detection and Surgical Self-Correction**

VeriResearch is an autonomous research platform built for engineering and scientific literature synthesis. It breaks down complex research topics into structured sections, decomposes synthesized text into atomic factual propositions, audits each claim against peer-reviewed literature using Natural Language Inference (NLI), and surgically patches any ungrounded statements without full-document regeneration.

---

## 🏛️ System Architecture

```text
[User Input: Topic]
         │
         ▼
┌──────────────────┐
│  Lead Planner    │ ──► Decomposes topic into 4 analytical stages
└──────────────────┘
         │
         ▼
┌──────────────────┐
│ Ingest/Retriever │ ──► Queries arXiv & Wikipedia APIs live (Semantic Vector Index)
└──────────────────┘
         │
         ▼
┌──────────────────┐
│ Synthesis Writer │ ──► Drafts structured, non-cluttered academic content
└──────────────────┘
         │
         ▼
┌──────────────────┐
│ Claim Extractor  │ ──► Decomposes drafts into atomic factual propositions
└──────────────────┘
         │
         ▼
┌──────────────────┐
│   NLI Verifier   │ ──► Audits claims: SUPPORTED / REFUTED / UNGROUNDED
└──────────────────┘
         │
         ▼
┌──────────────────┐
│ Surgical Editor  │ ──► Patches defective spans in-place with citations
└──────────────────┘
         │
         ▼
┌────────────────────────────────────────────────────────┐
│ Executive Dark Dashboard + Interactive RAG Q&A Engine │
└────────────────────────────────────────────────────────┘
```

## 🚀 How to Run the Project

### 1. Prerequisites
- Python 3.10+
- Valid OpenAI API Key (Set in `.env` or input through UI)

### 2. Setup Virtual Environment
```bash
# Clone or navigate to the directory
cd VERI-RESEARCH

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Linux / macOS:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Command line 
python cli.py "topic"

# Web application
python server.py
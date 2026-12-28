"""
config.py - VeriResearch Application Configuration
Configured for offline DEMO_MODE with automatic literature fallback.
"""

import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
DEMO_MODE = True  # Fully functional offline; relies on deterministic vector search & NLI reasoning
EMBEDDING_DIM = 384
DEFAULT_TOP_K = 4
MAX_SEARCH_RESULTS = 5
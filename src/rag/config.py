"""Central configuration: paths, model names, tunables.

Everything can be overridden from the environment (or a `.env` file in the
project root), so nothing here needs editing for normal use.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
# The Voyage SDK reads VOYAGE_API_KEY; accept the common misspelling too.
if not os.environ.get("VOYAGE_API_KEY") and os.environ.get("VOYAGER_API_KEY"):
    os.environ["VOYAGE_API_KEY"] = os.environ["VOYAGER_API_KEY"]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # --- paths -------------------------------------------------------------
    data_dir: Path = field(default_factory=lambda: Path(_env("RAG_DATA_DIR", str(PROJECT_ROOT / "data"))))
    pdf_dir: Path = field(default_factory=lambda: Path(_env("RAG_PDF_DIR", str(Path(_env("RAG_DATA_DIR", str(PROJECT_ROOT / "data"))) / "pdfs"))))

    @property
    def index_dir(self) -> Path:
        """Machine-readable artifacts: chunks, BM25, vectors, graph."""
        return self.data_dir / "index"

    @property
    def library_dir(self) -> Path:
        """Human/agent-readable markdown tree the structure tools explore."""
        return self.data_dir / "library"

    @property
    def traces_dir(self) -> Path:
        return self.data_dir / "traces"

    # --- models --------------------------------------------------------------
    llm_provider: str = _env("RAG_LLM_PROVIDER", "bedrock")
    bedrock_model: str = _env("RAG_BEDROCK_MODEL", "amazon.nova-micro-v1:0")
    bedrock_region: str = _env("AWS_REGION", _env("AWS_DEFAULT_REGION", "us-east-1"))
    max_output_tokens: int = int(_env("RAG_MAX_OUTPUT_TOKENS", "2048"))
    claude_model: str = _env("RAG_CLAUDE_MODEL", "claude-sonnet-5-5")
    effort: str = _env("RAG_EFFORT", "medium")  # low | medium | high | xhigh | max
    max_agent_iterations: int = int(_env("RAG_MAX_ITERATIONS", "16"))
    # From-scratch web search (DuckDuckGo results + our own page reader). The UI
    # can switch it off per question; this is the default.
    web_search: bool = _env("RAG_WEB_SEARCH", "1").lower() not in ("0", "false", "no", "off")
    web_fetch_pages: int = int(_env("RAG_WEB_FETCH_PAGES", "3"))  # result pages read per search

    # --- research mode (choreographed subagents, see rag/research/) -----------
    research_max_rounds: int = int(_env("RAG_RESEARCH_MAX_ROUNDS", "2"))  # critique rounds
    research_budget_usd: float = float(_env("RAG_RESEARCH_BUDGET_USD", "0.40"))  # hard stop per question
    research_min_score: int = int(_env("RAG_RESEARCH_MIN_SCORE", "7"))  # every rubric score must reach this
    research_concurrency: int = int(_env("RAG_RESEARCH_CONCURRENCY", "3"))  # subagents running at once
    research_worker_model: str = _env("RAG_RESEARCH_WORKER_MODEL", _env("RAG_BEDROCK_MODEL", "amazon.nova-micro-v1:0")
                                      if _env("RAG_LLM_PROVIDER", "bedrock") == "bedrock"
                                      else _env("RAG_CLAUDE_MODEL", "claude-sonnet-5-5"))
    research_worker_effort: str = _env("RAG_RESEARCH_WORKER_EFFORT", "low")
    research_critic_effort: str = _env("RAG_RESEARCH_CRITIC_EFFORT", "medium")

    voyage_model: str = _env("RAG_VOYAGE_MODEL", "voyage-4")
    embedding_dim: int = int(_env("RAG_EMBED_DIM", "1024"))
    embed_batch_size: int = int(_env("RAG_EMBED_BATCH", "128"))  # chunks per request
    embed_concurrency: int = int(_env("RAG_EMBED_CONCURRENCY", "6"))  # requests in flight

    # --- chunking ------------------------------------------------------------
    chunk_target_words: int = int(_env("RAG_CHUNK_WORDS", "320"))
    chunk_max_words: int = int(_env("RAG_CHUNK_MAX_WORDS", "420"))
    chunk_overlap_words: int = int(_env("RAG_CHUNK_OVERLAP", "60"))

    # --- public deployment ----------------------------------------------------
    # Public mode isolates browser conversations and protects administration.
    # It is off by default for the local single-user experience.
    public_mode: bool = _env("RAG_PUBLIC_MODE", "0").lower() not in ("0", "false", "no", "off")
    admin_token: str = _env("RAG_ADMIN_TOKEN", "")
    trust_proxy: bool = _env("RAG_TRUST_PROXY", "0").lower() in ("1", "true", "yes", "on")
    chat_requests_per_minute: int = int(_env("RAG_CHAT_PER_MINUTE", "6"))
    chat_requests_per_day: int = int(_env("RAG_CHAT_PER_DAY", "60"))
    research_requests_per_day: int = int(_env("RAG_RESEARCH_PER_DAY", "3"))
    max_concurrent_chats: int = int(_env("RAG_MAX_CONCURRENT_CHATS", "2"))
    # Accounts (public mode): anyone who signs in may ask, within a budget of
    # RAG_USER_DAILY_TOKENS LLM tokens per UTC day (input + output + cache, every
    # agent; chat and research share it). A question that starts under budget
    # always finishes. 0 = unlimited. On Nova Micro a chat question uses ~7k
    # tokens and a research question ~100k.
    user_daily_tokens: int = int(_env("RAG_USER_DAILY_TOKENS", "200000"))
    # Signed-in accounts may add their own PDFs. They are private: only that
    # account's questions search them, on top of the shared library.
    user_book_max_mb: int = int(_env("RAG_USER_BOOK_MAX_MB", "20"))  # per PDF
    user_library_max_mb: int = int(_env("RAG_USER_LIBRARY_MAX_MB", "200"))  # all of one account's PDFs
    user_books_max: int = int(_env("RAG_USER_BOOKS_MAX", "10"))  # books per account
    # Text in all of one account's books, in tokens (~4 characters each): bounds the
    # memory its index takes and what embedding it costs. A typical book is ~150k.
    user_library_max_tokens: int = int(_env("RAG_USER_LIBRARY_MAX_TOKENS", "2000000"))
    user_uploads_per_day: int = int(_env("RAG_USER_UPLOADS_PER_DAY", "10"))  # 0 = unlimited
    user_overlay_cache: int = int(_env("RAG_USER_OVERLAY_CACHE", "4"))  # accounts' indexes kept in memory
    allow_signup: bool = _env("RAG_ALLOW_SIGNUP", "1").lower() not in ("0", "false", "no", "off")
    session_days: int = int(_env("RAG_SESSION_DAYS", "30"))
    login_attempts: int = int(_env("RAG_LOGIN_ATTEMPTS", "10"))  # failed logins per IP per 15 minutes
    register_attempts_per_day: int = int(_env("RAG_REGISTER_PER_DAY", "10"))
    # "Sign in with Google" (OAuth web client from Google Cloud Console). Off
    # unless both are set.
    google_client_id: str = _env("RAG_GOOGLE_CLIENT_ID", "")
    google_client_secret: str = _env("RAG_GOOGLE_CLIENT_SECRET", "")

    @property
    def google_signin(self) -> bool:
        return bool(self.google_client_id and self.google_client_secret)

    @property
    def model(self) -> str:
        return self.bedrock_model if self.llm_provider == "bedrock" else self.claude_model


settings = Settings()

# Claude list prices, $ per million tokens. Used only for the cost readout.
PRICES = {
    # Nova Micro, on-demand in us-east-1, USD per million tokens. Estimates;
    # check AWS pricing for the deployment region and current rates.
    "amazon.nova-micro-v1:0": {"input": 0.035, "output": 0.14, "cache_read": 0.00875, "cache_write": 0.035},
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.50},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125},
}

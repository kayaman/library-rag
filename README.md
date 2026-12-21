# Library RAG

Agentic RAG over a folder of PDFs (here, 25 O'Reilly software-architecture books), with a chat UI that shows **every step**: Claude's reasoning, each tool call, what each search returned (scores, ranks, graph), exactly what the model read, tokens, cache hits and cost.

The agent has four families of search and chooses among them per question:

| Family | Tools | How it works | Good for |
|---|---|---|---|
| **Keyword** | `keyword_search` | BM25 written from scratch over an inverted index; `"quoted phrases"` filter | names, acronyms, exact terms |
| **Vector** | `semantic_search` | Voyage embeddings, a numpy matrix, and cosine similarity (no vector DB) | paraphrase, concepts |
| **Hybrid** | `hybrid_search` | BM25 and vector rankings fused with Reciprocal Rank Fusion | a safe default |
| **Graph** | `explore_concept`, `find_connection` | concept graph built from the books' back-of-book indexes | "which books cover X", "how does X relate to Y" |
| **Structure** | `list_dir`, `read_file`, `grep` | the library rendered as a markdown folder tree | reading around a hit, chapter/outline questions |
| **Web** | `web_search`, `fetch_url` | DuckDuckGo result URLs, then our own page reader: HTML → text, passages ranked with BM25 | recent facts, things the books don't cover |

## Quick start

```bash
cp .env.example .env            # set VOYAGE_API_KEY for embeddings; Bedrock uses AWS credentials
uv sync
uv run rag ingest               # PDFs in data/pdfs -> library, chunks, graph, vectors
uv run rag serve                # http://127.0.0.1:8000
uv run rag ask "What is a saga?"   # the same agent in the terminal, every step printed
uv run pytest                   # unit tests for the from-scratch pieces
```

`uv run rag ingest --no-embed` runs every local step in about 5 seconds and makes no API calls. Keyword, graph and structure search then work; vector search turns on once embeddings exist.

**Voyage rate limits:** a Voyage account without a payment method is limited to 3 requests/min and 10K tokens/min, so embedding the ~4M-token corpus would take hours. After you add a payment method the limits lift within minutes, and the 200M free tokens still apply, so this corpus costs nothing. Embedding is resumable: progress is cached per chunk in `data/index/embedding_cache/`, and re-running `ingest` picks up where it stopped.

## Public deployment on AWS

The included `Dockerfile`, `compose.yaml`, `Caddyfile`, and `deploy/cloudformation.yaml` run one low-cost host: Caddy terminates HTTPS and proxies only to the application container. Chat and research use Amazon Nova Micro on Bedrock by default; uploads use the durable SQLite-backed ingestion queue.

1. Create a small EC2 instance in the desired region with an encrypted EBS volume. Attach a least-privilege IAM role allowing only the configured Bedrock model inference actions and, preferably, access through SSM Session Manager rather than inbound SSH.
2. Point `rag.ai-assisted.dev` in Route 53 to the instance's public IP/Elastic IP. Open only TCP 80 and 443 publicly; do not publish the application port.
3. On the host, copy `.env.production.example` to `.env.production`, set a long random `RAG_ADMIN_TOKEN`, the certificate email, AWS region, and optional Voyage key.
4. Start it:

   ```bash
   docker compose up --build -d
   docker compose logs -f caddy app
   ```

5. Open the site, choose **Add a book…**, and enter the administrator token when prompted. In public mode only signed-in accounts may ask questions: visitors create an account on the **Sign in** screen (or continue with Google) and can ask straight away, with no approval step. Each account gets a budget of `RAG_USER_DAILY_TOKENS` (default 200,000) LLM tokens per UTC day, counting input, output and cache tokens of every agent, with chat and research sharing it; on Nova Micro a chat answer uses about 7k tokens and a research question about 100k. A question that starts under budget always finishes, and the next one is refused until midnight UTC; `0` means unlimited, and the administrator is exempt. The administrator can disable, delete or reset the password of any account under **Settings → Users** (no email is sent). Browsing the library and reading cited passages stays open without an account, and conversations belong to the account. Accounts can also add books of their own, which stay private (see [Your own books](#your-own-books)); uploads to the shared library, traces, and the shared library's PDFs require administrator access.
6. Optional, **Sign in with Google**: in Google Cloud Console create an OAuth client of type *Web application* (the consent screen needs only the `openid`, `email` and `profile` scopes, which need no Google verification). Add the authorized redirect URI `https://rag.ai-assisted.dev/api/auth/google/callback` (and `http://localhost:8000/api/auth/google/callback` for local testing), then set `RAG_GOOGLE_CLIENT_ID` and `RAG_GOOGLE_CLIENT_SECRET` in `.env.production` and restart. A **Continue with Google** button then appears on the Sign in screen. New Google accounts can ask straight away, like any other sign-up (and are refused while `RAG_ALLOW_SIGNUP=0`). A Google account whose verified email matches an existing password account signs into that account; because sign-up never verified that email, its password is switched off and its sessions are revoked (an administrator's **Reset password** turns password sign-in back on).
7. Back up the host's `data/` directory and Caddy volumes. `data/` contains the PDFs, generated library generations, embedding cache, jobs, conversations, accounts (`auth.db`), and logs.

For a stronger public edge, put the host behind CloudFront/WAF in the security group and restrict the origin accordingly. The application-level administrator and rate-limit controls remain necessary behind any proxy.

## How it fits together

```
PDFs ──► extract.py ──► Book (paragraphs, outline→chapters/sections, page offset)
           │
           ├─► library.py ─► data/library/<book>/<part>/<NN-chapter>.md   ← structure tools
           ├─► chunking.py ─► data/index/chunks.jsonl                      ← BM25 (built at startup)
           │                    └─► embed.py ─► embeddings.npy             ← vector search
           └─► index_terms.py ─► graph_build.py ─► graph.json              ← graph tools

question ─► Agent loop (agent/loop.py) ⇄ Claude (streaming, adaptive thinking, tool use)
                │  hooks at every step
                ▼
        CallbackManager ─► StreamingCallback (SSE → browser) · ConsoleCallback (terminal)
                           TraceRecorder (data/traces/*.jsonl) · UsageTracker ($, cache)
                           CitationCollector (sources list) · ResultLimitGuard (interceptor)
```

### Ingestion details

- **Extraction** (`ingest/extract.py`): PyMuPDF text blocks become paragraphs. Line-break hyphens are rejoined, and running headers and footers are removed when they repeat at page edges. The PDF outline gives parts, chapters and sections, and each paragraph is assigned to the section whose heading precedes it on the page. Broken chapter bookmarks (Head First has several) are repaired using the running heads. The printed→PDF page offset is detected so back-of-book index entries can be mapped onto PDF pages.
- **Chunking** (`ingest/chunking.py`): paragraphs are the atoms. Chunks target ~320 words, never cross a chapter, break at section boundaries, and carry ~60 words of sentence-aligned overlap. Each embedded chunk gets a contextual header (`Book > Chapter > Section`) prepended.
- **Graph** (`ingest/index_terms.py`, `graph_build.py`): each book's index is parsed using line indentation (term > sub-term, page lists, see/see also). Terms are merged across books, and acronyms become aliases. Edges come from three sources: **sub-topic** (the index hierarchy), **see-also** (the indexer's cross-references), and **co-occurrence** (two concepts indexed to the same sections, scored `shared / sqrt(n_a·n_b)`). This yields about 6.2k concepts and 30k edges with no LLM extraction pass.

### The callback pattern

`agent/loop.py` contains only control flow. It calls hooks (`on_llm_start`, `on_thinking_delta`, `on_tool_call`, `on_tool_result`, `on_run_end`, …) on every registered callback. Each feature is a separate callback:

- **Observe:** `StreamingCallback` pushes each event to the browser, `ConsoleCallback` prints to the terminal, `TraceRecorder` writes a JSONL file per run.
- **Extend:** `UsageTracker` and `CitationCollector` attach results to `RunResult.extras`. The UI shows them, but the loop never knew they existed.
- **Intercept:** `before_tool` can rewrite or veto a call. `ResultLimitGuard` clamps `k` and `num_lines`.

To add a feature such as a budget cap, a tool-call allowlist or a metrics exporter, write a callback and add it in `agent/runner.py::default_callbacks`.

### Claude API usage

- Model `claude-sonnet-5-5` (set `RAG_CLAUDE_MODEL=claude-opus-5-5` for the hardest questions) with adaptive thinking (`display: "summarized"`, which the UI shows as reasoning) and `effort` selectable in the UI (default `medium`).
- Streaming, with `eager_input_streaming` on every tool. Inputs are validated against each tool's schema before running (`tools.validate_input`).
- Server-side refusal fallback is on (`fallbacks: "default"`). If one happens, the UI shows a "Fallback" step.
- Automatic prompt caching: the system prompt and tools are byte-stable, so every call after the first reads them from cache (visible as "cached N" per call).
- Parallel tool calls run concurrently, and all results return in a single message.
- After `RAG_MAX_ITERATIONS` LLM calls, a mid-conversation system message tells Claude to answer with what it has (`tool_choice: none`).

A typical question costs about $0.10–0.30 at medium effort.

## Adding a book

Click **Add a book…** in the sidebar, or drop a PDF anywhere on the page. A card in the chat shows each ingestion step live as the server works:

1. **Upload**, with a progress bar.
2. **Check the PDF**: it must open, have no password and have a text layer, and not already be in the library.
3. **Extract text and structure**, page by page, then show the outline it found.
4. **Parse the back-of-book index.**
5. **Write chapter files.**
6. **Split into chunks**, with a sample.
7. **Rebuild the concept graph**, showing concepts and edges before and after, and what the book adds.
8. **Embed new chunks**, batch by batch.
9. **Reload the search indexes.** The book is searchable without a restart, and **Ask about this book** starts a question.

Uploads are streamed to managed storage and placed on a durable SQLite-backed queue, so ingestion survives page reloads and server restarts; failed jobs can be retried from the UI. Each rebuild is written to a new library generation and published atomically, leaving the previous searchable library intact if a build fails. Each book's extraction is cached under `data/index/books/`, so adding a book extracts only that PDF, and only its chunks are sent to Voyage. Reloading the page mid-run picks the progress back up (`GET /api/jobs`, `GET /api/jobs/<id>/events`). From the terminal, put the PDF in `data/pdfs/` and run `uv run rag ingest`.

## Your own books

In public mode every signed-in account can add PDFs of its own: **Add your book…** in the sidebar, **Library → Your books**, or drop a PDF on the page. Those books are private: only that account's questions search them, alongside the shared library, and no one else can see their titles, passages, or jobs (another account gets a 404, and the administrator sees only the shared library's jobs). The owner can open their own PDFs from a citation.

* **Limits:** `RAG_USER_BOOK_MAX_MB` (default 20) per PDF; per account, `RAG_USER_BOOKS_MAX` (default 10) books, `RAG_USER_LIBRARY_MAX_MB` (default 200) of PDFs and `RAG_USER_LIBRARY_MAX_TOKENS` (default 2,000,000) tokens of text; and `RAG_USER_UPLOADS_PER_DAY` (default 10). The browser checks size, book count, storage and the daily cap before sending anything, and the server checks them again inside the queue's write transaction. Text is measured when the PDF is checked, at about 4 characters a token (a typical book is about 150k), so a book that doesn't fit is refused before extraction and embedding; only searchable books count toward it. The token limit bounds what memory an account's index takes and what its embeddings cost. Uploads don't count toward the daily LLM token budget.
* **Duplicates:** a PDF that is already in the shared library, or already among the account's own books, is refused. Uploads are never compared across accounts.
* **How it is built:** each account's books get their own index under `data/users/<id>/` (PDFs, generations, extraction and embedding caches), built by the same pipeline from that account's PDFs only. At question time `rag.search.layered` layers it over the shared index. Keyword hits merge by BM25 score, vector hits by cosine, the concept graphs and library trees side by side, and the account's slugs start with `my_`. Another account's index is never loaded into yours, so isolation doesn't depend on a filter.
* **Removing:** **Remove** rebuilds the account's index without the book, deletes its PDF and cached text, and frees its space. Deleting the account deletes the whole folder. Up to `RAG_USER_OVERLAY_CACHE` (default 4) accounts' indexes are kept in memory.

## Web search (from scratch)

`web_search` gets result URLs from DuckDuckGo's plain-HTML results page (no API key), then does the rest itself (`src/rag/search/websearch.py`): fetches the top pages in parallel, extracts readable text from the HTML with the standard-library parser (dropping navigation, scripts and footers), packs paragraphs into passages and ranks them against the query with the same BM25 as the library. `fetch_url` reads one page the same way.

- The library comes first: the prompt tells Claude to use the web only when the books fall short, and to cite web pages as links.
- Web text is marked as untrusted, so Claude treats it as information, not instructions.
- Only public http(s) addresses are fetched; private, loopback and link-local addresses are refused, including after redirects. Pages are capped at 2 MB and 10 s.
- Fetched pages are cached for a day in `data/web_cache/`.
- If DuckDuckGo rate-limits, the tool reports an error; it never tries to get around the block.
- Toggle it per question with **Web** next to Effort, or disable it by default with `RAG_WEB_SEARCH=0`.

## MCP server

The same ten search tools the chat agent uses are also served over MCP (streamable HTTP), so any MCP client can search the library: Claude Code, Claude Desktop, or your own agent.

```bash
uv run rag mcp                              # http://localhost:8765/mcp, every tool
uv run rag mcp --only keyword,hybrid,graph  # only some families: keyword vector hybrid graph structure web
claude mcp add --transport http library http://localhost:8765/mcp
```

- **Same tools.** The schemas, input validation and result text are the agent's own (`agent/tools.py`). Each result also carries its citations as structured `sources`. All tools are marked read-only; `web_search` and `fetch_url` are marked open-world.
- **Stateless JSON.** Each call is a single POST with a JSON response. There are no sessions or streams. `GET /health` reports the loaded index.
- **Stays current.** When a book is added from the chat UI, the next MCP call notices the new `manifest.json` and reloads the indexes.
- **Local by default.** It binds to 127.0.0.1 with DNS-rebinding protection. The tools return the books' text, so binding elsewhere (`--host 0.0.0.0`) requires a bearer token: set `RAG_MCP_TOKEN` (or pass `--token`), then add `--header "Authorization: Bearer $RAG_MCP_TOKEN"` to `claude mcp add`.
- **API keys.** Vector and hybrid search embed the query with Voyage, so they need `VOYAGE_API_KEY`. The other tools are fully local. Web search follows `RAG_WEB_SEARCH`.

### External MCP servers (Settings)

The **Settings** screen (administrator only) manages *outbound* MCP connections: add a server by name, URL, transport (streamable HTTP or SSE) and optional bearer token, then **Test** it — the app connects, initializes, and lists its tools with latency and any error verbatim. Configurations live in `data/mcp-servers.json` (mode 0600; tokens are stored server-side and never sent back to the browser).

A server that is **enabled and has passed a test** contributes its tools to the chat agent, namespaced as `<server>_<tool>` (family `MCP`); each call opens a short-lived session to that server. Cards show the last test outcome and cached tools, and support edit (blank token keeps the saved one), enable/disable, and delete. In research mode the librarian also gets an O’Reilly catalog-search tool when one is configured: the planner adds a sub-question for titles on the subject, the writer carries them into a “Titles to explore” section, and the critic does not penalize that section for lacking book citations. The composer’s **O’Reilly titles** toggle gates all of this (chat and research).

## Research mode

With **Research** ticked next to the message box (it is on by default, like **Web** and **O’Reilly titles**; untick it for a quick chat answer), or with `uv run rag research "question"` in the terminal, a team of subagents works on the question until a critic judges the answer good enough:

| Agent | Does | Tools |
|---|---|---|
| Planner | splits the question into 2–4 standalone sub-questions and assigns each to a specialist; turns the critic's gaps into the next round | none (structured output) |
| Librarian | finds and reads the passages that answer a sub-question | hybrid, keyword, semantic search, read_file |
| Cartographer | maps which books cover a concept, how ideas connect, how books are organised | explore_concept, find_connection, list_dir, grep, read_file |
| Web scout | checks the web for what the books can't know (only when Web is on) | web_search, fetch_url |
| Writer | turns all findings into the answer, and redrafts from the critic's review | none |
| Critic | spot-checks the key citations against the books and scores the draft on coverage, grounding, accuracy and specificity | keyword_search, read_file (structured output) |

- **Choreography, not orchestration.** Agents never call each other: each reacts to events on a bus (`research/bus.py`) and publishes its own (`plan.proposed`, `subquestion.opened`, `findings.reported`, `draft.ready`, `review.completed`, `budget.exhausted`, `research.finished`). Every event records the event that caused it.
- **Good enough, in code.** The critic gives scores; the verdict is computed: accept when every score is at least `RAG_RESEARCH_MIN_SCORE` (default 7). Otherwise the planner opens the critic's follow-up questions as a new round, unless the shared ledger says the round limit (`RAG_RESEARCH_MAX_ROUNDS`, default 2) or budget (`RAG_RESEARCH_BUDGET_USD`, default $0.40) is reached. The budget is also enforced mid-run by an interceptor callback that vetoes further tool calls.
- **Every step is debuggable.** Each subagent runs on the same agent loop as the chat, with its own scoped callbacks, so its panel shows the same steps, tool cards, Request/Response panels and timeline as a normal answer. The research card adds the plan with live status, a swimlane chart of the choreography (agent activity bars, bus events and their causal links), the full event log with raw JSON, each round's review with score bars, cost by agent, and a timeline across agents. The whole run is one trace in `/traces`, filterable by agent, and the terminal command prints every bus event and tool call.
- Subagents run on `RAG_RESEARCH_WORKER_MODEL` (default: the chat model) at `RAG_RESEARCH_WORKER_EFFORT=low`, the critic at `RAG_RESEARCH_CRITIC_EFFORT=medium`, at most `RAG_RESEARCH_CONCURRENCY=3` at a time. A typical question costs $0.20–0.40 and takes about a minute. Follow-up questions in normal chat see the research answer.

## Saved conversations

Conversations are stored in `data/rag.db` (SQLite) after every answer. They survive server restarts: the sidebar lists them, the page reopens the last one, and you can keep asking follow-ups (the full Claude message history is saved exactly as the API returned it). Hover a conversation and click **×** twice to delete it.

## Debugging

- **Debug toggle** (top bar). Each Claude call gets **Request** (parameters, system prompt and tool schemas on the first call, then only the messages added since the previous call) and **Response** panels (request id, message id, time to first token, stop details, raw usage, raw content blocks). Each tool card gets a **Lifecycle** tab: when the model started writing the call, validation, interceptor changes, execution, result size, and the traceback on failure, plus the input as the model sent it next to the input the tool ran with. A **timeline** waterfall at the end of each answer shows where the time went.
- **Trace browser** at `/traces`: every run in `data/traces/*.jsonl`, filterable, with each event expandable to raw JSON. Runs link directly as `/traces#<run-id>`.
- **Server logs**: one line per step in the terminal and in `data/logs/rag.log` (rotated, 5 × 5 MB). `RAG_LOG_LEVEL=debug uv run rag serve` adds the full request and response payloads.

## Layout

```
src/rag/
  config.py            settings (env / .env)
  text.py              cleaning, tokenizer, slugs
  ingest/              extract · library · chunking · index_terms · graph_build · embed · pipeline
  search/              corpus · keyword (BM25) · vector · hybrid (RRF) · graph · structure
  agent/               tools · callbacks · loop · prompts · runner
  research/            bus (events + ledger) · agents · prompts · session
  server.py            FastAPI: /api/chat (SSE), /api/info, /api/conversations, /api/books, /pdf/<slug>
  mcp_server.py        the search tools as an MCP server (streamable HTTP)
  web/                 index.html · styles.css · app.js (no build step; marked + DOMPurify vendored)
data/                  pdfs/ · library/ · index/ · traces/   (gitignored)
tests/test_core.py
```

Citations like `[Building Microservices, p. 212]` in answers become links that open the PDF at that page. Each finished answer has **Export → Markdown / PDF** buttons: the file contains the question, the answer with its citations, the sources grouped by book with pages, and the searches that produced it (`GET /api/conversations/<id>/runs/<n>/export?format=md|pdf`). Clicking a node in a graph result fills in a follow-up question about it.

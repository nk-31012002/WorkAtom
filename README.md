# WorkAtom

**WorkAtom** (Atomic Orchestrator) is a code intelligence and multi-agent decomposition tool for Python, JavaScript and TypeScript repositories (`.py`, `.js`, `.jsx`, `.ts`, `.tsx`). It parses and maps a repository locally, uses LLMs hosted on Groq to summarize its architecture, and breaks a chosen function into plain-English **Atomic Work Units** with a color-coded Mermaid.js flowchart.

> **Your code leaves your machine.** Crawling, parsing and graph building run locally. The LLM steps send file names, symbol names, dependencies and the selected function's source to Groq. Content-based secret detection only catches PEM private keys, not hardcoded API keys or passwords.

---

## Quick Start

Requires Python 3.11+ and a Groq API key.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

export GROQ_API_KEY="your-key"   # PowerShell: $env:GROQ_API_KEY="your-key"
python cli_orchestrator.py /path/to/repo
```

| Option | Default | Meaning |
| --- | --- | --- |
| `path` | `.` | Repository to analyze |
| `--max-tokens` | `120000` | Token ceiling for one run |
| `--map-tokens` | `2048` | Size of the repository map (not currently sent to the LLM) |

The CLI prints an architecture overview and a numbered file list, then asks for a file and a function to decompose.

Tests need `pytest`, which is not in `requirements.txt`:

```bash
pip install pytest
pytest test_validation.py
```

`tiktoken` downloads its encoding files on first use, so the first run needs network access.

---

## How It Works

1. **Crawl.** Applies built-in rules plus `.gitignore`, `.ignore` and `.atomicignore`. Skips unsupported, empty, binary, generated, minified and oversized (`> 512 KB`) files, and files containing PEM private keys.
2. **Analyze.** Tree-sitter extracts declarations, imports and references, including from files with partial syntax errors. Imports are resolved into a NetworkX dependency graph. A file with no resolved imports is linked by matching unique symbol names.
3. **Cluster and summarize.** Louvain community detection groups files into modules. Module summaries are reduced bottom-up into one system overview.
4. **Decompose.** A LangGraph workflow runs Decomposer → local validator → Critic → targeted repair, with at most 2 repair rounds.
5. **Render.** In the CLI, only an `APPROVED` decomposition is drawn as a Mermaid chart.

### Validation

The local validator checks that steps are numbered `1..N`, descriptions are not too short, impact links only point forward, and explanations pass a few pattern checks for raw code syntax. The states are `PENDING`, `VALIDATING`, `REJECTED`, `RETRYING`, `APPROVED`, `RETRY_EXHAUSTED` and `FAILED`.

### Models, limits and caching

- Models are `openai/gpt-oss-120b`, with `openai/gpt-oss-20b` as fallback.
- Each is limited locally to 30 requests and 8,000 tokens per minute. Token counts are `tiktoken`-based estimates.
- `LLMGateway` and `RetryManager` own all retries, with backoff and jitter.
- LLM responses are cached for 24 hours. Module summaries and approved decompositions are stored with SQLite and `diskcache`.
- The end-of-run report covers tokens, retries and LLM cache hits. Decomposer, Critic and Repair usage appears under `general`.

---

## Known Limitations

- **Hidden directories:** a path-handling bug stops the built-in rules for `.git/` and `.next/` from matching. Add other build folders to your ignore files, and check the crawl before analyzing sensitive repositories.
- **Cache invalidation:** a change invalidates the file and its direct importers only, not indirect ones.
- **Renamed files:** the cached entry is reused on the first run after a rename, then lost.
- **Large requests:** a request estimated above 8,000 tokens waits indefinitely.
- **Long functions:** only the first two chunks are decomposed.
- **Repair:** it can rewrite existing steps but cannot add missing ones.
- **File summaries:** the per-file "Core Responsibility" line is a placeholder.
- **Standalone `parser_mvp.py`:** running it directly skips validation and can cache and chart unverified output.
- **Generated files:** `_pb2.py` files are caught by their header comment, not by filename.

---

## Repository Structure

```text
WorkAtom/
├── cli_orchestrator.py       # Interactive CLI and run summary
├── repo_crawler.py           # Directory scanner
├── ignore_manager.py         # Layered ignore rules
├── file_filter.py            # Binary, generated, minified and private-key filter
├── .atomicignore             # Custom ignore rules
├── symbol_extractor.py       # Tree-sitter extraction
├── static_analyzer.py        # Import resolution and static analysis
├── dependency_graph.py       # NetworkX graph and PageRank
├── repo_map_engine.py        # PageRank-ranked repository map
├── code_chunker.py           # AST-aware splitting of large code
├── cache_manager.py          # SQLite and DiskCache persistence
├── incremental_indexer.py    # Change detection and invalidation
├── module_clusterer.py       # Louvain module clustering
├── hierarchical_reducer.py   # Bottom-up architecture summaries
├── async_map_reduce.py       # Repository analysis coordinator
├── token_budget.py           # Token estimates and budgets
├── rate_limiter.py           # Per-minute request and token limits
├── retry_manager.py          # Error classification and backoff
├── llm_gateway.py            # Groq and Instructor gateway
├── token_monitor.py          # Run token ledger and telemetry
├── usage_tracker.py          # Usage report
├── parser_mvp.py             # Function slicing and Mermaid rendering
├── orchestrator_graph.py     # LangGraph decomposition workflow
├── local_validator.py        # Structural and DAG checks
├── targeted_repair.py        # Step-level repair
├── validation_state.py       # Validation lifecycle states
├── failure_handler.py        # Terminal failure handling
├── test_validation.py        # Validation regression tests
├── target_code.py            # Sample target module
└── requirements.txt          # Dependencies
```

---

## License

Copyright (c) 2026 Nagendra Kumar. All rights reserved.
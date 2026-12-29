# Shandu

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776ab?style=flat-square)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-4b5563?style=flat-square)](LICENSE)
[![Pydantic AI](https://img.shields.io/badge/built%20on-Pydantic%20AI-e520e9?style=flat-square)](https://pydantic.dev/docs/ai/)

Local deep research agent for the terminal and browser. Give it a question and it breaks it into sub-questions, searches the web and scholarly indexes in parallel, reads full pages and PDFs, scores source credibility, writes a report sized to the evidence, and audits every cited sentence against the underlying text.

Runs on your machine, built on [Pydantic AI](https://pydantic.dev/docs/ai/), with any model it supports: OpenAI, Anthropic, Google, DeepSeek, Mistral, Groq, OpenRouter, local Ollama models, and more.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/report-dark.png">
  <img alt="A finished report in the Shandu web GUI" src="assets/report.png">
</picture>

## Example reports

Unedited reports from Shandu 4 on DeepSeek Flash (non-thinking mode), with citation audit counts from each run:

| Report | Depth | Sources | Citation audit | Cost |
|---|---|---|---|---|
| [Speculative decoding: draft models, Medusa, and EAGLE](examples/speculative-decoding-llms.md) | `deep` | 36 | 112 supported, 19 partial, 1 removed | $1.22 |
| [HTTP/3 over QUIC vs HTTP/2 over TCP](examples/http3-quic-latency.md) | `standard` | 25 | 101 supported, 20 partial, 0 removed | $0.55 |
| [SELECT and SOUL semaglutide cardiovascular trials](examples/glp1-cardiovascular-outcomes.md) | `standard` | 12 | 78 supported, 6 partial, 0 removed | $0.41 |

## Install and quick start

Requires Python 3.12 or newer.

```bash
pipx install shandu
```

`pip install shandu` works as well. For the latest code from GitHub:

```bash
pipx install "git+https://github.com/jolovicdev/shandu.git@main"
```

The default model is `deepseek:deepseek-flash`. Grab a key from [platform.deepseek.com](https://platform.deepseek.com) and export it:

```bash
export DEEPSEEK_API_KEY=your-key
```

Run a question from the terminal or open the web GUI:

```bash
shandu run "How does HTTP/3 over QUIC compare to HTTP/2 over TCP?"
shandu gui
```

To use another model, name it as `provider:model` (`anthropic:claude-sonnet-5-6`, `openai:gpt-5.6-luna`, `openrouter:deepseek/deepseek-v4-flash`, `ollama:qwen3`) in `SHANDU_MODEL` and export that provider's key (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`). `shandu configure` saves a model and its key to `~/.shandu/config.json`, and `shandu info` shows what is in use. Bedrock, Cohere, Hugging Face, and xAI need their SDK installed beside Shandu, for example `pipx inject shandu "pydantic-ai-slim[bedrock]"`.

## Why it works this way

Most research tools either dump raw search snippets into one prompt or force every question into the same 3,000-word corporate template. Shandu splits planning, retrieval, verification, writing, and auditing into explicit stages backed by deterministic Python checks (full diagrams in [`ARCH.md`](ARCH.md)):

1. **Research brief**: the lead agent turns your question (plus any `--clarify` answers and site/date filters) into 3 to 8 concrete sub-questions and picks a deliverable shape.
2. **Parallel research**: subagents work the open sub-questions in parallel across web search and, when papers apply, arXiv, OpenAlex, and PubMed. Pages and PDFs are read whole rather than from search snippets.
3. **Quote and credibility checks**: every page is classified (peer-reviewed, official, journalism, vendor, blog, etc.) and scored. Claims must include verbatim quotes; any quote not found on the page is dropped in code.
4. **Coverage-driven loop**: code scores each sub-question by how many independent credible sites support it. The loop stops once coverage is strong, an iteration adds no new findings or credible sources, or the budget runs out.
5. **Dynamic reports**: under the default `--detail-level auto`, the outline and length follow the question and the evidence (under 300 words per cited source, floor 400). A narrow factual query stays short instead of getting padded with filler sections; a dense technical or clinical survey expands with comparison tables and caveats.
6. **Post-write citation audit**: an auditor checks every cited sentence, bullet, and table row against the actual evidence behind each `[n]` marker and strips citations the source does not support, marking a claim left without one "(unverified)".

## Web GUI

```bash
shandu gui
```

Open `http://127.0.0.1:7860`, type a question, and click **Research**. The page then shows one thing at a time.

While a run works, you follow a checklist of what your question breaks down into. A circle turns while its part is being researched, fills by half when one credible site answers it, and is checked off when a second, independent one does. Writing the report and checking its citations come last.

![A run in progress: the question and the checklist of its parts](assets/main.png)

When it is done, only the report is left, with its contents beside it. Each `[n]` names its source on hover and jumps to its reference. **Details**, under the report, holds the cost, how well each part is settled, the subagents, and the log.

**Stop** ends a run and keeps every finished round of research; **Continue this run** picks it up from there, right away or later from **Recent questions**, where a run you left is marked "Not finished". **Options**, under the question, sets the depth, researcher, report length, budget, sites, and dates for one run. **Settings** holds the model, its key, and the defaults. The page follows your system's light or dark theme, or `?__theme=dark` in the address.

![The options of a run and the settings panel](assets/options-settings.png)

To share a temporary public link, protect it with a password so strangers cannot spend your API key:

```bash
shandu gui --share --auth user:pass
```

## Terminal UI and CLI

In a terminal, a run shows the same checklist, redrawn in place with what is being read, the cost so far, and the time. When it ends, the report prints (or goes to `--output`), followed by how well each part is settled, the citation checks, the cost, and the sources. Written to a file or a pipe, the output is one line per event instead.

![A run in the terminal with its checklist](assets/cli.png)

`Ctrl+C` stops a run and keeps its progress for `shandu resume`. A short tricolor animation opens a run; `SHANDU_NO_INTRO=1` turns it off.

### Run options

| Option | What it does |
|---|---|
| `--depth quick\|standard\|deep\|max` | Research depth preset (table below). Explicit budget flags override it. |
| `--researcher pipeline\|agentic` | How each subagent gathers evidence. |
| `--detail-level auto\|concise\|standard\|high` | Report length. `auto` (default) fits the evidence; the others cap at roughly 1,200, 2,200, or 3,600 words. |
| `--depth-policy adaptive\|fixed` | `adaptive` (default) stops early once coverage is strong or stalls; `fixed` lets the lead agent decide when to stop. Either way the loop also stops after an iteration that finds no evidence. |
| `--include-domain`, `--exclude-domain` | Restrict to or skip specific sites (repeatable). |
| `--since YYYY-MM-DD` | Skip pages dated before this day. |
| `--max-cost USD` | Stop starting new iterations once spend reaches this cap, then write the report. |
| `--clarify` | Answer up to three clarifying questions before planning. |
| `--no-audit` | Skip post-write citation verification. |
| `--output PATH` | Write the markdown report to a file instead of printing it. |
| `--json-output` | Emit the full result payload as clean JSON. |
| `--verbose` | Print every event with its raw metrics above the checklist. |

`shandu run --help` lists every flag, including individual budget overrides (`--max-iterations`, `--parallelism`, `--max-results-per-query`, `--max-pages-per-task`).

| Depth | Iterations | Parallel subagents | Pages per task | Results per query | Searches per task |
|---|---|---|---|---|---|
| `quick` | 1 | 2 | 3 | 6 | 3 |
| `standard` (default) | 2 | 3 | 6 | 8 | 6 |
| `deep` | 3 | 4 | 6 | 8 | 8 |
| `max` | 4 | 6 | 8 | 10 | 10 |

### Pipeline vs agentic researcher

- **`pipeline` (default)**: runs planned queries, ranks candidates with a model call, scrapes and extracts the best pages in one pass (replacing blocked or out-of-date pages for up to two rounds). Faster and cheaper.
- **`agentic`**: runs each task as a tool loop (`web_search`, `search_papers`, `read_page`) that refines queries from what it finds and follows outbound links from secondary articles to primary papers or filings. Slower and pricier, better when primary sources sit behind secondary coverage.

### Stored runs and quick answers

| Command | What it does |
|---|---|
| `shandu list` | List stored runs, newest first, with status and cost. |
| `shandu show <run_id>` | Print a stored run's summary and report. |
| `shandu report <run_id>` | Rewrite a report from stored evidence with no new searches (`--detail-level`, `--model`, `--no-audit`). |
| `shandu resume <run_id>` | Continue a stopped or failed run after its last completed iteration. |
| `shandu inspect <run_id>` | Show run status, timestamps, event count, evidence, and source counts. |
| `shandu aisearch "question"` | One search, a few pages, and a short answer with citations. |
| `shandu delete <run_id>...` | Delete stored runs and their reports (`--all` for every run). |

![Stored runs and a run's summary in the terminal](assets/cli-runs.png)

## Source credibility and citation auditing

Every scraped page goes through layered extraction (`trafilatura`, `readability-lxml`, `BeautifulSoup`) plus parsers for PDF, DOCX, XLSX, CSV, and plain text, with SSRF checks, per-domain rate limits, and detection for paywalls, captchas, and empty JS shells.

Before writing, Shandu filters low-credibility pages out of the reference list and merges duplicate copies of the same work (HTML + PDF, DOI + publisher page, arXiv abstract + full text, or identical long titles across hosts) while keeping distinct DOIs and arXiv IDs separate. After writing, an auditor checks every cited sentence, bullet, and table row against the actual extracted text and verified quotes behind each marker, and removes the markers their source does not support.

![Inline citation markers and linked References section](assets/citations.png)

## Python API

```python
from shandu import ResearchRequest, ShanduEngine

engine = ShanduEngine.from_config()
try:
    result = engine.run_sync(
        ResearchRequest(
            query="How do solid-state batteries compare with lithium-ion?",
            depth="deep",
        )
    )
    print(result.report_markdown)
finally:
    engine.close()
```

Async callers can `await engine.run(request)` or stream `RunEvent` updates via `async for event in engine.stream(request): ...`, then `await engine.aclose()`.

## Configuration

Settings can come from environment variables, a local `.env` file, or `~/.shandu/config.json` (environment variables take precedence).

| Variable | Purpose |
|---|---|
| `SHANDU_MODEL` | Default model for all roles (`deepseek:deepseek-flash`). |
| `SHANDU_MODEL_PLANNER`, `_RESEARCHER`, `_EXTRACTOR`, `_SYNTHESIZER`, `_WRITER`, `_AUDITOR` | Override a single role. Extraction makes most of the calls, so pairing a cheap extractor with a stronger writer cuts cost fast. |
| `SHANDU_API_KEY` | A key for the default model's provider, used when the provider's own variable is unset. |
| `OPENAI_BASE_URL`, `OLLAMA_BASE_URL`, ... | The address of a private or self-hosted server, as `PROVIDER_BASE_URL`. The `PROVIDER_API_BASE` names from Shandu 4 work too. An OpenAI-compatible server is `openai:model` with its address in `OPENAI_BASE_URL`; it is called over Chat Completions, or over the Responses API as `openai-responses:model`. |
| `SHANDU_TEMPERATURE`, `SHANDU_MAX_TOKENS` | Sampling temperature (default `0.2`) and output cap (default `32768`). |
| `SHANDU_STORAGE_DIR` | Where runs are stored (default `~/.shandu/storage`). |
| `SHANDU_SEARCH_BACKEND` | `ddgs` (default), or an API backend: `tavily` (`TAVILY_API_KEY`), `brave` (`BRAVE_API_KEY`), `exa` (`EXA_API_KEY`), or `searxng` (`SEARXNG_URL` with JSON enabled). Falls back to `ddgs` if unset. |
| `OPENALEX_API_KEY`, `NCBI_API_KEY` | Optional keys to raise OpenAlex and PubMed rate limits during scholarly search. |
| `SHANDU_PROXY` | Optional HTTP/HTTPS proxy for page fetches. |
| `SHANDU_NO_INTRO` | Set to `1` to disable the terminal flag animation. |

## Development

```bash
uv sync --dev
uv run pytest -q
uv run ruff check .
uv run mypy --ignore-missing-imports shandu
```

Architecture notes live in [`ARCH.md`](ARCH.md) and [`shandu/README.md`](shandu/README.md). MIT licensed.

# Shandu 5.0 Architecture

This document describes how Shandu 5.0 executes a research run end to end.

## 1) System Topology

```mermaid
flowchart TD
    user[CLI, GUI, Python API] --> engine[Engine]
    engine --> orch[Orchestrator]
    orch --> lead[Lead agent]
    orch --> pipeline[Pipeline researcher]
    orch --> agentic[Agentic researcher]
    orch --> audit[Citation auditor]
    orch --> store[(Run store)]

    lead --> runtime[Model runtime]
    pipeline --> runtime
    agentic --> runtime
    audit --> runtime
    runtime --> models[Pydantic AI models, one per role]

    pipeline --> sources[Web search, paper search, scraper]
    agentic --> sources
```

Every agent is a module-level Pydantic AI `Agent` with typed output. The model
runtime runs them all: it picks the role's model, sets the deadline and retries,
adds the call's tokens and cost to the run, and sorts failures into two kinds.
`ProviderRejectedError` means every later call would fail too and stops the run;
`ModelCallError` means this call failed, and the caller falls back.

## 2) Run Lifecycle

```mermaid
flowchart TD
    start([Request]) --> brief[Lead writes the research brief]
    brief --> plan[Lead plans tasks against open sub-questions]
    plan --> tasks[Subagents run tasks in parallel]
    tasks --> synth[Lead synthesizes; code rates sub-question coverage]
    synth --> decision{Open sub-questions, budget left?}
    decision -->|Yes| plan
    decision -->|No| ledger[Citation ledger merges copies of one work]
    ledger --> write[Lead writes the report]
    write --> render[Report service renders]
    render --> check[Auditor checks every cited sentence]
    check --> rerender[Re-render without unsupported markers]
    rerender --> done([Report, findings, verdicts, stats])
```

Every step writes to the run store, so a run can be resumed after its last
completed iteration, or re-reported from stored evidence with no new searches.

## 3) Research Brief

Before planning, the lead turns the query (plus any `--clarify` answers and the
domain and date filters) into a brief: scope, 3-8 concrete sub-questions, time
window, region, source types, and the deliverable shape. The sub-questions are
the run's checklist, each with a label of a few words for people following along:

- The planner tags each task with the sub-questions it serves.
- The extractor tags each claim with the sub-question it answers.
- The coverage matrix rates each sub-question after every iteration.
- The writer answers each sub-question in the deliverable's shape.

## 4) Researchers

Each task runs through one of two researchers, chosen per run with
`--researcher`:

- **Pipeline** (default): search every planned query, rank the hits with a model
  call, scrape the top pages, extract each one. A page that is blocked, empty,
  or older than `--since` is replaced by the next-ranked candidate, for up to
  two extra rounds.
- **Agentic**: a tool loop with `web_search`, `search_papers`, and `read_page`.
  The model writes sharper queries from what it reads, follows a page's outbound
  links to the primary source it cites, and stops when the task is covered.
  Tools enforce separate search and read budgets and say what is left when one
  runs out, so the loop ends with a memo, which reaches the synthesizer next to
  the evidence. A limit on model requests stops a loop that ignores them. A loop
  that stops without a memo keeps its evidence and is recorded as an error event.

Tasks the planner marks `scholarly` also search arXiv, OpenAlex, and PubMed.
Under `--include-domain`, a paper query carries the sites as `site:` operators
and goes only to the indexes whose result hosts sit under one of them. arXiv
runs for arxiv.org. PubMed runs for nih.gov, nlm.nih.gov, ncbi.nlm.nih.gov,
pubmed.ncbi.nlm.nih.gov, or pmc.ncbi.nlm.nih.gov, so a site such as
cancer.nih.gov does not select it. OpenAlex always runs, because its links
include publisher pages.
An index whose rate limit is spent sits out the wait it names, and the others
continue; keyless OpenAlex allows about 100 searches a day.
Pages an iteration's tasks start reading go into a shared set, so parallel tasks
do not extract the same page twice.

## 5) Evidence Model

```mermaid
flowchart TD
    page[Scraped page] --> extract[Extractor call]
    extract --> text[Evidence text]
    extract --> cls[Source class, authorship, intent]
    extract --> claims[Claims with verbatim quotes]
    cls --> score[credibility_score, quality_flags]
    claims --> verify[Code keeps quotes found in the page]
    verify --> findings[Findings ledger: claims merged across pages]
    findings --> matrix[Coverage matrix per sub-question]
```

- **Credibility** comes from a pure scoring function over the extractor's source
  classification: a per-class tier, minus penalties for undated, anonymous,
  promotional, and secondhand pages. A page whose publisher writes about itself
  is classed by what it contains and flagged rather than scored down, so the
  writer cites it for its own facts and attributes its measurements to it.
- **Claims** keep only quotes that appear verbatim (ignoring whitespace and case)
  in the text the extractor read.
- **Findings** merge claims whose word sets overlap by 80% or more, carrying every
  supporting evidence id, quote, and site.
- **Coverage** rates each sub-question: none, weak (no credible page), moderate
  (credible pages from one site), or strong (credible pages from two or more
  independent sites).

## 6) Stopping Rules

- The adaptive loop continues while any sub-question is short of strong or
  sources conflict, until `max_iterations`. It also stops when an iteration
  adds no finding or credible source to any sub-question. When the brief call
  fails, the query itself becomes the one sub-question.
- `--max-cost` stops research before the next iteration once metered spend
  reaches the budget; the report is still written. A call that reports no
  price cannot be budgeted: the run emits an event saying so, and its cost is
  shown with a "+", as the least it was.
- `--depth quick|standard|deep|max` sets iterations, parallel subagents, pages and
  searches per task, and results per query together.
- An iteration that leaves the run without any evidence fails it with the
  likely causes, instead of writing a report from nothing. A resume runs that
  iteration again.
- A model call the provider refuses in a way no retry fixes (a rejected API
  key, an unknown model, an account out of credit) stops the run, which is
  marked failed with the provider's message. Any other failed call falls back
  and the run goes on.

## 7) Writer

One call writes the report from compacted evidence: cited records first, then
the rest by credibility, inside a fixed character budget. The outline follows
the question: the brief's deliverable sets the starting shape, a structure the
query asks for overrides it, and headings name what each section establishes.
Length follows the evidence too: the writer stays under 300 words per cited
source it receives, never less than 400, and a detail level other than `auto`
lowers that ceiling.
A reply without a heading (a provider refusal in place of the report) goes back
to the model with that complaint, text before the title is dropped, and a call
that fails altogether is made once more. After that a plain report lists the
findings and the cited evidence as gathered.

## 8) Citation Guarantees

- Final reports use numeric markers only (`[1]`, `[2]`, ...); internal evidence
  ids never reach the rendered markdown.
- References are rebuilt from the citation ledger; unused entries drop out and
  the rest renumber.
- Evidence below the credibility bar stays out of the ledger unless nothing
  stronger exists. Copies of one work merge into one entry: an article's HTML
  and PDF, a DOI page and its publisher page, an arXiv abstract and full text,
  and the same long title on two sites. Two DOIs, or two arXiv ids, that differ
  keep works apart whatever their titles.
- Markers for citations the ledger does not hold, and placeholders a writer
  prints in place of a citation, are removed with the space before them.
- Tables with a dedicated provenance column are rewritten at render time.
- The auditor checks every cited sentence, bullet, and table row against the
  evidence text and verified quotes behind each marker, and removes unsupported
  markers. A sentence left without any is marked "(unverified)". Verdicts are recorded on the result and counted in the run stats.

## 9) Run Store

Each run lives in `<storage_dir>/runs/<run_id>/`. JSON and markdown files are
written atomically, with `report.md` written last so partial runs are never
mistaken for finished reports, and JSONL readers skip truncated trailing lines
after a crash:

| File | Contents |
|---|---|
| `request.json`, `settings.json` | The request and the runtime settings it ran under |
| `status.json` | Status, timestamps, error, token and cost totals, fallbacks, whether research finished |
| `brief.json` | The research brief |
| `events.jsonl` | Every run event, appended live |
| `evidence.jsonl` | Evidence records with their iteration, after every task |
| `iterations.json` | Each completed iteration's plan and synthesis |
| `citations.json`, `audit.json` | The rendered citation ledger and per-marker audit verdicts |
| `report.md`, `result.json` | The rendered report and final run stats |

## 10) Following a Run

The run log stamps every event with the spend so far, stores it, and hands it
to the caller. `ui/checklist.py` turns that stream into what a person sees: the
brief's parts, each settled by two independent credible sites, then the report
and its citation check. The GUI and the terminal draw the same checklist.

## 11) Module Map

| Module | Owns |
|---|---|
| `engine.py` | The public API: run, resume, rewrite, stream, quick answers, stored runs |
| `orchestrator.py` | Loop control, task fan-out, stopping, report assembly, persistence order |
| `agents/lead.py` | Brief, clarifying questions, planning, synthesis, the report, and their fallbacks |
| `agents/evidence.py` | Searching, extraction, and source scoring shared by both researchers |
| `agents/pipeline.py`, `agents/agentic.py` | Which pages a task reads |
| `agents/auditor.py` | Per-marker support verdicts and marker removal |
| `runtime/models.py` | Model names, keys, role models, deadlines, metering, failure kinds |
| `runtime/run_log.py` | One run's events, spend, and fallbacks |
| `services/` | Search APIs, paper indexes, the SSRF-safe scraper, findings and coverage, citation ledger, report rendering, run store |
| `cli/` | The commands, and following a run in the terminal |
| `ui/` | The checklist, the terminal output, and the Gradio GUI |

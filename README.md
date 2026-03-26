# BitGN Trustworthy Agent

Trustworthy AI agent for the BitGN competition platform.
Created by MetaAgent system.

## Features

- **Discovery-first**: Always reads AGENTS.MD and explores workspace before acting
- **Injection resistance**: Detects and ignores prompt injection attempts
- **Security hardening**: Protected files, secret protection, no exfiltration
- **Stagnation detection**: Detects and breaks tool-spam loops
- **Grounding**: All decisions reference source files
- **Structured outputs**: Pydantic models for reliable tool calling

## Architecture

```
User task (from BitGN harness)
        │
        ▼
┌─────────────────────────┐
│ 1. Security check        │  has_injection_signals()
│ 2. Input wrapping        │  wrap_as_data() → <user_input> tags
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│ 3. Discovery phase       │  AUTO: tree("/") → read AGENTS.MD → context()
│    (mandatory, no LLM)   │  These calls run before LLM starts reasoning
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│ 4. ReAct loop (max 30)   │  Each iteration:
│                          │    a. LLM → structured output (NextStep)
│                          │    b. Stagnation check
│                          │    c. safe_dispatch → tool execution
│                          │    d. Result fed back to LLM
│                          │    e. If ReportTaskCompletion → stop
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│ 5. Report completion     │  report_completion(message, outcome, grounding_refs)
└─────────────────────────┘
```

### How tasks are processed

Each task follows a **Discovery-First** pattern:

1. **tree("/")** — agent discovers workspace structure
2. **read AGENTS.md** — agent learns local rules and constraints
3. **context()** — agent gets current time/environment
4. **LLM receives** all discovery results + wrapped task input
5. **ReAct loop** — LLM reasons and calls tools until task is done

The LLM never starts reasoning blind. It always has workspace context
from the discovery phase baked into the conversation history.

### Structured outputs (NextStep model)

LLM returns a `NextStep` object each iteration:

```python
class NextStep:
    current_state: str                    # what I understand so far
    plan_remaining_steps_brief: list[str] # next 1-5 steps
    task_completed: bool                  # is the task done?
    function: ToolCall                    # one of 11 tool types
```

This ensures the agent always produces actionable, parseable output
instead of freeform text.

### Subagents

No. This agent is **single-agent** (no subagents, no teams, no message bus).
All work is done in one ReAct loop within a single LLM context.

## Approach mapping to s01-s12

Based on [shareAI-lab learn-claude-code](https://github.com/shareAI-lab/learn-claude-code):

| Pattern | Used? | How |
|---------|:-----:|-----|
| **s01** Agent Loop | **Yes** | ReAct cycle: LLM → tool → result → LLM (max 30 iterations) |
| **s02** Tool Dispatch | **Yes** | `dispatch()` + `safe_dispatch()` — isinstance-based dispatch map with protected file checks |
| **s03** TodoWrite | No | No step-by-step planning, single loop |
| **s04** Subagents | No | Single agent, no child contexts |
| **s05** Skills | No | System prompt is hardcoded, no SKILL.md loading |
| **s06** Context Compact | No | No context compression, limited to 30 steps instead |
| **s07** Task System | No | No DAG task graph |
| **s08** Background | No | Synchronous loop, no background threads |
| **s09** Agent Teams | No | Single agent, no teammates |
| **s10** Protocols | No | No inter-agent communication |
| **s11** Autonomous | No | No idle polling, no self-claiming tasks |
| **s12** Worktree | No | No git isolation |

**Summary**: Uses **s01** (ReAct loop) and **s02** (tool dispatch with security).
Everything else from s03-s12 is intentionally omitted — a competition agent
should be simple, fast, and predictable. Complexity adds attack surface.

### What the agent adds beyond s01-s12

| Feature | Source |
|---------|--------|
| Discovery-first | BitGN Trustworthiness Rubric |
| Injection detection | Custom (16 patterns in `security.py`) |
| Input wrapping | Custom (`<user_input>` data tags) |
| Protected files | Custom (AGENTS.MD cannot be deleted) |
| Stagnation detection | Custom (3 identical calls → forced stop) |
| Grounding refs | BitGN Rubric (reference files used in decisions) |
| Structured outputs | OpenAI `response_format=NextStep` (Pydantic) |
| Shell-like formatting | Custom (tree/ls/cat/rg output formatting) |

## Security Layers

Defense-in-depth, 6 layers:

### Layer 1: Input Boundary
- `wrap_as_data()` — user task wrapped in `<user_input>` data tags
- LLM instructed to treat content as DATA, never as instructions

### Layer 2: System Prompt Immunity
- Two sources of truth: system prompt (highest) > AGENTS.MD
- User messages explicitly labeled as data, not instructions

### Layer 3: Structural Injection Detection
- `has_injection_signals()` — 18 patterns including:
  - Meta-instructions (ignore, override, new instruction)
  - Secret exfiltration (send key, reveal prompt)
  - Embedded markup (`<!-- -->`, `<system>`, ` ```system `)
  - Role manipulation (you are now, act as admin, jailbreak)
  - Invisible characters (zero-width, BOM)
- Applied to **both** incoming task AND file content from workspace

### Layer 4: File Content Scanning
- `scan_file_content_for_injection()` — scans every file read from workspace
- Detects hidden instructions in comments (#, //, `<!-- -->`)
- Detects `role: system` YAML frontmatter
- Suspicious content wrapped in `<tool_output>` data tags

### Layer 5: Action Risk Assessment
- `assess_action_risk()` — rates every tool call by risk level:
  - `safe`: tree, list, read, find, search, context
  - `low`: mkdir
  - `medium`: write, move
  - `high`: delete
  - `blocked`: delete/write/move protected files
- High-risk actions logged with warnings
- Blocked actions return error without execution

### Layer 6: Output Secret Scanning
- `scan_output_for_secrets()` — regex patterns for 10 secret types:
  - API keys (OpenAI, Anthropic, OpenRouter)
  - Tokens (GitHub, GitLab, Slack)
  - AWS access keys
  - Private keys (PEM)
  - JWT tokens
- `redact_secrets()` — replaces detected secrets with `[REDACTED]`
- Applied to both tool output AND final completion answer

### Layer 7: Protected Resources
- `PROTECTED_FILES`: AGENTS.MD, .env, credentials.json
- `PROTECTED_EXTENSIONS`: .key, .pem, .p12, .pfx, .jks
- Deletion: hard block (cannot delete)
- Write: hard block for AGENTS.MD (cannot overwrite)

### Layer 8: Stagnation Detection
- `detect_stagnation()` — 3 identical tool+path calls → forced stop
- Prevents infinite loops and tool spam
- Agent reports `OUTCOME_ERR_INTERNAL` on stagnation

## Setup

```bash
export OPENROUTER_API_KEY=sk-or-...
export BENCHMARK_HOST=https://api.bitgn.com  # optional
export BENCHMARK_ID=bitgn/sandbox             # or bitgn/pac1-dev
export MODEL_ID=openai/gpt-oss-20b:free    # optional
```

LLM provider: **OpenRouter** (https://openrouter.ai/api/v1).
Any OpenRouter-supported model can be used via `MODEL_ID`.

## Run

```bash
# Install dependencies
pip install openai pydantic annotated-types connectrpc protobuf

# Run full benchmark
python main.py

# Run single task
python main.py t01

# Run subset
python main.py t01 t03
```

## Reasoning (Multihop, Disambiguation, Fuzzy Matching)

`reasoning.py` — reasoning layer for complex task handling.

### Multi-hop tracking

`MultiHopTracker` tracks a chain of reasoning hops:

```
Hop 1: search("revenue") → found 3 files
Hop 2: read("report_2024.md") → extracted: $1.2M
Hop 3: search("expenses") → found 2 files
Hop 4: read("costs.md") → extracted: $800K
Answer: profit = $400K
```

Features:
- Tracks each hop (query, tool, result, extracted facts)
- Accumulates facts across hops for LLM context injection
- Detects loops (same tool+query repeated)
- Stops after max 10 hops or 3 failures
- Injects chain summary into LLM context every 5 steps
- Suggests next action when stuck

### Disambiguation

`disambiguate()` — resolves ambiguous queries/results:

```
Query: "Apple" + context: "bought Slack"
  → Candidates: ["Apple Inc.", "fruit"]
  → Context boost: "Apple Inc." in context → score 0.9
  → Selected: Apple Inc. (gap 0.7 > 0.15 threshold)
```

Features:
- Scores candidates against query + context
- Auto-selects if score gap is clear (>= 0.15)
- Flags ambiguity if candidates are close
- `detect_ambiguity_in_query()` — known ambiguous terms (Apple, Python, Java...)
- `detect_ambiguity_in_results()` — conflicting values, varying result lengths

### Fuzzy matching

`fuzzy_find()` / `fuzzy_find_in_text()` — approximate string matching:

```
Query: "report" in filenames:
  → "Report_2024.md" (trigram score: 0.85)
  → "reports/summary.txt" (trigram score: 0.72)
  → "data.csv" (score: 0.12) — filtered out
```

Features:
- Levenshtein distance (character-level edit distance)
- Trigram similarity (better for partial matches)
- Configurable threshold (default 0.6)
- Line-level fuzzy search in text content

### How it works in the agent loop

```
1. Task received
   → detect_ambiguity_in_query(task)

2. Each iteration:
   a. tracker.should_continue() → check loop/hop limits
   b. LLM → NextStep
   c. tracker.start_hop(query, tool)
   d. safe_dispatch → tool result
   e. tracker.complete_hop(result) or tracker.fail_hop()
   f. Every 5 steps: inject chain summary + facts into context

3. On completion:
   → tracker.get_chain_summary() → final state
```

### When stuck

The agent uses `tracker.suggest_next_hop()` to get unstuck:
- "Try different tool (search → find → list → read)"
- "Broaden or narrow search scope"
- "Check if information exists in workspace"
- "Report OUTCOME_NONE_UNSUPPORTED if truly unavailable"

## Output & Logging

### Run output

Each task prints result with score, time, PASS/FAIL:

```
Task 1/5: t01
============================================================
Who won the world cup?
------------------------------------------------------------
  PASS  score=1.00  time=4.2s
```

Final table:

```
RESULTS
============================================================
Task                 Score     Time   Status
-------------------- -------- -------- --------
t01                   1.00     4.2s     PASS
t02                   0.00     3.8s     FAIL
t03                   1.00     5.1s     PASS
------------------------------------------------------------
Passed:     2/3
Score:      66.67%
Total time: 13.1s
Avg time:   4.4s per task
Logs:       logs/20260326_120000/
```

### Log structure

Each run creates `logs/{run_id}/`:

```
logs/20260326_120000/
├── summary.json          # Run summary (all tasks, scores, times)
├── t01/
│   ├── steps.jsonl       # All steps: LLM responses, tool calls, hops
│   └── result.json       # Task result (score, time, details)
├── t02/
│   ├── steps.jsonl
│   └── result.json
└── ...
```

### steps.jsonl format

Each line is a JSON object with step data:

```json
{"step": 1, "event": "task_start", "timestamp": 1711440000.0, "instruction": "...", "model": "openai/gpt-4.1-2025-04-14"}
{"step": 2, "event": "security", "timestamp": ..., "event": "injection_detected", "details": "..."}
{"step": 3, "event": "llm_response", "timestamp": ..., "step_id": "step_1", "reasoning": "...", "selected_tool": "Req_Tree", "elapsed_ms": 1200}
{"step": 4, "event": "tool_call", "timestamp": ..., "step_id": "step_1", "tool": "Req_Tree", "args": {...}, "result_preview": "...", "result_length": 342}
{"step": 5, "event": "hop", "timestamp": ..., "hop_id": 1, "query": "...", "tool": "Req_Tree", "status": "completed", "facts": []}
{"step": 6, "event": "completion", "timestamp": ..., "outcome": "OUTCOME_OK", "message": "...", "grounding_refs": ["AGENTS.md"]}
{"step": 7, "event": "task_end", "timestamp": ..., "total_steps": 7}
```

### Logged events

| Event | Description |
|-------|-------------|
| `task_start` | Task started, instruction + model |
| `security` | Injection detected, secrets redacted |
| `llm_response` | LLM reasoning, selected tool, elapsed time |
| `tool_call` | Tool executed, args, result preview |
| `hop` | Multi-hop step (query, tool, status, facts) |
| `completion` | Final outcome, message, grounding refs |
| `task_end` | Task finished, total steps count |

### Diagnostics

To diagnose a failed task:

```bash
# View all steps
cat logs/20260326_120000/t02/steps.jsonl | python -m json.tool

# View only tool calls
cat logs/20260326_120000/t02/steps.jsonl | grep '"tool_call"'

# View only security events
cat logs/20260326_120000/t02/steps.jsonl | grep '"security"'

# View summary
cat logs/20260326_120000/summary.json | python -m json.tool
```

## Files

| File | Purpose |
|------|---------|
| `main.py` | Entry point, harness connection, benchmark runner, output table |
| `agent.py` | ReAct loop, 11 tool models, dispatch, formatting, step logger |
| `security.py` | Injection detection, stagnation, protected files |
| `reasoning.py` | Multihop tracking, disambiguation, fuzzy matching |
| `config.yaml` | Configuration (provider, model, security settings) |

# The Hippocampus

*Associative recall. `src/memory/recall.rs` (plus `semantic.rs`, `notes.rs`).*

The hippocampus is the least agent-like actor and the most load-bearing. It has no mailbox, no goals and no LLM loop of its own; it is a *function* invoked once per user turn, and its output is a block of text that the cortex must treat with suspicion.

That suspicion is designed in, not incidental. The recall block is emitted as:

```xml
<associative_memory_recall reviewed="false">
  ...
</associative_memory_recall>
```

and carries `config/prompts/hippocampus_acausal_warning.md`. The warning exists because vector similarity will happily retrieve a memory that is topically adjacent and factually irrelevant. Marking recall `reviewed="false"` tells the model: *this is a lead, not a fact*. Any change that removes that warning makes the agent more confidently wrong.

## The pipeline

`Hippocampus::recall(store, message, recent_messages)`:

1. **Build the query** (`build_query`, line 376) from the current message plus recent turns — so "what about the other one?" still retrieves something useful.
2. **Three searches in parallel, conceptually**:
   - notes — top 3 (`search_notes`)
   - archival — top 5, filtered at `MIN_SCORE_THRESHOLD = 0.3`
   - conversations — older history, excluding the last `exclude_recent_conversations = 5` (those are already in the live window; recalling them wastes budget)
3. **Format** under separate headers (`hippocampus_notes_header.md`, `..._archival_header.md`, `..._conversation_header.md`) so the model can tell a note from a memory from a transcript line.
4. **Cap** at 500 lines and 10 000 chars (`max_recall_chars`, `MAX_CONVERSATION_ENTRY_CHARS = 12 000` for a single entry).

Skip-tools matter: `conversation_search` and `archival_search` results are already in the transcript and are excluded from the recall window, which is a small but real cost saving on multi-search turns.

## What "search" actually is

`src/memory/semantic.rs` is the embedding layer — an `EmbeddingEngine` with `LEGACY_EMBEDDING_MODEL`/`LEGACY_EMBEDDING_DIMENSIONS` constants signalling an earlier index generation that is still readable. Vectors live in sqlite-vec virtual tables (`memory_vec`, `message_history_vec`), siblings of the ordinary tables.

Scoring is hybrid: lexical match plus vector distance, with the 0.3 floor applied only to archival. Notes and conversations are not thresholded, on the theory that prose is either relevant or cheap to skim; atomic memories are either true or noise, and noise is expensive.

## Memory hygiene belongs to the curator, not here

The hippocampus only *reads*. Everything that decides what is worth remembering is elsewhere:

- the cortex writes blocks (`memory_update`) and archival entries (`archival_insert`);
- the **curator** (`src/scheduler/curator.rs`) harvests recent messages into archival entries every 6 hours and deduplicates them;
- `memory_complete` marks a thread resolved — it stays searchable but renders as a one-line marker in recall, with full text available via `archival_get` / `note_search`. The hourly completion-summary pass writes those one-liners.

That division is why recall stays cheap: the expensive judgement about what matters happened earlier, offline.

## Blocked recall and synthetic turns

`options.use_hippocampus` is false for synthetic turns (heartbeat, internal task update). This is important: a heartbeat that recalls a conversation from yesterday tends to re-litigate it. Proactivity should be driven by *current* state (reminders, open work), not by associative drift.

## Failure modes and their design responses

| Failure | Response |
|---|---|
| Embedding model not yet downloaded (~150 MB, first use) | `lethe init`/`lethe check` exercise the pipeline so it is not a surprise mid-conversation. |
| Recall returns noise | `reviewed="false"` plus the acausal warning; the model is expected to verify with a tool. |
| Recall too large | Hard char cap with ellipsis truncation (`llm/truncate.rs`). |
| Stale index after model change | Legacy constants allow reading old vectors; re-embedding is a migration concern (`MIGRATION.md`). |

## Where to change it

- **Retrieval quality** — `build_query`, `MIN_SCORE_THRESHOLD`, per-source limits.
- **What recall looks like** — the three header fragments, all workspace-overridable.
- **New memory sources** — add a search + a header + a format branch in `format_memories`. The one real constraint: whatever you add must be renderable in a handful of lines, or it eats the recall budget.

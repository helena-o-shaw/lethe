# Lethe — Architecture Overview

*Snapshot of `main` at `15b53b5` (v0.27.0, 19 Nov 2026). All paths are relative to the repository root.*

Lethe is a long-running personal agent written in Rust as a single static binary. Its organising metaphor is a brain: a **cortex** that talks to the user, a **hippocampus** that recalls, a **brainstem** that keeps time, and a **default-mode network** that thinks when nobody is asking. Those four are not decorative names for modules — they map onto real, separately testable subsystems, and understanding the boundaries between them is the fastest way into the codebase.

---

## 1. The shape of the process

```
                 Telegram poller          HTTP/SSE API            TUI client
                        \                     |                     /
                         \                    |                    /
                          v                   v                   v
                     +-----------------------------------------------+
                     |            transports (src/interfaces)        |
                     |   dumb: parse, forward, deliver. No thinking.|
                     +-----------------------------------------------+
                                          |
                                          v
                     +-----------------------------------------------+
                     |        Agent / cortex (src/agent.rs)          |
                     |  prompt assembly, LLM loop, tool dispatch,    |
                     |  compaction, summarisation                    |
                     +-----------------------------------------------+
                        |            |              |
              recall  |              | actors       | background
                        v              v              v
                Hippocampus      ActorRegistry     Brainstem
                (memory/recall)  (actor/, kameo)   (scheduler/)
                        |              |              |
                        v              v              v
                     +-----------------------------------------------+
                     |   MemoryStore: blocks, notes, archival,       |
                     |   messages, todos  (src/memory, src/todos)    |
                     |   markdown on disk + SQLite + sqlite-vec      |
                     +-----------------------------------------------+
                                          |
                                          v
                     +-----------------------------------------------+
                     |  ToolRegistry (src/tools) — gated by policy   |
                     +-----------------------------------------------+
```

Two rules hold the design together and are worth internalising before reading further:

1. **Transports never think.** `src/scheduler/brainstem.rs` opens with a comment saying so explicitly: heartbeats used to live in transport loops, which double-fired when two transports ran in one process and split rate-limiter state. Now there is exactly one brainstem, and Telegram/HTTP merely subscribe to its emissions.
2. **The brainstem is the only source of periodic activity.** Anything that wants to happen "every N minutes" plugs into `beat()` in `src/scheduler/brainstem.rs`. Nothing else owns a timer.

---

## 2. Startup and the turn lifecycle

`src/main.rs` parses the CLI (`src/cli/`) and, for `lethe run` / `lethe api`, builds `Settings` (`src/config.rs`), opens the `MemoryStore`, constructs one `Agent`, and starts transports. `Agent::chat_once` is the single entry point every transport uses.

A user turn proceeds as follows (`Agent::prepare_turn`, `src/agent.rs:817`):

1. **Load recent history** — up to `HISTORY_FETCH_LIMIT = 500` messages from `message_history`.
2. **Hippocampus recall** — unless the message is synthetic (heartbeat, internal task update) or disabled in settings, `Hippocampus::recall` builds a query from the message plus recent turns and searches notes, archival memory and older conversations. The result is wrapped in `<associative_memory_recall reviewed="false">` and injected into the volatile half of the system prompt. The `reviewed="false"` attribute is a standing instruction to the model: this is associative, possibly acausal, and must be checked.
3. **Assemble the system prompt** as two messages, `SystemParts { stable, volatile }`:
   - *stable*: `<identity_block>` (the `identity` memory block), `agent_instructions` from the prompt store, and all memory blocks flagged `stable` (notably `human`).
   - *volatile*: `<conversation_summary>`, `<active_tasks>` (open/overdue todos, so unfinished work survives compaction without the model having to call `todo_list`), the remaining memory blocks, `<clock>`, and the `<recall_block>`.
   Splitting them lets Anthropic's prompt cache put a breakpoint between the two; `apply_cache_markers` sets the breakpoint per provider dialect (`src/llm/dialect.rs`).
4. **Compact history** — `compact_history` trims to the token budget; dropped messages are handed to the summariser (see §4).
5. **Hard clamp** — `clamp_messages_to_budget` guarantees the assembled prompt fits `context_limit − max_output`, so a bad estimate can never push the request past the provider's window.
6. **Run the tool loop** (`src/agent/tool_loop.rs`) — at most `MAX_TOOL_ITERATIONS = 50` model calls, with an error breaker that weights transient failures at 1 and permanent ones at 2 so a flaky network does not kill a long turn.
7. **Persist** the assistant reply and any tool messages, then return text.

Everything that is not the user-facing reply — heartbeats, subagent progress, DMN reflections — enters the process as an *internal* message carrying metadata (`MessageVisibility::Internal`, `MessageKind::Heartbeat|TaskUpdate|...`, see `src/memory/message_metadata.rs`). That metadata is how the system keeps "the agent's own thoughts" out of the user's transcript while still letting the agent remember them.

---

## 3. The memory stack

Four storage layers, deliberately different in kind:

| Layer | Where | Semantics |
|---|---|---|
| **Memory blocks** | `~/.lethe/memory/blocks/*.md` + `.json` sidecars | Small, hand-edited, always in the prompt. `identity`, `human`, `project`, plus a hidden `conversation_summary`. Default limit 20 000 chars each. Blocks are marked `stable` (cached head of prompt) or volatile. |
| **Notes** | `~/.lethe/notes/*.md` with YAML frontmatter | Durable prose: `title`, `tags`, `created`, `updated`. Searchable lexically and by vector. Skills are notes by convention — `note_search` searches "notes and skills". |
| **Archival memory** | SQLite `memory` table + `memory_vec` (sqlite-vec) | Atomic facts/summaries with embeddings. Inserted by the model (`archival_insert`), harvested by the curator, marked `done` when resolved. |
| **Conversation history** | SQLite `message_history` + `message_history_vec` | The raw transcript. `conversation_search` / `conversation_get` expose it, and the hippocampus mines it for recall. |

The **curator** (`src/scheduler/curator.rs`) runs every 6 hours: it harvests recent messages into archival entries in chunks of 12 (minimum 20 chars), deduplicates, and separately (hourly) writes one-line summaries onto completed archival entries so recall can render them compactly.

**Compaction** has two passes. Pass 1 drops old turns off the live window. Pass 2 is `src/agent/summarizer.rs`: if the dropped batch exceeds 1 500 chars, an aux-LLM call merges it into the persistent `conversation_summary` block. That block is then injected every turn, so the thread survives arbitrarily long sessions.

`MemoryStore` (`src/memory/store.rs`) is the façade; `src/memory/backend.rs` defines the storage traits (`BlockStorage`, `NoteStorage`, `ArchivalStorage`, `MessageStorage`, `TodoStorage`), and `postgres.rs` provides an alternative backend behind the `postgres-memory` feature. Everything else talks to the traits, not SQLite.

---

## 4. The actor system

Actors are LLM workers with their own goals, tool set, mailbox and lifecycle. They are *not* OS threads doing work — each is a record in `ActorRegistry` (`src/actor/registry.rs`) plus, for live ones, a Kameo worker (`src/actor/runtime.rs`) that wakes it when a message arrives. This split matters: the registry is synchronous, testable and persistable, while the runtime supplies async scheduling.

Key types (`src/actor.rs`):

- `ActorConfig` — name, group, goals, model tier (`main`/`aux`), allowed tools, `max_turns` (default 20), `max_messages` (50), `persistent`, `background`.
- `ActorState` — `initializing → running → waiting → terminated`.
- `TaskState` — `planned / running / blocked / done`, the coarse progress signal a parent can poll without reading prose.
- `Outcome` — why an actor stopped: `success`, `failure`, `partial`, `killed`, `max_turns`, `restarted`, `system_shutdown`. Set on every termination so nobody has to parse result text to learn the verdict.
- `ActorMessage` — sender, recipient, content, `reply_to`, `intent`, metadata.
- `MessageIntent` — `progress`, `done`, `failed`, `error`, `max_turns`, `alert`, `reminder`, `info`, `message`. `wakes_cortex()` is false only for `info`/`message`, which is the mechanism that stops a chatty subagent from interrupting the user.
- `ActorEvent` — append-only ring buffer (1 000 events) with an optional broadcast fan-out, so the TUI can stream actor lifecycle over SSE.

The registry enforces a capability boundary in `can_message` and `send_message_tool`: you may message your parent, your children, and your principal; arbitrary cross-talk is refused. Spawning, killing, pinging and chain-running are all registry operations, exposed to the model as the `actor_specs` tool family.

Actors persist through `ActorStore` (`src/actor/persistence.rs`) as SQLite snapshots. `restore_unfinished` rehydrates them at startup — same id, goals, turn count, last checkpoint — and drops a synthetic inbox notice saying they were interrupted, so a restart mid-task resumes rather than silently losing work.

---

## 5. Background cognition

Three loops, all driven from the brainstem:

- **Heartbeat** (`src/scheduler/heartbeat.rs`) — every hour by default (`DEFAULT_HEARTBEAT_INTERVAL_SECONDS`), full context every two hours. The model is prompted with active reminders and an open-work digest and returns JSON `{"action": "idle"|"send", "message": ...}`. Idle ticks cost one cheap call and stop there; `is_idle_tick` short-circuits even that when there is nothing to think about.
- **Proactive output** (`src/scheduler/proactive.rs`) — a token-bucket-ish limiter (`proactive_max_per_day`, `proactive_cooldown_minutes`) plus an **outbox**: a rate-limited message is *deferred*, not dropped, and gets first claim on the next beat's budget.
- **DMN + curator** — queued after a beat; the DMN actor reflects quietly, the curator tidies memory. Anything the DMN wants to say to the user passes a **two-stage gate**: heuristics first, then an aux-LLM review that renders `notification_review.md` and returns `{send, text}`. Failures default to *drop*, so a broken review call can never leak raw reflection.

The gate's vocabulary (`src/actor/notification.rs`) — source (`brainstem`/`dmn`/`subagent`), origin (`startup`/`heartbeat`/`background`/`reflection`/`task`), category (`status`/`warning`/`reminder`/`update`/`insight`/`error`) — is the proto-language for "what deserves the user's attention". Extensions should extend this vocabulary rather than bypass it.

---

## 6. Tools and gating

`ToolRegistry` (`src/tools/registry/`) assembles the tool list per turn from static `ToolDef`s plus hosted plugin tools. Categories (`src/tools/spec.rs`) control *when* a tool is visible:

| Category | Visible |
|---|---|
| `Initial` | Always. |
| `CortexOnly` | Always for the cortex; subagents must `request_tool`. |
| `Requestable` | Only via `request_tool`, for one turn. |
| `Actor` | When an actor runtime is attached. |
| `ActorSubagent` | Only for subagents. |
| `Transport` / `TransportClient` | Telegram-branded vs neutral chat egress. |
| `KnowledgeGraph`, `AgentId` | Only when the backend is configured. |

Two orthogonal gates sit on top:

- **`ToolPolicy`** (`Full` vs `HostedSafe`) is a hard allow-list for multi-tenant hosting. `HostedSafe` permits memory, notes, todos, actors, agent-id/vault, browser, and workspace-jailed file tools — and nothing that touches the host. Crucially, every subagent turn re-enters the same gate, so a subagent cannot escalate past its host's policy.
- **Hosted plugins** (`src/tools/hosted_plugins.rs`) can *replace* builtins by name (`replace_local_todos`) and expose remote tools as `Initial` or `Requestable`. This is the seam for a hosted product to substitute its own todo or memory service without forking.

Tool families: filesystem (`read_file`, `write_file`, `edit_file`, `list_directory`, `glob_search`, `grep_search`), shell/PTY (`bash`, `bash_output`, `kill_bash`, terminal screen and input), web (`web_search`, `fetch_webpage`, `research`), image (`view_image`), memory/notes/todos (22 builtins), actors (11), Telegram/client transport, knowledge graph (6), and agent-id/vault/browser (16).

---

## 7. Transports and the API contract

`src/interfaces/api.rs` is both the HTTP server and the reference for what a transport must do. Routes:

```
GET  /health              POST /chat            POST /cancel
POST /configure           GET/POST /model       GET  /events (SSE)
GET  /browser/stream      GET  /file            GET  /actors
GET  /todos               GET  /session/history
POST /secure-input        POST /secure-input/cancel     GET /secure-input/pending
```

`/chat` takes `{message, user_id, chat_id?, metadata?}` and returns an SSE stream of `ApiEvent`s. Per-session events: `typing_start`, `assistant.delta`, `assistant.reasoning`, `tool.start`, `tool.end`, `usage`, `text`, `typing_stop`, `done`. Server-wide `/events` additionally carries `actor.spawned`, `actor.state`, `actor.task`, `actor.message`, `actor.user_notify` — the TUI's entire actor sidebar is built from these five.

A nice detail for anyone extending the API: a message arriving mid-turn is *queued* and the in-flight turn's remaining output is redirected to the new session, with an immediate `typing_start` so the second stream is never silent until the next event.

---

## 8. Configuration

`Settings` (`src/config.rs`) is one struct of sub-structs, hydrated from `~/.lethe/config/.env`:

- `Paths` — home, config, workspace, memory, db, credentials, cache, logs, notes.
- `LlmConfig` — provider keys, `llm_model`, `llm_model_aux`, `llm_model_tool`, provider/base override, context limit, max output.
- `TelegramConfig`, `ApiServerConfig`, `TranscriptionConfig`.
- `BackgroundConfig` — the master switches: `actors_enabled`, `hippocampus_enabled`, `curator_enabled`, `heartbeat_enabled`, `heartbeat_interval_seconds`, `debounce_seconds`, `proactive_max_per_day`, `proactive_cooldown_minutes`.
- `HostedPluginsConfig` — api base/token, replace-local-todos, catalog TTL.

**Prompts are workspace-overridable.** `PromptStore` looks first in `workspace/prompts/`, then `config/prompts/`, then embedded defaults; every fragment (`agent_instructions`, `active_tasks`, `hippocampus_*_header`, `notification_review`, actor protocol notices) can be replaced without a rebuild. This is the primary non-code extension point.

---

## 9. Layout cheat-sheet

```
src/
  main.rs             CLI entry, wiring
  agent.rs            cortex turn: prompt, compaction, recall, background hook
  agent/              tool loop, rolling summariser
  actor.rs            actor types: config, state, message, event bus
  actor/              registry (state machine), runtime (kameo), background (DMN),
                      notification (gating), persistence (SQLite snapshots)
  memory/             blocks, notes, archival, messages, recall, semantic, store,
                      backends (sqlite / postgres)
  scheduler/          brainstem (the only clock), heartbeat, proactive, curator
  tools/              registry + tool families (fs, shell, web, actors, ...)
  interfaces/         HTTP/SSE API, Telegram, browser stream
  llm/                router (genai), OAuth, dialects, prompt store, truncation
  conversation/       multi-chat manager, transcription
  cli/, tui/          command surface, terminal client
  config.rs           settings
```

---

## 10. Observations worth knowing before you change things

- **The README's module table had gone stale.** It pointed at `src/hippocampus.rs`, `src/notification.rs`, `src/heartbeat.rs`, `src/runtime.rs`, `src/telegram.rs`, `src/api.rs` and `src/conversation.rs`; those now live at `src/memory/recall.rs`, `src/actor/notification.rs`, `src/scheduler/heartbeat.rs`, `src/actor/runtime.rs`, `src/interfaces/telegram.rs`, `src/interfaces/api.rs` and `src/conversation/` respectively. Fixed separately in the README file-locations PR.
- **No CI beyond release workflows.** There is no fmt/clippy/test job on push, which is why invariants like "transports don't think" survive only as comments.
- **Trait-based memory backends** are the cleanest extension seam in the codebase; the sqlite/postgres split proves it works.
- **The actor runtime is Kameo-based and single-process.** Any multi-process or multi-machine design has to confront the fact that `ActorRegistry` is in-memory state with SQLite write-through, not a distributed system.

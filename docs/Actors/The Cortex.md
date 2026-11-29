# The Cortex

*The user-facing agent. `src/agent.rs`, `src/agent/tool_loop.rs`, `src/agent/summarizer.rs`.*

The cortex is the only actor the user ever addresses directly, and the only one whose utterances are guaranteed to be *for* the user rather than about the work. Everything else in the system — subagents, the DMN, the brainstem — exists either to extend the cortex's reach or to feed it things worth saying.

In code the cortex is not an `Actor` record; it is the `Agent` struct plus the *principal* actor that the registry spawns to represent it when the actor runtime is switched on. That distinction trips people up, so keep it straight:

- **`Agent`** — the thing that can complete a turn: prompt assembly, LLM routing, tool dispatch, persistence.
- **Principal actor** — the registry record for that same agent, giving it an id, a mailbox, a task state, and a place in the actor hierarchy so subagents can message it.

## What a turn looks like

`Agent::chat_once` → `prepare_turn` → tool loop → persist. `prepare_turn` (line ~817) is where the cortex's character is assembled, in this order:

1. **Recent history** — up to 500 messages.
2. **Recall** — `Hippocampus::recall` runs on the user's message unless the turn is synthetic (`use_hippocampus` off for heartbeat/task-update metadata). Recall is injected as `<recall_block source="hippocampus">` inside `<associative_memory_recall reviewed="false">`.
3. **System prompt, in two halves.** Stable: identity block, standing instructions, stable memory blocks. Volatile: conversation summary, active-tasks digest, volatile blocks, clock, recall. The split exists purely so the prompt cache can break between them; the model sees one personality either way.
4. **Compaction** to the token budget, with the dropped tail sent to the summariser.
5. **Hard clamp** to `context_limit − max_output`.
6. **Tool loop**, capped at 50 iterations with a weighted error breaker.

## The stable/volatile split is a design decision, not an optimisation

Memory blocks carry a `stable` flag. `human` is stable by default; `identity` is its own block outside the mechanism. Anything stable is emitted before the cache breakpoint and therefore should change *rarely*. If you write a block on every turn and mark it stable, you defeat the cache and quietly double the user's bill.

The practical rule: `identity` and `human` are stable. `project` is volatile. A new block should default to volatile unless you can argue it changes monthly.

## Tool access

The cortex is privileged. `CortexOnly` tools — `memory_read`, `memory_update`, and the rest of the always-loaded memory family — are visible to it with no `request_tool`, whereas a subagent must ask. This is a deliberate asymmetry: the cortex is trusted to rewrite core memory; a freshly spawned worker is not.

`request_tool` lets the cortex pull one `Requestable` tool for the rest of the turn, which keeps the initial schema surface small (roughly two dozen tools) without capping capability.

## Turns that are not conversations

Three kinds of input reach the cortex that the user did not type:

| Kind | Metadata | Effect |
|---|---|---|
| Heartbeat | `MessageKind::Heartbeat`, source `brainstem` | The cortex is asked to decide whether to say anything; no user-visible transcript entry unless it sends. |
| Task update | `MessageKind::TaskUpdate` | A subagent reported progress/completion. `MessageIntent::wakes_cortex()` decides whether it interrupts. |
| Internal | `MessageVisibility::Internal` | Recorded, remembered, never delivered. |

When a heartbeat decides to send, the message is written to conversation history *as an assistant message* before delivery, so the cortex genuinely remembers what it said unprompted. That is what makes proactivity feel continuous rather than amnesiac.

## Delegation

The cortex spawns subagents through `spawn_actor` or `spawn_chain` and then typically either polls (`ping_actor`) or blocks on `wait_for_response`. It can kill its immediate children (`kill_actor`), and it owns `terminate` for itself with a structured outcome.

`restart_self` is the unusual one: the cortex (or a subagent) ends with *revised goals*, and the parent respawns it with the new brief. Combined with the fact that Lethe can read and modify her own source, this is the mechanism behind "propose changes to herself and restart with new logic".

## Failure and resumption

- A turn cut short by a stop reason logs a warning and leaves the partial reply in history as a **checkpoint**, not a failure — the next turn resumes from it.
- The summariser only fires above 1 500 dropped chars; below that, the loss is judged cheaper than an LLM round trip.
- `Outcome::SystemShutdown` exists because a clean process stop mid-subagent is common (service restart, machine sleep) and must be distinguishable from `failure` when the actor is restored.

## Where to change it

- **Personality** — `agent_instructions` prompt (workspace-overridable) and the `identity` block. Not code.
- **What the cortex always knows** — `build_system_prompt`; add a builder block, and decide stable vs volatile consciously.
- **Turn economics** — `MAX_TOOL_ITERATIONS`, `HISTORY_FETCH_LIMIT`, `ACTIVE_TASKS_PROMPT_LIMIT`, `MIN_DROPPED_CHARS_FOR_SUMMARY`.
- **New privileged capabilities** — a `ToolDef` with `ToolCategory::CortexOnly`. If subagents should have it too, make a second spec or use `Actor`.

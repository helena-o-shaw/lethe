# The Actor Protocol

*Registry, runtime, messages, events, persistence. `src/actor.rs`, `src/actor/{registry,runtime,persistence,helpers}.rs`.*

Every LLM worker in Lethe speaks one protocol. This document is the reference for it: the types, the state machine, the guarantees, and the places where extensions are safe.

## Two layers

| Layer | Type | Nature |
|---|---|---|
| State | `ActorRegistry` | Synchronous, in-memory `HashMap<String, Actor>` plus an event ring buffer and optional SQLite write-through. Unit-testable without a runtime. |
| Scheduling | `ActorSupervisor` + `ResidentActor` | Kameo actors. One worker per live non-principal actor, woken with `WakeActor` messages. |

The split is why `ActorRegistry` has 1 300 lines of testable logic and no `async` in its core. Any new invariant should be enforced in the registry (where it can be tested deterministically), not in the worker.

## Identity

```rust
ActorConfig { name, group, goals, model: Option<ModelTier>,
              tools, max_turns, max_messages, persistent, background }
ActorInfo   { id, name, group, goals, state, task_state, ... }
```

`id` is generated; `name` is a human label that is **not** unique — `find_by_name(name, group)` returns the first match, which is why chains append a short UUID to step names. Groups are the coarse partition: discovery, messaging and DMN uniqueness are all group-scoped. The principal is a single actor per registry, flagged `is_principal`.

## State machine

```
        spawn
          |
          v
    Initializing
          |
          v
   +--> Running <------+
   |      |            |
   |      v            |
   |   Waiting --------+   (new mail, wake)
   |      |
   +------+--> Terminated   (outcome recorded)
```

- `TaskState { planned, running, blocked, done }` is orthogonal and advisory: it is what the parent reads, not what the scheduler enforces.
- Termination *always* sets `Outcome` (`success | failure | partial | killed | max_turns | restarted | system_shutdown`). Code should never parse result text to learn the verdict.
- `restart_self` is modelled as terminate-with-`Restarted` plus a goals payload; the respawn is the parent's job.

## Messages

```rust
ActorMessage { id, sender, recipient, content, reply_to, intent, metadata, created_at }
```

`MessageIntent` is the protocol's semantics layer, and its two predicates do the real work:

- `wakes_cortex()` — false only for `info` and `message`. A subagent reporting *completion* interrupts the user-facing agent; a subagent chatting to a sibling does not.
- `is_terminal()` — `done`, `failed`, `error`, `max_turns`. Terminal intents close the loop and are what a parent awaits.

`channel()` maps an intent to a surface: `user_notify` for `alert`/`reminder`/`info`, `task_update` for terminal intents and `progress`, empty otherwise. `from_strings(channel, kind)` parses what a model actually writes, tolerating synonyms (`warning`→`alert`, `deadline`/`update_ready`→`reminder`) and defaulting to `info`.

**Adding an intent** means adding to the enum and to three matches: `wakes_cortex`, `is_terminal` (if applicable), `channel`. Forgetting `channel()` is the common bug — the message then travels but lands nowhere.

## Events

```rust
ActorEvent { id, event_type, actor_id, group, payload, created_at }
ActorEventBus { events: VecDeque (max 1 000), broadcaster: Option<broadcast::Sender> }
```

Events are append-only with a bounded ring, and the bus stays usable without a broadcaster — which is what lets CLI subcommands and tests run without a server. `set_broadcaster` is called once, after the runtime is wired.

Emitted types include `actor_spawned`, state changes, task updates, messages and `user_notify`. `src/interfaces/api.rs::actor_event_to_api` maps only the five the TUI renders (`actor.spawned`, `actor.state`, `actor.task`, `actor.message`, `actor.user_notify`); filtering there, rather than at emission, keeps the SSE stream cheap without losing events for other consumers.

Downstream, `collect_user_notifications_from_events` reads the bus and feeds the notification gate. So the event bus is not just observability — it is the transport for background actors' attempts to reach the user.

## Persistence

`ActorStore` (`src/actor/persistence.rs`) snapshots actors to SQLite. Writes are **best-effort and non-blocking**: `persist_actor` logs and continues on failure, because losing a checkpoint must never fail a turn.

What is stored: id, config, parent, principal flag, state, task state, turn count, and the last end-of-turn checkpoint. `restore_unfinished(fallback_parent)` rehydrates everything non-terminal, re-parents orphans, and injects an interruption notice. The result is that a service restart mid-task is a *pause*, not a loss.

Note the deliberate asymmetry: the principal is **not** restored from disk — a fresh principal is spawned each boot, and only its children are rehydrated. Identity comes from memory blocks, not from a snapshot.

## Runtime commands

`ActorRuntime` is the async façade over the supervisor:

```
build_system_prompt(actor_id)      build_requestable_directory(actor_id, has_agent_id)
spawn_subagent(SpawnSubagent)      execute_actor_tool(ActorToolCommand)
pop_inbox(actor_id)                task_state(actor_id)
list_actors()                      open_work_lines()
actor_info / find_by_name          active_count()
shutdown()
```

`install_turn_executor` is the dependency-injection point: the runtime does not know how to run an LLM turn, it is handed an `ActorTurnExecutor` closure by the agent. That keeps `actor/` free of `llm/` and lets tests install a fake executor that returns canned text.

`execute_actor_tool` dispatches the actor tool family (`send_message`, `spawn_actor`, …) inside the supervisor, so the registry mutation happens on the actor's own thread rather than through a shared lock.

## Invariants to preserve

1. **Registry state is authoritative; snapshots are cache.** Nothing should be recovered from SQLite that the registry does not also hold in memory.
2. **Termination sets an outcome.** A terminated actor with no outcome is a bug.
3. **`wakes_cortex` is a whitelist of interruptions.** When in doubt, do not wake.
4. **Background actors never bypass the notification gate.**
5. **Every subagent turn re-enters the host's `ToolPolicy`.** Capability escalation through delegation is the failure mode this prevents.
6. **The registry has no timers.** Time belongs to the brainstem.

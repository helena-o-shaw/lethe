# Subagents

*Delegated workers. `src/actor/registry.rs`, `src/actor/runtime.rs`, `src/tools/registry/actor_specs.rs`.*

A subagent is a full LLM worker with its own goals, tool set, mailbox and budget, spawned to do one job and then die. It is how the cortex parallelises and how it protects its own context window: a subagent that reads forty files and returns three paragraphs has saved the cortex from carrying forty files.

## What a subagent gets

`spawn_actor(name, goals, group?, tools?, model?, max_turns?)`, with defaults from `ActorConfig::new`:

| Field | Default | Notes |
|---|---|---|
| `group` | parent's group | Groups partition discovery; actors inside a group can see each other. |
| `tools` | none extra | Comma-separated names *granted on top of* the category defaults. |
| `model` | inherited (`main`) | `aux` for cheap, narrow work. |
| `max_turns` | 20 | Hard LLM-turn ceiling. |
| `max_messages` | 50 | Mailbox-and-send budget; stops a gossip loop. |
| `persistent` | false | False means: not restored after restart. |
| `background` | false | True routes its activity out of user-facing surfaces. |

The subagent's system prompt is rebuilt from the registry (`build_system_prompt`), which means it gets its **own** `<actor_context>` describing its role, parent, siblings, and the `<available_on_request>` directory — but it does *not* get the cortex's identity block in the same privileged form. It is a worker, briefed, not the person.

## The protocol

Subagents speak through six verbs, implemented as tools:

| Tool | Purpose |
|---|---|
| `send_message` | Talk to another actor: parent, child, sibling in group, or the principal. |
| `wait_for_response` | Pop the next inbox message. |
| `discover_actors` | List actors in the group, optionally including terminated ones. |
| `update_task_state` / `get_task_state` | Coarse progress: `planned/running/blocked/done` plus a note. |
| `terminate` | End with `result`, `outcome`, and optionally `files_touched`, `follow_up`. |
| `restart_self` | End with revised goals so the parent respawns with a better brief. |

`ping_actor` (parent side) returns state plus result, so a parent can poll without consuming the mailbox.

The design intent behind `update_task_state` is that a parent checking progress should not need to parse prose. `blocked` plus a note is the structured way to ask for help; a subagent that instead sends a long message asking a question costs the parent a turn to interpret it.

## Who may message whom

`ActorRegistry::can_message`:

```rust
recipient == sender.spawned_by                 // my parent
|| recipient.spawned_by == sender.id           // my child
|| same_parent(sender, recipient)              // my siblings
|| recipient.group == sender.group             // same group
|| sender.is_principal                         // the cortex may address anyone
```

That is broader than a strict tree — group membership is enough — but narrower than a free-for-all, and the principal is explicitly exempt. When adding a background actor, give it its own group if you do not want it chatting with the principal's subagents.

## Chains

`spawn_chain(steps)` runs up to `MAX_CHAIN_STEPS = 5` subagents sequentially, feeding each result into the next via the `{previous}` placeholder in the goals. Each step waits up to an hour (`STEP_WAIT_TIMEOUT`), polls every second, and gets a unique name (`step-2-a3f19c`) so retries do not collide. A chain stops at the first rejected or failed step and reports which.

Chains are the cheapest form of multi-step planning in the system: no new actor types, no shared state, just a pipeline where each stage's context is fresh. They are also deliberately bounded — five steps, sequential only.

## Lifecycle, and what happens when the process dies

```
Initializing -> Running -> Waiting -> Terminated
```

`Running` means the LLM is working; `Waiting` means it is blocked on the inbox; `Terminated` is final, with an `Outcome` recording *why*. The distinction between `Killed`, `MaxTurns`, `Failure` and `SystemShutdown` is not pedantry: `restore_unfinished` treats them differently.

At startup, after the fresh principal is spawned, every persisted non-terminal actor is rehydrated — same id, goals, turn count, task state, last end-of-turn checkpoint. Actors whose parent no longer exists are re-parented to the fallback parent. Each restored actor receives a synthetic inbox notice saying it was interrupted, so its next turn starts informed rather than confused.

`should_autocontinue_actor` is what lets a `Waiting` actor resume when new mail arrives; the Kameo worker is woken by `wake_actor` rather than polling.

## Budgets and failure

- **Turn cap** — 20 by default. Hitting it yields `Outcome::MaxTurns`, and the parent sees a `max_turns` intent message rather than silence.
- **Message cap** — 50, to stop pairwise chatter loops.
- **Error breaker** — inherited from the tool loop, so a subagent in a network outage fails fast instead of burning its turn budget on retries.
- **`kill_actor`** — a parent may kill an immediate child. `cleanup_terminated` reaps the rest.

## The `user_notify` path

A subagent's `send_message` with `channel = "user_notify"` and a suitable `kind` (`alert`, `reminder`, `info`, `message`) becomes a candidate for the user. It does *not* go straight out: the notification gate scores it, and the aux-LLM review may rewrite or drop it. This is why subagents can be trusted to report alarms without being trusted with the user's attention.

## Where to change it

- **New delegate archetypes** — a helper that spawns a configured subagent (a "researcher", a "reviewer") is just a wrapper over `spawn_actor` with a pinned tool list and prompt. Consider a prompt fragment plus a tool, not a new actor type.
- **Deeper hierarchies** — `can_message` and `get_children` already support grandchildren; the limits are budget and prompt coherence, not code.
- **Scheduling subagents** — currently they are event-driven only. See the extension ideas; the brainstem is the correct place to add a trigger.

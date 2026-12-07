# The Default Mode Network

*Quiet background reflection. `src/actor/background.rs`, `src/actor/notification.rs`.*

The DMN is the part of Lethe that thinks when nobody is talking to her. It is not a scheduler and not a transport: it is an ordinary subagent with unusual configuration, spawned on demand and kept alive for the life of the process.

## Configuration

```rust
ActorConfig::new("dmn",
  "Run quiet background reflection. Review memory, active tasks, and reminders.
   Notify the cortex only for user-relevant reminders, warnings, or concise insights.")
  .in_group(principal.group)
// model        = Aux
// max_turns    = 10_000
// persistent   = true
// background   = true
// tools        = memory_read, memory_update, archival_search,
//                conversation_search, note_search, todo_list,
//                send_message, terminate
```

Every line of that is a decision worth noticing:

- **Aux model.** Reflection is routine and frequent; spending the main model on it is waste. It also keeps reflection from competing with the user's own turns for rate limits.
- **`max_turns = 10_000`.** Subagents normally get 20. The DMN is expected to run for days, one reflection at a time, and must not die of a turn cap.
- **`persistent = true`.** It is restored after a restart rather than respawned with amnesia.
- **`background = true`.** Consumers route its activity away from user-facing surfaces. This is the flag that lets the UI ignore a DMN that is working loudly.
- **No write tools beyond `memory_update`.** It cannot run shell commands, touch files, or spawn. A reflective process with a shell is an incident waiting to happen.
- **`terminate` but not `restart_self`.** It can end itself; it cannot redefine itself.

## How it is woken

`ensure_dmn_actor` gets or creates the actor in the principal's group (one per group, not per beat). `queue_dmn_heartbeat` then sends it a formatted message:

```
[Background heartbeat]
Reflect quietly. Use user_notify only for items that deserve user attention.

Heartbeat context:
<truncated heartbeat prompt, 1200 chars>

Active reminders:
<truncated reminders, 800 chars>
```

and wakes the worker. Note the intent: `MessageIntent::Message`, which **does not wake the cortex**. The DMN talking to the cortex is not itself an interruption; only what survives the gate is.

## The gate: why a second LLM judges the first

This is the most interesting design in the codebase. A reflective agent will, left alone, produce three kinds of junk:

1. **Internal reflection** — "I notice I've been thinking about the deploy a lot" — which is not for the user.
2. **Meta-commentary** — "the DMN suggests..." — which breaks the fiction and sounds like a system log.
3. **Redundant pings** — telling the user something they were already told, because the model forgot.

Heuristics catch some of it; the aux-LLM review catches the rest. `review_notifications_with_llm` renders `notification_review.md` with the candidate and recent context, parses `{send, text}`, and may **rewrite** the text. So the gate is not just a filter — it is a translator from internal voice to user voice.

Failure defaults to drop. `collect_user_notifications_from_events` then drains surviving `user_notify` signals from the event bus, and the brainstem delivers them under the same rate limiter as heartbeat sends.

## The notification vocabulary

`NotificationSource`, `NotificationOrigin`, `NotificationCategory` in `src/actor/notification.rs` form a small ontology:

- **Source** — `brainstem` | `dmn` | `subagent` | `unknown`
- **Origin** — `startup` | `heartbeat` | `background` | `reflection` | `task`
- **Category** — `status` | `warning` | `reminder` | `update` | `insight` | `error`

Anything new that wants to reach the user should declare itself in these terms and go through the gate. Bypassing the gate is the single easiest way to make Lethe feel like a notification firehose, and it is what the architecture is most explicitly built to prevent.

## What the DMN is *not* allowed to do, and why

- **No tool calls with side effects.** Reflection that can write files produces unrequested edits at 3am.
- **No direct user messaging.** `send_message` goes to the cortex; `user_notify` goes through the gate.
- **No spawning.** A reflective agent that can spawn subagents can fork itself indefinitely.
- **No restart.** Self-modification belongs to the cortex, where a human is in the loop.

## Extension notes

The obvious directions — a second background actor for a different domain, or an "urge" system layered on the same gate — are discussed in `docs/Ideas/Extension Ideas.md`. The invariant to preserve is that the DMN's *output path* never widens: it always exits through the gate, and the gate always fails closed.

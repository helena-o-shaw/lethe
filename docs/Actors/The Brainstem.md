# The Brainstem

*The only clock in the system. `src/scheduler/brainstem.rs`, `heartbeat.rs`, `proactive.rs`.*

The brainstem exists because of a bug that no longer exists. Heartbeats used to live inside transport loops: the Telegram poller had one, the API server had another. Run both in one process and the agent woke twice an hour, with two independent rate limits and two opinions about whether the user had been disturbed recently. `src/scheduler/brainstem.rs` opens with a comment memorialising this, and the fix defines the architecture:

> This is deliberately the *only* place periodic agent activity lives.

If you find yourself adding a timer anywhere else, the correct move is a new emission kind on the brainstem.

## Shape

```rust
pub struct BrainstemHandle { sender: broadcast::Sender<BrainstemEmission> }
pub enum BrainstemEmissionKind { Proactive }
pub struct BrainstemEmission { kind, message }
```

Transports call `handle.subscribe()` and forward whatever arrives to their own clients. They have no say in *when* anything happens. Today there is one emission kind, `Proactive`; the doc comment anticipates urges, reflections and status pulses reusing the same channel — which is exactly why the enum exists rather than a bare `String`.

The main loop `run()` wakes on the heartbeat interval, trains the agent on the heartbeat prompt, and broadcasts permitted outcomes. `trigger_once()` is the same beat without the timer, for CLI use and tests.

## One beat, four stages

`beat()` (line 223) is the whole system in one function, and it is the seam to understand:

1. **Flush the outbox.** A proactive message that was rate-limited on an earlier beat gets first claim on this beat's budget — even if the beat itself ends up idle. Rate limiting is *deferral, not suppression*; the heartbeat's judgement is not thrown away.
2. **Build the prompt.** Active reminders (from todos) plus an open-work digest (unfinished subagents and todos). `open_work` in the outcome tells the host whether a "quiet but busy" agent should keep beating.
3. **Idle short-circuit.** `is_idle_tick(first_tick, use_full_context, reminders, open_work)` skips the LLM call entirely when there is genuinely nothing to think about. This is why an idle Lethe is cheap: most beats cost zero tokens.
4. **The beat turn.** One cortex call with `MessageKind::Heartbeat`, answered as JSON: `{"action":"idle"|"send","message":"..."}`. Then the DMN reflection and curator pass are queued, and their gated `user_notify` survivors are drained.

If the heartbeat says `send` and the limiter allows, `deliver()` records the text as a user-visible assistant message in history before returning it. If the limiter refuses, `state.outbox.defer(trimmed)` holds it.

## The heartbeat cadence

| Setting | Default | Meaning |
|---|---|---|
| `DEFAULT_HEARTBEAT_INTERVAL_SECONDS` | 3600 | Minimum spacing of beats. |
| `FULL_CONTEXT_INTERVAL_SECONDS` | 7200 | Every other beat gets full context rather than the lite prompt. |
| `heartbeat_interval_seconds` | config | Overrides the default. |
| `proactive_max_per_day` | config | Daily send budget. |
| `proactive_cooldown_minutes` | config | Minimum gap between sends. |

`HeartbeatState` is serialised, so elapsed idle time and the beat counter survive a restart instead of resetting to "send something immediately" on every boot.

`Heartbeat::finish_response` parses the JSON and tolerates a model that wraps it in prose or code fences (`strip_model_tags`, line 375) — a small piece of defensiveness that saves a class of silent failures.

## The proactive limiter

`ProactiveRateLimiter` (`src/scheduler/proactive.rs`) is a day-bucket counter plus a cooldown, with `allowed_at(now)`/`record_at(now)` taking an explicit clock so it is testable. `ProactiveOutbox` holds deferred messages and hands them back through `take_ready(&mut limiter)`.

The pairing is the point: a naive limiter drops messages, which means the agent noticed something important at 09:05, hit the ceiling, and forgot. Deferral preserves the observation and lets the *next* beat decide whether it is still worth saying. Anyone extending proactivity should preserve that property.

## Relationship to the DMN

The brainstem *queues* the DMN; it does not contain it. `queue_dmn_heartbeat` ensures a `dmn` actor exists in the principal's group, sends it the heartbeat context and reminders, and wakes it. The DMN runs on the **aux** model tier with `max_turns = 10_000` and `persistent = true` — it is meant to live as long as the process, drifting between reflections.

Its output never reaches the user directly. It passes the notification gate (`actor/notification.rs`), which is two-stage:

- **heuristic** — categories, sources, recency, dedupe against what was already said;
- **aux-LLM review** — `review_notifications_with_llm` renders `notification_review.md` and returns `{send, text}`, allowing a rewrite rather than a binary keep/drop.

Failures in the review call default to **drop**. That asymmetry is deliberate: silence is recoverable, leaked internal reflection is not.

## Where to change it

- **New periodic behaviour** — add a `BrainstemEmissionKind`, emit from `beat()`, let transports ignore or render it. Do not add a timer.
- **Different proactivity policy** — `ProactiveRateLimiter` and the outbox, with tests using explicit timestamps.
- **Heartbeat prompt** — `render_summary_prompt` and the heartbeat fragments in `config/prompts/`.
- **Cheaper beats** — `is_idle_tick` is the knob; broaden it carefully, since an over-eager idle check means the agent misses things.

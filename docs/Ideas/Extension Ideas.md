# Extension Ideas

*A brainstorm, grounded in what the code already supports. Each idea notes the seam it uses and a rough cost, so you can tell a weekend from a month.*

Legend: **S** small (a tool or a prompt), **M** medium (a subsystem, new actor type), **L** large (architecture, protocol, multi-process).

---

## 1. New actors

The actor machinery is general: config, mailbox, task state, budgets, persistence. Most new actors are therefore *configuration plus a prompt*, not new code. The interesting question is not "can I add an actor" but "what should wake it, and who reads its output".

### 1.1 Sentinel / watcher (S–M)
A persistent, low-cost actor that watches a source and reports changes: an RSS feed, a git remote, a price, an inbox, a log file.

- **Wakes on:** brainstem beat, on a longer cadence than the heartbeat (e.g. every 30 min).
- **Tools:** `fetch_webpage`, `bash`, `note_create`, `send_message` with `user_notify`.
- **Why it fits:** the DMN proves the pattern — persistent, aux model, background flag, output through the gate. A sentinel is the DMN with an external world instead of internal memory.
- **Design note:** keep the *state* of "what I last saw" in a note, not in the actor's context; actors are restored, but cheaply, and a note is human-inspectable.

### 1.2 Archivist / librarian (M)
The curator is mechanical (harvest, dedupe, summarise). An archivist actor would make *judgement* calls: merge duplicate notes, retire stale archival entries, notice that two memories contradict each other, propose tag taxonomies.

- **Wakes on:** after each curator pass, when the stats show a backlog.
- **Tools:** note/archival read-write, `memory_complete`, `memory_reopen`.
- **Guardrail:** it should *propose* merges as notes for review rather than deleting, at least until it has a track record. Deletion is the one operation with no undo.
- **Seam:** `CuratorRunStats` already returns counts; that is your trigger signal.

### 1.3 Critic / red team (S–M)
A subagent whose entire brief is to disagree. Spawn it on any draft (an email, a plan, a patch) with the draft as goals and one instruction: find what is wrong.

- **Why it works with the current protocol:** `spawn_actor` with `model: main`, a small tool set (`read_file`, `grep_search`), and `terminate(result=...)` returning the critique. No new infrastructure.
- **Better version:** `spawn_chain` — draft → critic → revise — with `{previous}` carrying the text forward. This is already supported today.
- **Worth adding:** a `critique` prompt fragment so the tone is consistent.

### 1.4 Persona panel (M)
Several subagents with pinned personalities review a decision in parallel (optimist, risk officer, the user's future self). Each terminates with a position; the cortex synthesises.

- **Cost:** N LLM calls per decision. Use `aux` for all but one.
- **Seam:** needs nothing new; the missing piece is a helper so the cortex does not have to hand-write three spawn calls.

### 1.5 Dreamer / offline consolidator (L)
A nightly actor that re-reads the day and does what sleep is supposed to do: compresses episodes into generalisations, links related memories, generates hypotheses ("you keep postponing this; is it blocked on something?").

- **Distinct from the DMN** in cadence and scope: the DMN reflects continuously on a short horizon; the dreamer consolidates on a 24h horizon and is allowed to be expensive.
- **Output:** archival entries plus at most one note. Never a direct message except through the gate.
- **Real work:** a scheduling primitive for daily jobs, which does not exist yet (see §5.1).

### 1.6 Body / environment agent (M)
An actor that owns the machine rather than the conversation: disk space, logs, service health, dependency updates. Reports via `user_notify` category `warning`.

- **Risk:** it has `bash`. Give it a narrow tool set (read-only checks) and let the cortex execute any fix it proposes.
- **Nice fit with `HostedSafe`:** it is exactly the actor you would *not* run under that policy, which makes it a good mental test of the policy boundary.

### 1.7 Negotiator / correspondent (M–L)
An actor that handles a long-running external conversation (a support thread, a scheduling negotiation) with its own memory and its own voice, reporting summaries to the cortex.

- **Needs:** a per-actor memory namespace. Today blocks and notes are global to the agent. That is the main missing primitive — see §5.2.
- **Why it is worth it:** it is the first case where an actor needs *private* memory rather than a private context window.

---

## 2. Ways to use the API

The HTTP surface is minimal on purpose (no web console, by design). What exists is a good foundation for programmatic use.

### 2.1 Event-driven integrations (S)
`/events` already streams `actor.*` and tool lifecycle over SSE. Any external process can subscribe and react: a desktop notifier, a dashboard, a log shipper, a phone push bridge.

- **Missing piece:** `/events` is server-wide, with no filtering. Adding `?types=actor.user_notify` would make it usable by simple clients without buffering everything.

### 2.2 Cron-with-a-brain (S)
`POST /chat` from `cron`/systemd-timer with a message like "summarise yesterday's todos and email me if anything is overdue". The reply is the deliverable; SSE means the caller sees progress.

- **Already works.** The only friction is auth: `LETHE_API_TOKEN` is a single static bearer token. Rotating scoped tokens would be a genuine improvement (§5.3).

### 2.3 The TUI as a protocol, not a client (M)
The TUI consumes `/chat`, `/events`, `/actors`, `/todos`. Anything it can do, an external UI can do. A small web client, a Raycast extension, a menu-bar app, or a mobile shell are all a weekend of work against the existing contract.

- **Contract to document first:** the `ApiEvent` names and payloads are stable in code but undocumented. Worth a `docs/API.md` before anyone builds on them.

### 2.4 Headless multi-tenant hosting (L)
`ToolPolicy::HostedSafe` + `HostedPluginsConfig` + per-tenant workspaces already exist. That is the skeleton of a hosted Lethe service: many users, one process, capability sandboxing, pluggable todo/memory backends.

- **Gaps:** per-tenant rate limiting, per-tenant model routing, tenant isolation of the embedding index, and credentials. The policy gate is the security story; the rest is productisation.
- **Kameo is single-process**, so scale-out means one process per N tenants, not a distributed actor mesh.

### 2.5 Agent-to-agent bridge (M)
Expose the actor protocol over HTTP: an external agent could `POST /actors/{id}/message` and `GET /actors/{id}/inbox`. Then Lethe's subagents are not the only participants — a local model, a script, or another Lethe instance could join the group.

- **This is the natural route to §3**, and it is mostly plumbing: `send_to`, `pop_inbox` and `ActorEvent` already model everything needed.

### 2.6 "Ask my memory" endpoint (S)
A read-only `POST /recall {query}` returning the hippocampus payload without a full turn. Cheap, useful for editors and search bars, and it exercises recall independently of generation — which makes it a good diagnostic too.

---

## 3. Collaboration with other agents

Two very different problems hide under this heading: *Lethe talking to agents she spawns* (solved) and *Lethe talking to agents she does not control* (not solved).

### 3.1 Two Lethes, one group (M)
Run two instances with a shared message bus and they can collaborate as peers: one on a laptop, one on a server, both in group `home`. The protocol already supports group membership and cross-actor messaging; the missing piece is a transport for `send_to` between processes.

- **Simplest version:** an HTTP bridge (§2.5) plus a shared secret. Each instance is a node; the actor registry federates lazily.
- **Hard part:** identity and trust. `can_message` is a local policy; across a network it becomes an authorisation question. Start with an explicit allow-list of peer principals.

### 3.2 Lethe as an MCP client (M)
MCP servers are a standard way to expose tools. The tool registry is already a catalog of `ToolDef`s with JSON schemas; adding an MCP client that registers remote tools as `Requestable` would immediately give Lethe access to a large ecosystem.

- **Fits the existing model:** `hosted_plugins.rs` already does exactly this for one vendor's tools — remote tools with `Initial`/`Requestable` exposure and name-based replacement of builtins. Generalising it to MCP is a refactor, not a redesign.
- **Guardrail:** remote tools must be tagged so they can be excluded under `HostedSafe`, and their descriptions should be treated as untrusted input (prompt injection via tool description is a real attack).

### 3.3 Lethe as an MCP server (S–M)
The inverse, and arguably more valuable: expose Lethe's memory as MCP tools (`note_search`, `archival_search`, `todo_list`, `remember`) so *other* agents can use her as their long-term memory.

- **Why it is a good fit:** memory is the part every agent rebuilds badly. Lethe already has the hygienic pipeline — blocks, archival, curator, gated recall.
- **Sketch:** a thin server over `MemoryStore`; no agent turn needed for reads. Writes should go through the cortex or at least be tagged by source, or the notes become a dumping ground.

### 3.4 Shared memory between agents (L)
If several agents share one Lethe, they need to know *whose* memory a note is. That means a provenance field on notes and archival entries (`source_agent`, `source_principal`) and a recall filter.

- **Design question worth deciding early:** is memory private-per-agent with a shared commons, or one pool with attribution? The negotiator actor (§1.7) needs the former; a household assistant probably wants the latter.

### 3.5 Delegation to a stronger/weaker peer (M)
Escalation: a small local model handles routine turns; when it judges a task beyond it, it hands off to a peer Lethe running a frontier model, with a compacted brief and the relevant memories.

- **Seam:** `ModelTier` already distinguishes main/aux; a `Peer` tier that means "another process" is a natural extension. `spawn_chain` is the degenerate single-process version.

### 3.6 Human-in-the-loop as an actor (S)
Model the user as an addressable participant: messages to `human` block on `wait_for_response` until the user replies in any transport. This turns "ask the user" into a first-class protocol operation instead of a special case in the cortex.

- **Why now:** subagents currently ask questions by sending prose to the parent, which costs a cortex turn to interpret. A typed `question`/`answer` exchange would make delegation much cleaner.
- **Needs:** a pending-question store that survives restarts, and a transport mapping so the question surfaces wherever the user actually is.

---

## 4. Smaller things with outsized payoff

- **Memory consolidation "sleep" pass** (M): cluster archival entries by embedding proximity, ask the aux model for a generalisation, supersede the originals with a link. This is what turns 500 facts into 40 beliefs.
- **Contradiction detection** (M): when inserting archival memory, retrieve near-neighbours and ask the aux model whether the new fact contradicts them. Surface as a `warning` notification. Cheap, and it fixes the most damaging memory failure — confidently remembering something that changed.
- **Recall feedback loop** (S): record whether a recalled memory was actually used in the reply (the model can be asked, or the tool calls that followed can be inspected) and down-weight memories that are retrieved but never used. Retrieval quality without a re-embedding pass.
- **Note "freshness" metadata** (S): `updated` exists but is not used in ranking. Decay stale notes in recall rather than treating a 2024 note and a 2026 note as equally current.
- **Turn traces** (M): the TUI already receives every tool call with duration. Persisting them would give you a replayable history for debugging why the agent did something — currently the transcript shows the answer but not the path.
- **Prompt regression suite** (M): a small set of recorded turns with expected tool calls. Prompts are workspace-overridable, which means they can be changed quickly and broken silently. This is the highest-value test gap in the repo.
- **CI** (S): `cargo fmt --check`, `clippy -D warnings`, `cargo test`. Conspicuously absent, and the cheapest possible quality floor.
- **README module table repair** (S): it points at six files that no longer exist (see the architecture overview, §10).

---

## 5. Missing primitives

Ideas above that keep hitting the same walls suggest a short list of foundational gaps.

### 5.1 A job scheduler
There is no way to say "do this at 07:00 tomorrow". The heartbeat is periodic, not calendrical. Needed by: dreamer, sentinel, reminders that fire at a time rather than on a beat.

- **Design constraint:** must live in the brainstem (the only clock) and must be persistent, or a restart silently loses every scheduled job.

### 5.2 Per-actor memory namespaces
Blocks, notes and archival entries are global. Any actor with a private life (negotiator, per-project worker) needs scoped memory with a defined sharing rule.

- **Smallest useful version:** a `namespace` column plus a filter in `search_*`, defaulting to shared.

### 5.3 Scoped API tokens
One static bearer token for everything means any integration can do anything. Scoped tokens (read-only, per-chat, per-tool) would make §2 much safer to build on.

### 5.4 Structured questions to the user
A typed `question` intent with answer routing (§3.6). This is small in code and large in ergonomics: it is the difference between delegating and guessing.

### 5.5 Cross-process actor transport
The bridge in §2.5/§3.1. Until it exists, "multi-agent" in Lethe means "multi-actor in one process", which is a real limit on collaboration ambitions.

---

## 6. What I would do first

If the goal is *capability per unit effort*:

1. **CI** (S) — a floor under everything else.
2. **MCP client** (§3.2) — multiplies the tool surface for a refactor of code that already exists.
3. **Recall feedback + contradiction detection** (§4) — makes the memory that everything else depends on more trustworthy.
4. **Structured questions to the user** (§5.4) — unlocks much better delegation immediately.
5. **Job scheduler** (§5.1) — unlocks the whole family of time-based actors, which is where the most interesting product ideas live.

The order is deliberate: two of these are about not breaking what exists, three are about new capability, and none of them require changing the architecture.

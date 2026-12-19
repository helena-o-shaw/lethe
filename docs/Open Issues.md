# Open issues: OAuth, shell, and CI

Every defect found while reviewing the OAuth client and while getting a test
suite to run in CI, with the line that is wrong, a way to reproduce it, and the
shape of the fix. Written so the work can be picked up without the original
conversation.

**Reviewed at:** `15b53b5` (`main`). Line numbers are as of that commit.
**Nothing on `main` is fixed yet.** Where a branch already exists it is named.

| Id | Area | Severity | Status |
|----|------|----------|--------|
| H1 | OAuth refresh not serialised | high | open |
| H2 | Token files written non-atomically | high | open |
| H3 | Anthropic stream returns `Ok` on error/truncation | high | open |
| H4 | Mid-stream failure retries the whole request | high | open |
| H5 | `truncate_*` panics on multi-byte UTF-8 | high | fix in PR #8 |
| S1 | Backgrounded child hangs a foreground command | high | fix in PR #11 |
| S2 | Refusal lost to a connection reset | medium | fix in PR #11 |
| C1 | Suite hangs under CI timeouts | high | workflow in PR #9 |

Sections: [How to run things](#how-to-run-things) ·
[OAuth high](#oauth--high-severity) ·
[OAuth medium](#oauth--medium-severity) ·
[OAuth low](#oauth--low-severity) ·
[Shell and agent id](#shell-and-agent-id) ·
[CI](#ci) ·
[Unexplained](#still-unexplained) ·
[Order of work](#suggested-order-of-work)

---

## How to run things

The suite is 364 tests and takes about 8 seconds when nothing is stuck. It
needs a normal machine: the build takes roughly 1 GB of RAM and a few hundred
MB of disk. (The machine this was written on has 491 MB of memory and is over
its disk quota, so nothing below could be run there after the first pass.)

```bash
cargo nextest run                      # the whole suite, ~8 s
cargo nextest run --profile ci         # the CI profile (60 s per-test kill)
cargo nextest run -E 'test(name)'      # one test
cargo test --lib name                  # same, without nextest
```

`cargo nextest` is a hard dependency for CI (not for this document): `cargo
test` has no per-test timeout, so a single blocking test takes the whole job
down without naming itself.

To reproduce the OAuth findings you need a mock HTTP server. `wiremock` is the
obvious choice; the shapes below are written against it.

---

## OAuth — high severity

### H1. Token refresh is not serialised — a rotating refresh token can be lost

**Where:** `src/llm/openai_oauth.rs:412` (`ensure_access`); mirrored at
`src/llm/client.rs:1015`.

The refresh path takes the token lock, decides a refresh is needed, clones the
refresh token and **drops the lock before the HTTP call**:

```rust
let refresh_token = {
    let tokens = self.tokens.lock().await;
    if tokens.env_access_token || !tokens.needs_refresh() { return Ok(()); }
    tokens.refresh_token.clone()        // lock released here
};
```

Two concurrent turns that both start after expiry see `needs_refresh() == true`
and both POST a refresh with the same old token. The `request_gate` semaphore
does not help: `ensure_access()` is called *before* `acquire()`
(`openai_oauth.rs:190` / `:323`, gate taken at `:210` / `:338`), so the gate
only serialises the chat call.

OpenAI rotates refresh tokens: the first refresh invalidates the token the
second is using. The loser gets `invalid_grant`, classified `Other` and so
**not retried** — that turn dies with an auth error. If the loser's write lands
last, the file keeps a token the server has already retired: a permanent
logout.

**How to reproduce.** Build the client against a wiremock token endpoint that
rotates: on each POST, return a new `refresh_token` and answer a second POST of
the same token with `400 {"error":"invalid_grant"}`. Set `expires_at` in the
past in the token file, then:

```rust
let a = tokio::spawn(client.ensure_access());   // or two chat calls
let b = tokio::spawn(client.ensure_access());
let _ = tokio::join!(a, b);
// assert: token endpoint hit once, both Ok
```

On `main` both requests go out and one fails.

A second, file-level version: run two processes (TUI plus `lethe service`)
against the same token file with rotation on. Whichever refreshes second holds
a dead token.

**Suggested fix.** Single-flight the refresh: a `tokio::sync::Mutex<()>`
(`refresh_lock`) held across the HTTP call, with `needs_refresh()` re-checked
after acquiring it. That collapses N concurrent refreshes into one. For the
cross-process case, take a file lock (or an advisory lock file) and re-read the
token file before refreshing.

### H2. Token files are written non-atomically

**Where:** `src/llm/openai_oauth.rs:1328`, `src/llm/client.rs:1520`.

```rust
fs::write(path, text)?;
fs::set_permissions(path, ...)?;
```

`fs::write` truncates first. A crash, a kill, or a full disk mid-write leaves a
truncated JSON file; `read_*_oauth_tokens` then fails, returns `None`, and
`from_env()` silently returns `None` — the client disappears and calls fail
without an explanation. Because the file holds a rotating refresh token, a lost
write is a permanent logout (it compounds H1).

There is also a window between create and `chmod` where the file has the umask
permissions, typically 0644.

**How to reproduce.** Make the token file's directory read-only, or fill the
disk, and call a path that refreshes: observe the truncated file and the silent
`None` on the next start. A deterministic version: unit-test the writer and
assert the destination is never observed as partial (write to a temp path in
the same directory, then `rename` — a concurrent reader should see either the
old file or the new one, never half).

**Suggested fix.** Copy `write_env_atomically` (`src/llm/oauth_env.rs:382`):
write to a temp file in the same directory, create it with mode 0600
(`OpenOptionsExt::mode(0o600)`), then `rename` it into place. It is exactly the
pattern the `.env` writer already uses.

### H3. The Anthropic stream returns success on a truncated or errored stream

**Where:** `src/llm/client.rs:2103` (`"error" => tracing::warn!`),
`src/llm/client.rs:2155` (`into_response`).

1. An `error` SSE frame (Anthropic sends these for overload, invalid request,
   context overflow) is logged at warn and **ignored**. No error is recorded.
2. `AnthropicStreamState` tracks `done` on `message_stop`, but `into_response()`
   never reads it. A stream that ends after `error`, or a connection that closes
   cleanly mid-message, yields `Ok(ChatResponse)` with whatever text arrived.

The agent receives a partial reply as if it were complete and continues the
turn from it. The OpenAI path at least errors (`openai_oauth.rs:941`).

**How to reproduce.** Wiremock an SSE response that emits one text delta and
then `event: error` with
`data: {"type":"error","error":{"type":"overloaded_error"}}`, and no
`message_stop`. Assert the call is an `Err`:

```rust
let r = client.call_messages_stream(...).await;
assert!(r.is_err(), "stream ending in error must not be Ok");
```

On `main` this returns `Ok` with the partial text.

**Suggested fix.** Store the error text on `AnthropicStreamState` and fail in
`into_response`; treat `!done` (with no known `stop_reason`) as an error too.

### H4. A mid-stream failure retries the whole request, duplicating the text

**Where:** `src/llm/openai_oauth.rs:173`, `src/llm/client.rs:775`.

```rust
match self.call_messages_stream(...).await {
    Ok(r) => Ok(r),
    Err(OpenAiOAuthError::RateLimited { .. } | OpenAiOAuthError::Transient { .. }) => {
        let response = self.exec_chat_request(model, request, options).await?;
        if let Some(text) = response.first_text() { on_delta(text); }   // re-emits everything
```

The stated intent (and the comment at `client.rs:777`) is to fall back only for
*pre-stream* failures — but `Transient` is also produced by `stream decode
failed` (`openai_oauth.rs:388`, `client.rs:997`), i.e. after deltas have
already been shown. The fallback then re-runs the request and pushes the whole
text through `on_delta` a second time. In the TUI the answer is printed twice;
in Telegram it can be two messages. The genai path gets this right
(`client.rs:473`: mid-stream errors surface, and are not retried).

**How to reproduce.** Wiremock an SSE response that sends one
`response.output_text.delta` then aborts the connection. Collect `on_delta`
calls; on `main` you get the first delta, then the full text from the fallback.

**Suggested fix.** Split the error type into `PreStreamTransient` and
`MidStream`, and retry only the former. The non-streaming path already knows
which side of the stream the failure happened; the type just doesn't say so.

### H5. `truncate_*` panics on multi-byte UTF-8

**Where:** `src/llm/client.rs:1559`, `src/llm/openai_oauth.rs:1620` and
`:1630`, `src/llm/anthropic_oauth.rs:251`.

```rust
if text.len() <= MAX { return text.to_string(); }
format!("{}...", &text[..MAX])     // byte slice — panics if MAX splits a char
```

`len()` is bytes and `[..MAX]` panics when byte 500 (or 4000) lands inside a
multi-byte character. These run on **provider response bodies** — exactly the
strings that contain echoed user text, emoji, or non-English error messages. The
panic is inside a Tokio task, so the turn dies and can take the actor with it.

**How to reproduce.**

```rust
#[test]
fn truncate_error_is_utf8_safe() {
    let text = "é".repeat(400);          // 800 bytes; byte 500 splits a char
    let out = crate::llm::client::truncate_error(&text);
    assert!(out.ends_with("..."));
}
```

On `main`: `byte index 500 is not a char boundary; it is inside 'é'`.

**Suggested fix.** `text.floor_char_boundary(MAX)` (stable since 1.80), or a
`char_indices`-based cut. Four call sites; one shared helper removes the
duplication too (the functions are byte-identical apart from `MAX`).

**Proposed in PR #8** (`fix/utf8-safe-error-truncation`): one `llm::truncate`
helper plus tests.

---

## OAuth — medium severity

### M1. Body trimming can orphan a tool call from its output

`openai_oauth.rs:562` (`trim_openai_input_items`). Items are dropped from the
front until the body fits in 500 KB; the loop only requires the new first item
to have a `role`, so it can stop right after deleting a `function_call`,
leaving its `function_call_output` at the head — which the Responses API
rejects with a 400. Reproduce: build an input with a `function_call` followed
by `function_call_output` at the front and call the trimmer. Fix: trim in whole
turn-pairs and never start the array with a `function_call_output`.

### M2. `response.incomplete` is treated as a hard failure

`openai_oauth.rs:941`. Only `response.completed` sets `done`, so a response
cut off by `max_output_tokens` returns "stream ended before completion" after
the user has already seen the partial text. Reproduce: SSE with
`response.incomplete` and `incomplete_details.reason = "max_output_tokens"`.
Fix: accept it, map to `stop_reason`, return the partial content.

### M3. Panic on a malformed `Retry-After`

`client.rs:1544`, `openai_oauth.rs:1601`:
`.parse::<f64>().ok().map(Duration::from_secs_f64)` panics on negative or NaN;
`Instant::now() + wait` panics on overflow. The header is provider- or
proxy-controlled. Reproduce: respond `429` with `Retry-After: -1`. Fix: parse
`u64` seconds (or an HTTP date) and clamp.

### M4. An unusable OAuth token is preferred over a working API key

`client.rs:1392` / `:1414` (`should_use_*_oauth`). Routing is by config and
`*_oauth_available()` only checks for a non-empty `access_token`. An expired
token with no refresh token, or a revoked grant, sends every call to OAuth,
gets a 401, is classified `Other`, and never falls back to the API key.
Reproduce: put an expired access token and no refresh token in the token file,
set `OPENAI_API_KEY` in `.env`, call. Fix: treat unusable credentials as a
reason to fall through, and say "run `lethe login openai`".

### M5. `ChatOptions` is silently discarded on the OpenAI OAuth path

`openai_oauth.rs:584` (`fn openai_responses_body(model, request, _options)`).
`max_tokens` is dropped deliberately and documented; `temperature` is dropped
too and nothing says so. A configured `LLM_MAX_OUTPUT_TOKENS` or temperature
appears honoured and is not. Fix: log it once at startup.

### M6. A failed token write fails an otherwise successful refresh

`openai_oauth.rs:485`, `client.rs:1084`. `write_*_oauth_tokens(...)?` makes a
working session die because a cache write failed. Fix: log and continue.

### M7. `unwrap()` on a header built from a user-supplied token

`client.rs:2296`: `format!("Bearer {access_token}").parse().unwrap()`. A token
with a newline or a stray `\r` — easy to get from `ANTHROPIC_AUTH_TOKEN` —
panics. The OpenAI path already does this safely (`openai_oauth.rs:525`).
Reproduce: `ANTHROPIC_AUTH_TOKEN=$'abc\ndef'`.

### M8. Device-flow polling treats `429 slow_down` as fatal

`openai_oauth.rs:1489` (`poll_for_authorization_code`): only 403/404 mean
"pending". The device-flow spec says `429` / `slow_down` means "wait longer and
keep polling", so today one rate-limited poll aborts the login. Fix: honour
`interval` and continue.

---

## OAuth — low severity

- **L1 `stop_reason` is never set** (`client.rs:2190`, `openai_oauth.rs:1233`).
  Nothing consumes it today; it is the place where M2 and H3 should surface.
- **L2 `chatgpt-account-id` falls back to `organizations[0].id`**
  (`openai_oauth.rs:1270`). An org id is not an account id; failing clearly
  beats sending a plausible wrong header.
- **L3 OAuth streaming calls are never logged** to `logs/llm` (only the
  non-streaming paths do), so a streamed turn is blind in the logs.
- **L4 `iter_sse_events` requires `"data: "` with a space**
  (`openai_oauth.rs:787`); legal SSE is `data:` with an optional space. A proxy
  that re-serialises without the space yields zero events.
- **L5 duplicated stream aggregation**: `OpenAiStreamState` (`:833`) and
  `parse_streamed_response` (`:987`) implement the same merge twice and have
  already drifted.
- **L6 `trim_openai_input_items` re-serialises the whole body on every
  iteration** (`:562`) — O(n²) on a 500 KB body.
- **L7 PKCE `state` is the code verifier and is never checked on return**
  (`anthropic_oauth.rs:120`). Matches upstream, but the verifier travels in the
  URL and `state` gives no CSRF protection. Worth a comment saying so.
- **L8 `SCOPES` includes `org:create_api_key`** (`anthropic_oauth.rs:32`) — a
  write scope the inference path never needs.
- **L9 no tests for any of the above**: `ensure_access`, refresh failure
  handling, stream teardown and trimming have none. Two wiremock tests aimed at
  H1 and H3 would have caught two of the five highs.

---

## Shell and agent id

### S1. A backgrounded child hangs a foreground command

**Where:** `src/tools/shell.rs:334-352` (the `kill_process_group` /
`join_reader` pair).

`run_foreground` kills the process group and then joins a reader thread per
pipe. The join assumes the kill closed the write ends, but the kill is
best-effort — it depends on `setpgid` having been reached and on `/bin/kill`
resolving. When it misses, the join waits as long as the backgrounded child
lives. `echo hi; sleep 30 &` never returns.

**How to reproduce.**

```bash
cargo nextest run -E 'test(foreground_does_not_hang_on_backgrounded_child)'
```

On `main` the test **passes, but takes about 30 seconds** — it blocks until
`sleep 30` dies. It should return at the tool's timeout (10 s here), or
immediately after the shell exits. A larger sleep (`sleep 3600 &`) hangs for an
hour.

**Suggested fix (in PR #11).** Stream pipe lines back over a channel as they
arrive and stop waiting `PIPE_DRAIN_GRACE` (500 ms) after the process exits.
Lines must stream rather than be batched at EOF, because EOF is the thing that
never arrives: batching loses the output the command actually produced (the
first attempt at this fix lost `hi`).

### S2. A refusal is lost to a connection reset

**Where:** `src/agent_id/secure_prompt.rs:252` (`handle_conn`).

On an unauthorised peer the server writes a 403 and drops the socket while the
client is still sending. Closing a socket with unread bytes queued sends RST,
and RST can discard the response just written, so the client sees a connection
reset instead of its 403.

**How to reproduce.**

```bash
cargo nextest run -E 'test(unauthorized_peer_is_refused)'
```

It is a race; run it in a loop (`for i in $(seq 50); do ...; done`) — on
`main` it fails intermittently. Fix (PR #11): after writing the 403, drain the
request (bounded, 500 ms) before dropping the socket.

---

## CI

### C1. The test suite hangs under the wrong per-test timeout

The repo had no test workflow. Adding one (PR #9, `.github/workflows/ci.yml`)
turned up a hang that predates it, and a trap in how it was measured.

What happens: with a nextest per-test kill below the suite's real worst case
(the background-shell tests legitimately run a 10 s budget with a backgrounded
`sleep 30`), nextest SIGKILLs the test mid-flight. The killed test's children
survive as orphans and keep the inherited stdout pipe open; nextest blocks
reading that pipe, and **no timeout above it fires**. All four shards sat in
`Test` for 45+ minutes and were cancelled with no log uploaded.

**How to reproduce locally.**

```bash
# 1. the kill is too early: watch a shard stall
cargo nextest run --profile ci
# with a slow-timeout low enough to kill during sleep 30 (10s does it)

# 2. prove the orphan holds the pipe
bash -c 'sleep 300 &' | cat       # cat never returns
```

**What the workflow does about it.**

- `profile.ci` kills at 60 s (30 s warn × 2), comfortably above the slowest
  legitimate test.
- The `Test` step writes to a file, never a pipe or `tee` — a file cannot be
  held open by an orphan.
- GitHub's own step `timeout-minutes` is the only kill, deliberately: the
  three hand-rolled watchdogs tried before it all outlived their own timeout.
- Inputs (`SHARD`, `BINARIES`) arrive through `env`, never textual `${{ }}`
  substitution — a filter containing `(` is a bash parse error before a test
  runs.
- An `always()` artifact upload, so a timed-out step still hands back the log.
- A manual `shard` input: `0` runs the whole suite unpartitioned; `1-4` runs
  one quarter. `binaries` is passed to nextest as a filter expression.

**How to run the full suite the way CI does, locally:**

```bash
cargo nextest run --locked --profile ci --no-fail-fast
```

---

## Still unexplained

One thing from the last day of work does not fit. With the shell fix applied,
one run of the workflow completed the whole suite in **7.9 s (364/364)**; a
later run of *byte-identical* content (verified by diff of `shell.rs`,
`secure_prompt.rs`, `nextest.toml`, `ci.yml`) sat in `Test` for over 20
minutes with no artifact and no step-timeout firing. So either the hang recurs
for a second reason, or the step timeout itself is unreliable.

What is needed: the log of a stuck run (the artifact upload now covers this),
and a loop on a machine with enough disk — roughly `for i in $(seq 30); do
cargo nextest run --profile ci; done` — to put a rate on it. A single green
run does not close this.

---

## Suggested order of work

1. **H5** — the fix is written (PR #8); merge after review.
2. **S1 / S2** — the fix is written (PR #11); the only one with real user
   impact on `main` today.
3. **H2** — copy `write_env_atomically`; small and mechanical.
4. **H1** — needs care; the one most likely hurting in production.
5. **H4, then H3** — split the error type, then make `done`/`error`
   authoritative.
6. **M1, M2** — trimming and `response.incomplete`.
7. **L9** — wiremock tests over 1–5.

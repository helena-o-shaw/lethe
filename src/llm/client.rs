use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use chrono::Utc;
use eventsource_stream::Eventsource;
use futures_util::StreamExt;
use genai::Client;
use genai::adapter::AdapterKind;
use genai::chat::{
    BinarySource, CacheControl, ChatMessage, ChatOptions, ChatRequest, ChatResponse, ChatRole,
    ChatStreamEvent, ContentPart, MessageContent, PromptTokensDetails, ToolCall, ToolResponse,
    Usage,
};
use genai::resolver::{AuthData, Endpoint, ServiceTargetResolver};
use genai::{ModelIden, ServiceTarget};
use reqwest::StatusCode;
use reqwest::header::HeaderMap;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use thiserror::Error;
use tokio::sync::{Mutex, Semaphore};

/// Callback for streamed assistant text. Invoked once per chunk in the
/// order the provider emits them; chunks may be a single token or
/// several. Implementations must be cheap and non-blocking.
pub type DeltaCallback<'a> = &'a (dyn Fn(&str) + Send + Sync);

use crate::config::Settings;

const OPENROUTER_ENDPOINT: &str = "https://openrouter.ai/api/v1/";
const OPENAI_ENDPOINT: &str = "https://api.openai.com/v1/";
const ANTHROPIC_ENDPOINT: &str = "https://api.anthropic.com/v1/";
const OPENCODE_GO_ENDPOINT: &str = "https://opencode.ai/zen/go/v1/";
pub(crate) const ANTHROPIC_OAUTH_TOKEN_URL: &str = "https://console.anthropic.com/v1/oauth/token";
const ANTHROPIC_MESSAGES_URL: &str = "https://api.anthropic.com/v1/messages";
pub(crate) const ANTHROPIC_OAUTH_CLIENT_ID: &str = "9d1c250a-e61b-44d9-88ed-5944d1962f5e";
const CLAUDE_CODE_VERSION: &str = "2.1.117";
const CLAUDE_CODE_SALT: &str = "59cf53e54c78";
static LLM_DEBUG_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LlmRole {
    System,
    User,
    Assistant,
}

/// Cache hint that survives the LlmMessage abstraction. Mirrors the subset of
/// genai's CacheControl we actually use. Mapped at the boundary in
/// `into_chat_message`. Other providers ignore the hint.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheHint {
    /// Standard 5-minute ephemeral cache. Use for content that may shift
    /// turn-to-turn but should still cache for quick follow-ups.
    Ephemeral,
    /// 1-hour extended cache (Anthropic `{type: ephemeral, ttl: "1h"}`,
    /// via our vendored genai patch). Use for the long-stable prefix
    /// (identity, persona, instructions) so it survives gaps between user
    /// replies on an always-on assistant.
    Persistent,
}

/// A tool call recorded earlier (either in this turn's iterations or in a
/// previous turn loaded from history). Carries the id we use to pair with
/// the matching tool response when sending the next request.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HistoricalToolCall {
    pub call_id: String,
    pub fn_name: String,
    pub fn_arguments: serde_json::Value,
    /// Reasoning continuation data emitted by thinking-capable models.
    /// Round-tripped so multi-turn tool chains preserve
    /// the model's internal reasoning state. `None` for providers that
    /// don't use this mechanism.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_signatures: Option<Vec<String>>,
}

/// Tool result associated with a previously emitted tool_use_id.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HistoricalToolResponse {
    pub call_id: String,
    pub content: String,
    /// Persistent message id of the tool result row, when known. Lets us
    /// archive the full text and leave a `conversation_get(message_id=...)`
    /// reference that the agent can resolve back to the original payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_message_id: Option<String>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LlmMessage {
    pub role: LlmRole,
    pub content: String,
    #[serde(default)]
    pub attachments: Vec<LlmAttachment>,
    /// Tool calls emitted by an assistant message. Empty for plain replies.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<HistoricalToolCall>,
    /// Tool results returned to the model. Carried on a user-role message so
    /// the wire format (Anthropic `tool_result` blocks / OpenAI `tool` role)
    /// pairs correctly with the preceding assistant message's tool_use blocks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_responses: Vec<HistoricalToolResponse>,
    /// Per-message cache hint. Set on system messages we want to mark as a
    /// cache breakpoint; ignored by providers that don't support caching.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheHint>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LlmAttachment {
    pub content_type: String,
    pub base64_content: String,
    pub name: Option<String>,
}

impl LlmMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: LlmRole::System,
            content: content.into(),
            attachments: vec![],
            tool_calls: vec![],
            tool_responses: vec![],
            cache_control: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: LlmRole::User,
            content: content.into(),
            attachments: vec![],
            tool_calls: vec![],
            tool_responses: vec![],
            cache_control: None,
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: LlmRole::Assistant,
            content: content.into(),
            attachments: vec![],
            tool_calls: vec![],
            tool_responses: vec![],
            cache_control: None,
        }
    }

    pub fn user_with_attachments(
        content: impl Into<String>,
        attachments: Vec<LlmAttachment>,
    ) -> Self {
        Self {
            role: LlmRole::User,
            content: content.into(),
            attachments,
            tool_calls: vec![],
            tool_responses: vec![],
            cache_control: None,
        }
    }

    /// Assistant message that emitted tool calls. `content` is the
    /// accompanying text (often empty when the model went straight to tools).
    pub fn assistant_with_tool_calls(
        content: impl Into<String>,
        tool_calls: Vec<HistoricalToolCall>,
    ) -> Self {
        Self {
            role: LlmRole::Assistant,
            content: content.into(),
            attachments: vec![],
            tool_calls,
            tool_responses: vec![],
            cache_control: None,
        }
    }

    /// User-role message carrying tool results that follow an
    /// `assistant_with_tool_calls`. Anthropic and OpenAI both expect tool
    /// results paired with their tool_use_id; the user role is the wrapper.
    pub fn tool_results(tool_responses: Vec<HistoricalToolResponse>) -> Self {
        Self {
            role: LlmRole::User,
            content: String::new(),
            attachments: vec![],
            tool_calls: vec![],
            tool_responses,
            cache_control: None,
        }
    }

    pub fn with_cache_control(mut self, hint: CacheHint) -> Self {
        self.cache_control = Some(hint);
        self
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LlmRouterConfig {
    pub model: String,
    pub aux_model: String,
    /// Optional dedicated model for tool chains. Empty = no mid-turn switch.
    pub tool_model: String,
    pub provider: String,
    pub api_base: String,
    pub max_output_tokens: u32,
    pub temperature_millidegrees: u32,
    auth: RouterAuth,
}

#[derive(Clone, Default, Eq, PartialEq)]
struct RouterAuth {
    openai_api_key: String,
    openrouter_api_key: String,
    opencode_go_api_key: String,
}

impl RouterAuth {
    fn from_settings(settings: &Settings) -> Self {
        Self {
            openai_api_key: settings.llm.openai_api_key.clone(),
            openrouter_api_key: settings.llm.openrouter_api_key.clone(),
            opencode_go_api_key: settings.llm.opencode_go_api_key.clone(),
        }
    }

    fn key_for_env(&self, env_name: &str) -> Option<&str> {
        let key = match env_name {
            "OPENAI_API_KEY" => &self.openai_api_key,
            "OPENROUTER_API_KEY" => &self.openrouter_api_key,
            "OPENCODE_GO_API_KEY" => &self.opencode_go_api_key,
            _ => return None,
        };
        let key = key.trim();
        (!key.is_empty()).then_some(key)
    }
}

impl std::fmt::Debug for RouterAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RouterAuth(REDACTED)")
    }
}

impl LlmRouterConfig {
    pub fn from_settings(settings: &Settings) -> Self {
        Self {
            model: settings.llm.llm_model.clone(),
            aux_model: settings.effective_aux_model().to_string(),
            tool_model: settings.effective_tool_model().to_string(),
            provider: settings.llm.llm_provider.clone(),
            api_base: settings.llm.llm_api_base.clone(),
            max_output_tokens: settings.llm.llm_max_output,
            temperature_millidegrees: 700,
            auth: RouterAuth::from_settings(settings),
        }
    }

    pub fn model_for(&self, use_aux: bool) -> &str {
        if use_aux && !self.aux_model.trim().is_empty() {
            &self.aux_model
        } else {
            &self.model
        }
    }

    /// The dedicated tool-chain model id (may be empty).
    pub fn tool_model(&self) -> &str {
        self.tool_model.trim()
    }

    /// Whether a dedicated tool-chain model is configured and actually differs
    /// from the primary model (otherwise switching to it would be a no-op).
    pub fn has_tool_model(&self) -> bool {
        let tool = self.tool_model.trim();
        !tool.is_empty() && tool != self.model.trim()
    }

    /// Chat options for a specific model. Takes the model rather than reading
    /// `self.model` because a turn may run on the aux or tool model instead.
    pub fn chat_options(&self, model: &str) -> ChatOptions {
        let options = ChatOptions::default().with_max_tokens(self.max_output_tokens);
        if rejects_sampling_params(model) {
            return options;
        }
        options.with_temperature(self.temperature_millidegrees as f64 / 1000.0)
    }
}

/// OpenAI's GPT-5 and GPT-6 reasoning families. Chat variants are excluded.
fn is_gpt_reasoning(model_name: &str) -> bool {
    let name = model_name.trim();
    (name.starts_with("gpt-5") || name.starts_with("gpt-6"))
        && !name.starts_with("gpt-5-chat")
        && !name.starts_with("gpt-6-chat")
}

/// The o-series: `o1`, `o3-mini`, `o4-mini`, … but not `olive` or `o200k`.
fn is_o_series(model_name: &str) -> bool {
    let bytes = model_name.trim().as_bytes();
    matches!(bytes, [b'o', digit, ..] if digit.is_ascii_digit())
        && (bytes.len() == 2 || bytes[2] == b'-' || bytes[2] == b'.')
}

/// Whether `model` rejects a non-default `temperature`/`top_p`.
///
/// OpenAI's reasoning models accept only the default sampling params and 400 on
/// anything else — on Chat Completions and the Responses API alike. This is why
/// the option is dropped here rather than inside the genai adapter: silently
/// swapping a caller's 0.7 for the default is the adapter lying about what it
/// sent, and only the caller knows the request is headed somewhere that cannot
/// honour it.
///
/// GPT-6 relays using the Responses API also need this restriction.
fn rejects_sampling_params(model: &str) -> bool {
    let name = model.trim();
    let name = name
        .strip_prefix("openai/")
        .or_else(|| name.strip_prefix("openrouter/openai/"))
        .or_else(|| name.strip_prefix("opencode-go/"))
        .unwrap_or(name);
    let claude = model
        .trim()
        .strip_prefix("anthropic/")
        .or_else(|| model.trim().strip_prefix("openrouter/anthropic/"))
        .unwrap_or(model.trim());
    if claude.starts_with("claude-opus-5")
        || claude.starts_with("claude-fable-5")
        || claude.starts_with("claude-sonnet-5")
        || claude.starts_with("claude-opus-4-7")
        || claude.starts_with("claude-opus-4-8")
    {
        return true;
    }
    if name.contains('/') {
        return false;
    }
    is_gpt_reasoning(name) || is_o_series(name)
}

#[derive(Clone)]
pub struct LlmRouter {
    client: Client,
    config: LlmRouterConfig,
    anthropic_oauth: Option<AnthropicOAuthClient>,
    openai_oauth: Option<crate::llm::openai_oauth::OpenAiOAuthClient>,
}

impl LlmRouter {
    pub fn new(config: LlmRouterConfig) -> Self {
        let client = build_client(&config);
        // A configured API base is an explicit OpenAI-compatible endpoint, so
        // subscription OAuth tokens must not take part. Skipping the lookup also
        // keeps custom-endpoint tests independent of local OAuth state.
        let (anthropic_oauth, openai_oauth) = if normalize_api_base(&config.api_base).is_some() {
            (None, None)
        } else {
            (
                AnthropicOAuthClient::from_env(),
                crate::llm::openai_oauth::OpenAiOAuthClient::from_env(),
            )
        };
        Self {
            client,
            config,
            anthropic_oauth,
            openai_oauth,
        }
    }

    pub fn config(&self) -> &LlmRouterConfig {
        &self.config
    }

    pub async fn complete(&self, messages: Vec<LlmMessage>, use_aux: bool) -> Result<String> {
        let response = self
            .exec_chat_request(build_chat_request(messages), use_aux)
            .await?;

        Ok(response.into_first_text().unwrap_or_default())
    }

    /// Streaming variant of `exec_chat_request`. Calls `on_delta` for each
    /// assistant text chunk as it arrives, then returns the complete
    /// `ChatResponse` (with any tool calls) once the stream finishes.
    ///
    /// Streams on Anthropic OAuth (`content_block_delta`/`text_delta`) and
    /// OpenAI OAuth (`response.output_text.delta`). The genai-native path
    /// falls back to non-streaming with a single replay delta, so clients
    /// still receive the text via the same channel.
    pub async fn exec_chat_request_stream(
        &self,
        request: ChatRequest,
        use_aux: bool,
        on_delta: DeltaCallback<'_>,
        on_reasoning: Option<DeltaCallback<'_>>,
    ) -> Result<ChatResponse> {
        let model = self.config.model_for(use_aux).to_string();
        self.exec_chat_request_stream_with_model(request, &model, on_delta, on_reasoning)
            .await
    }

    /// Like [`Self::exec_chat_request_stream`] but with an explicit model id,
    /// used by the agent loop's dynamic tool-model router so a single turn can
    /// switch models mid-flight.
    pub async fn exec_chat_request_stream_with_model(
        &self,
        request: ChatRequest,
        model: &str,
        on_delta: DeltaCallback<'_>,
        on_reasoning: Option<DeltaCallback<'_>>,
    ) -> Result<ChatResponse> {
        let model = model.trim();
        if model.is_empty() {
            bail!("LLM_MODEL is not set.");
        }
        let use_aux = model != self.config.model.trim();
        let options = self.config.chat_options(model);
        if let Some(oauth) = &self.openai_oauth
            && should_use_openai_oauth(model, &self.config)
        {
            return oauth
                .exec_chat_request_stream(model, request, &options, on_delta)
                .await
                .with_context(|| format!("LLM streaming chat request failed for model {model}"));
        }
        if let Some(oauth) = &self.anthropic_oauth
            && should_use_anthropic_oauth(model, &self.config)
        {
            return oauth
                .exec_chat_request_stream(model, request, &options, on_delta)
                .await
                .with_context(|| format!("LLM streaming chat request failed for model {model}"));
        }
        // genai-native path (OpenAI-compatible providers, incl. OpenRouter): stream
        // through the genai client so assistant text reaches `on_delta` token-by-token.
        // We turn on the StreamEnd captures so that, once the stream finishes, we can
        // rebuild the same ChatResponse (text + tool calls + usage) the non-streaming
        // path would have returned — the rest of the agent loop is unchanged.
        let options = options
            .with_capture_content(true)
            .with_capture_tool_calls(true)
            .with_capture_usage(true)
            .with_capture_reasoning_content(true);
        let request_log =
            llm_debug_request_payload("genai-stream", model, use_aux, &request, &options);
        let stream_response = match self
            .client
            .exec_chat_stream(model, request.clone(), Some(&options))
            .await
        {
            Ok(response) => response,
            Err(error) => {
                // Pre-stream failure (network / rate-limit blip before any bytes
                // arrived): fall back to the non-streaming path so the user still
                // gets the reply, surfaced via a single delta.
                let error = anyhow::Error::new(error).context(format!(
                    "LLM streaming chat request failed for model {model}"
                ));
                let error_class = classify_error(&error);
                tracing::warn!(
                    model = %model,
                    error_class = error_class.as_str(),
                    "LLM stream request failed before streaming; retrying without streaming"
                );
                log_llm_interaction(
                    "chat_stream_error",
                    model,
                    request_log,
                    json!({ "ok": false, "error_class": error_class.as_str() }),
                );
                let response = self.exec_chat_request_with_model(request, model).await?;
                if let Some(text) = response.first_text() {
                    on_delta(text);
                }
                return Ok(response);
            }
        };

        let model_iden = stream_response.model_iden.clone();
        let mut stream = stream_response.stream;
        let mut captured_content: Option<MessageContent> = None;
        let mut captured_usage: Option<Usage> = None;
        let mut reasoning_content: Option<String> = None;
        let mut stream_error: Option<anyhow::Error> = None;
        let mut emitted_text_delta = false;
        while let Some(event) = stream.next().await {
            match event {
                Ok(ChatStreamEvent::Chunk(chunk)) => {
                    if !chunk.content.is_empty() {
                        emitted_text_delta = true;
                        on_delta(&chunk.content);
                    }
                }
                Ok(ChatStreamEvent::ReasoningChunk(chunk)) => {
                    // Stream thinking tokens on the separate reasoning channel so
                    // clients can show a live "thinking…" indicator instead of
                    // dead-air while the model reasons before answering.
                    if let Some(on_reasoning) = on_reasoning
                        && !chunk.content.is_empty()
                    {
                        on_reasoning(&chunk.content);
                    }
                }
                Ok(ChatStreamEvent::End(end)) => {
                    captured_content = end.captured_content;
                    captured_usage = end.captured_usage;
                    reasoning_content = end.captured_reasoning_content;
                }
                // Start / ThoughtSignatureChunk / ToolCallChunk: tool calls are
                // recovered from the captured content at End.
                Ok(_) => {}
                Err(error) => {
                    stream_error = Some(anyhow::Error::new(error).context(format!(
                        "LLM streaming chat request failed for model {model}"
                    )));
                    break;
                }
            }
        }

        if let Some(error) = stream_error {
            let error_class = classify_error(&error);
            log_llm_interaction(
                "chat_stream_error",
                model,
                request_log,
                json!({
                    "ok": false,
                    "error_class": error_class.as_str(),
                }),
            );
            // genai builds its HTTP/SSE stream lazily, so errors such as 429,
            // 5xx, connection drops and provider error frames arrive after
            // `exec_chat_stream` already returned Ok. If no assistant text has
            // reached the caller yet, retrying without streaming is safe and
            // must not lose the turn. Once text was emitted, keep it single:
            // surface the error instead of duplicating visible output.
            let fallback_safe = !emitted_text_delta
                && !matches!(
                    error_class,
                    ErrorClass::OutOfCredits
                        | ErrorClass::Auth
                        | ErrorClass::ContextLength
                        | ErrorClass::ProviderRejected
                );
            if fallback_safe {
                tracing::warn!(
                    model = %model,
                    error_class = error_class.as_str(),
                    "LLM stream failed before any text; retrying without streaming"
                );
                let response = self.exec_chat_request_with_model(request, model).await?;
                if let Some(text) = response.first_text() {
                    on_delta(text);
                }
                return Ok(response);
            }
            tracing::warn!(
                model = %model,
                error_class = error_class.as_str(),
                "LLM stream failed mid-response"
            );
            return Err(error);
        }

        let response = ChatResponse {
            content: captured_content.unwrap_or_else(|| MessageContent::from_text(String::new())),
            reasoning_content,
            model_iden: model_iden.clone(),
            provider_model_iden: model_iden,
            stop_reason: None,
            response_id: None,
            usage: captured_usage.unwrap_or_default(),
            captured_raw_body: None,
        };
        log_llm_interaction(
            "chat",
            model,
            request_log,
            json!({ "ok": true, "response": &response }),
        );
        Ok(response)
    }

    pub async fn exec_chat_request(
        &self,
        request: ChatRequest,
        use_aux: bool,
    ) -> Result<ChatResponse> {
        let model = self.config.model_for(use_aux).to_string();
        self.exec_chat_request_with_model(request, &model).await
    }

    /// Like [`Self::exec_chat_request`] but with an explicit model id, used by
    /// the agent loop's dynamic tool-model router.
    pub async fn exec_chat_request_with_model(
        &self,
        request: ChatRequest,
        model: &str,
    ) -> Result<ChatResponse> {
        let model = model.trim();
        if model.is_empty() {
            bail!(
                "LLM_MODEL is not set. Run `lethe init` for guided setup, or \
                 set LLM_MODEL=<id> in your environment (see .env.example for \
                 known ids and provider keys)."
            );
        }
        let use_aux = model != self.config.model.trim();

        let options = self.config.chat_options(model);
        if let Some(oauth) = &self.openai_oauth
            && should_use_openai_oauth(model, &self.config)
        {
            return oauth
                .exec_chat_request(model, request, &options)
                .await
                .with_context(|| format!("LLM chat request failed for model {model}"));
        }
        if let Some(oauth) = &self.anthropic_oauth
            && should_use_anthropic_oauth(model, &self.config)
        {
            return oauth
                .exec_chat_request(model, request, &options)
                .await
                .with_context(|| format!("LLM chat request failed for model {model}"));
        }

        let request_log = llm_debug_request_payload("genai", model, use_aux, &request, &options);
        // Retry transient upstream failures (HTTP 429 rate limits, 5xx, network
        // blips). OpenRouter rate-limits popular shared-pool models, so a brief
        // spike should self-heal rather than surface as a hard error. Permanent
        // errors (400/401/403/404, malformed request) are returned immediately.
        let mut last_error: Option<anyhow::Error> = None;
        for attempt in 0..GENAI_MAX_ATTEMPTS {
            match self
                .client
                .exec_chat(model, request.clone(), Some(&options))
                .await
            {
                Ok(response) => {
                    log_llm_interaction(
                        "chat",
                        model,
                        request_log.clone(),
                        json!({ "ok": true, "response": &response }),
                    );
                    return Ok(response);
                }
                Err(error) => {
                    let retryable = genai_error_is_retryable(&error);
                    let error = anyhow::Error::new(error)
                        .context(format!("LLM chat request failed for model {model}"));
                    let error_class = classify_error(&error);
                    if retryable && attempt + 1 < GENAI_MAX_ATTEMPTS {
                        let wait = genai_retry_backoff(attempt);
                        tracing::warn!(
                            attempt = attempt + 1,
                            wait_ms = wait.as_millis() as u64,
                            error_class = error_class.as_str(),
                            "retryable LLM error — backing off and retrying"
                        );
                        last_error = Some(error);
                        tokio::time::sleep(wait).await;
                        continue;
                    }
                    log_llm_interaction(
                        "chat_error",
                        model,
                        request_log.clone(),
                        json!({ "ok": false, "error_class": error_class.as_str() }),
                    );
                    return Err(error);
                }
            }
        }
        Err(last_error.unwrap_or_else(|| anyhow!("LLM chat request failed for model {model}")))
    }
}

/// How many times to attempt a genai (OpenAI-compatible / OpenRouter) chat
/// request before giving up. Mirrors the Anthropic OAuth path's retry budget.
const GENAI_MAX_ATTEMPTS: u32 = 3;

/// Whether an HTTP status is worth retrying: rate limits (429) and transient
/// upstream failures (5xx). Permanent client errors (4xx other than 429) are not.
fn is_retryable_status(code: u16) -> bool {
    code == 429 || (500..=504).contains(&code)
}

/// Whether a genai error is transient and worth retrying. Matches the
/// structured `HttpError` status where available, and otherwise falls back to
/// the rendered message (covers `WebModelCall`/webc `ResponseFailedStatus` and
/// reqwest timeout/connection errors, plus OpenRouter's "rate-limited upstream").
fn genai_error_is_retryable(error: &genai::Error) -> bool {
    if let genai::Error::HttpError { status, .. } = error {
        return is_retryable_status(status.as_u16());
    }
    let s = format!("{error}").to_ascii_lowercase();
    if s.contains("429")
        || s.contains("too many requests")
        || s.contains("rate-limited")
        || s.contains("rate limit")
        || s.contains("rate_limit")
    {
        return true;
    }
    if [
        "'500'",
        "'502'",
        "'503'",
        "'504'",
        "internal server error",
        "bad gateway",
        "service unavailable",
        "gateway timeout",
        "overloaded",
    ]
    .iter()
    .any(|m| s.contains(m))
    {
        return true;
    }
    s.contains("timed out")
        || s.contains("timeout")
        || s.contains("connection reset")
        || s.contains("connection closed")
        || s.contains("connection refused")
        || s.contains("error sending request")
        || s.contains("dns error")
}

/// Capped exponential backoff between genai retry attempts: ~1s, then ~2s.
fn genai_retry_backoff(attempt: u32) -> Duration {
    let secs = 1u64 << attempt.min(2); // 1, 2, 4
    Duration::from_millis((secs * 1000).min(4000))
}

/// Safe, content-free error classes for diagnostics and routing decisions.
/// Use these in logs instead of raw error strings: provider errors can echo
/// request bodies, URLs, tokens or tool arguments.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ErrorClass {
    OutOfCredits,
    RateLimited,
    Auth,
    ContextLength,
    Timeout,
    Transport,
    StreamIncomplete,
    StreamError,
    ProviderUnavailable,
    ProviderRejected,
    Unknown,
}

impl ErrorClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OutOfCredits => "out_of_credits",
            Self::RateLimited => "rate_limited",
            Self::Auth => "auth",
            Self::ContextLength => "context_length",
            Self::Timeout => "timeout",
            Self::Transport => "transport",
            Self::StreamIncomplete => "stream_incomplete",
            Self::StreamError => "stream_error",
            Self::ProviderUnavailable => "provider_unavailable",
            Self::ProviderRejected => "provider_rejected",
            Self::Unknown => "unknown",
        }
    }
}

/// Classify an error chain without exposing its text in diagnostics.
pub fn classify_error(error: &anyhow::Error) -> ErrorClass {
    for cause in error.chain() {
        if let Some(genai_error) = cause.downcast_ref::<genai::Error>() {
            let class = class_from_genai_error(genai_error);
            if class != ErrorClass::Unknown {
                return class;
            }
        }
    }
    let text = format!("{error:#}").to_ascii_lowercase();
    class_from_text(&text)
}

fn class_from_genai_error(error: &genai::Error) -> ErrorClass {
    match error {
        genai::Error::HttpError { status, body, .. } => {
            let code = status.as_u16();
            if code == 402 {
                return ErrorClass::OutOfCredits;
            }
            if code == 429 {
                return ErrorClass::RateLimited;
            }
            if matches!(code, 401 | 403) {
                return ErrorClass::Auth;
            }
            if code == 408 {
                return ErrorClass::Timeout;
            }
            if (400..500).contains(&code) {
                let body = body.to_ascii_lowercase();
                if looks_like_context_length(&body) {
                    return ErrorClass::ContextLength;
                }
                return ErrorClass::ProviderRejected;
            }
            if (500..600).contains(&code) {
                return ErrorClass::ProviderUnavailable;
            }
            ErrorClass::Unknown
        }
        genai::Error::ChatResponse { body, .. } => {
            let body = body.to_string().to_ascii_lowercase();
            if looks_like_out_of_credits(&body) {
                ErrorClass::OutOfCredits
            } else if looks_like_context_length(&body) {
                ErrorClass::ContextLength
            } else if looks_like_rate_limit(&body) {
                ErrorClass::RateLimited
            } else if looks_like_auth(&body) {
                ErrorClass::Auth
            } else if looks_like_unavailable(&body) {
                ErrorClass::ProviderUnavailable
            } else if looks_like_timeout(&body) {
                ErrorClass::Timeout
            } else {
                ErrorClass::StreamError
            }
        }
        genai::Error::WebStream { cause, .. } => {
            let cause = cause.to_ascii_lowercase();
            if looks_like_timeout(&cause) {
                ErrorClass::Timeout
            } else if looks_like_transport(&cause) {
                ErrorClass::Transport
            } else {
                ErrorClass::StreamError
            }
        }
        genai::Error::StreamParse { serde_error, .. } => {
            let message = serde_error.to_string().to_ascii_lowercase();
            if looks_like_context_length(&message) {
                ErrorClass::ContextLength
            } else if looks_like_rate_limit(&message) {
                ErrorClass::RateLimited
            } else if looks_like_auth(&message) {
                ErrorClass::Auth
            } else if looks_like_unavailable(&message) {
                ErrorClass::ProviderUnavailable
            } else {
                ErrorClass::StreamError
            }
        }
        _ => ErrorClass::Unknown,
    }
}

fn class_from_text(text: &str) -> ErrorClass {
    if looks_like_out_of_credits(text) {
        ErrorClass::OutOfCredits
    } else if looks_like_context_length(text) {
        ErrorClass::ContextLength
    } else if looks_like_rate_limit(text) {
        ErrorClass::RateLimited
    } else if looks_like_auth(text) {
        ErrorClass::Auth
    } else if text.contains("ended before completion")
        || text.contains("ended without a response")
        || text.contains("missing result")
    {
        ErrorClass::StreamIncomplete
    } else if looks_like_timeout(text) {
        ErrorClass::Timeout
    } else if looks_like_transport(text) {
        ErrorClass::Transport
    } else if text.contains("stream failed")
        || text.contains("stream decode failed")
        || text.contains("stream error")
        || text.contains("web stream error")
        || text.contains("failed to parse stream")
    {
        ErrorClass::StreamError
    } else if looks_like_unavailable(text) {
        ErrorClass::ProviderUnavailable
    } else if looks_like_provider_rejected(text) {
        ErrorClass::ProviderRejected
    } else {
        ErrorClass::Unknown
    }
}

fn looks_like_out_of_credits(text: &str) -> bool {
    text.contains("out of credits") || text.contains("402 payment required")
}

fn looks_like_context_length(text: &str) -> bool {
    text.contains("context_length_exceeded")
        || text.contains("context length")
        || text.contains("maximum context")
        || text.contains("too many tokens")
}

fn looks_like_rate_limit(text: &str) -> bool {
    text.contains("429")
        || text.contains("too many requests")
        || text.contains("rate-limited")
        || text.contains("rate limit")
        || text.contains("rate_limit")
}

fn looks_like_auth(text: &str) -> bool {
    text.contains("401")
        || text.contains("403")
        || text.contains("unauthorized")
        || text.contains("forbidden")
        || text.contains("invalid api key")
        || text.contains("authentication failed")
        || text.contains("invalid_grant")
}

fn looks_like_timeout(text: &str) -> bool {
    text.contains("timed out") || text.contains("timeout") || text.contains("504 gateway")
}

fn looks_like_transport(text: &str) -> bool {
    text.contains("connection reset")
        || text.contains("connection closed")
        || text.contains("connection refused")
        || text.contains("error sending request")
        || text.contains("dns error")
        || text.contains("unexpected eof")
        || text.contains("broken pipe")
}

fn looks_like_unavailable(text: &str) -> bool {
    [
        "'500'",
        "'502'",
        "'503'",
        "'504'",
        "internal server error",
        "bad gateway",
        "service unavailable",
        "gateway timeout",
        "overloaded",
        "server_error",
    ]
    .iter()
    .any(|needle| text.contains(needle))
}

fn looks_like_provider_rejected(text: &str) -> bool {
    [
        "'400'",
        "'413'",
        "'422'",
        "400 bad request",
        "422 unprocessable",
        "invalid request",
    ]
    .iter()
    .any(|needle| text.contains(needle))
}

#[derive(Clone)]
struct AnthropicOAuthClient {
    http: reqwest::Client,
    token_file: PathBuf,
    token_url: String,
    tokens: Arc<Mutex<AnthropicOAuthTokens>>,
    refresh_lock: Arc<Mutex<()>>,
    request_gate: Arc<Semaphore>,
    rate_limit_until: Arc<Mutex<Option<Instant>>>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct AnthropicOAuthTokens {
    access_token: Option<String>,
    refresh_token: Option<String>,
    expires_at: Option<f64>,
    #[serde(skip)]
    env_access_token: bool,
}

#[derive(Debug, Error)]
enum AnthropicOAuthError {
    #[error("{message}")]
    RateLimited {
        message: String,
        retry_after: Duration,
    },
    #[error("{message}")]
    Transient {
        message: String,
        retry_after: Duration,
    },
    #[error(transparent)]
    Other(#[from] anyhow::Error),
}

impl AnthropicOAuthClient {
    fn from_env() -> Option<Self> {
        let token_file = anthropic_oauth_token_file();
        let tokens = if let Ok(access_token) = env::var("ANTHROPIC_AUTH_TOKEN") {
            let access_token = access_token.trim().to_string();
            if access_token.is_empty() {
                None
            } else {
                Some(AnthropicOAuthTokens {
                    access_token: Some(access_token),
                    env_access_token: true,
                    ..Default::default()
                })
            }
        } else {
            read_anthropic_oauth_tokens(&token_file)
        }?;

        Some(Self {
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(600))
                .build()
                .ok()?,
            refresh_lock: crate::llm::token_file::refresh_lock_for(&token_file),
            token_file,
            token_url: ANTHROPIC_OAUTH_TOKEN_URL.to_string(),
            tokens: Arc::new(Mutex::new(tokens)),
            request_gate: Arc::new(Semaphore::new(oauth_max_concurrency())),
            rate_limit_until: Arc::new(Mutex::new(None)),
        })
    }

    async fn exec_chat_request(
        &self,
        model: &str,
        request: ChatRequest,
        options: &ChatOptions,
    ) -> Result<ChatResponse> {
        let mut last_error = None;
        for attempt in 0..3 {
            match self
                .call_messages_once(model, request.clone(), options)
                .await
            {
                Ok(response) => return Ok(response),
                Err(error @ AnthropicOAuthError::RateLimited { retry_after, .. }) => {
                    last_error = Some(error);
                    tokio::time::sleep(retry_after).await;
                }
                Err(error @ AnthropicOAuthError::Transient { retry_after, .. }) => {
                    last_error = Some(error);
                    let wait = retry_after.max(Duration::from_secs(5 * (attempt + 1) as u64));
                    tokio::time::sleep(wait).await;
                }
                Err(error) => return Err(error.into()),
            }
        }
        Err(last_error
            .map(anyhow::Error::from)
            .unwrap_or_else(|| anyhow!("Anthropic OAuth call failed")))
    }

    /// Streams the response. We don't retry the streaming call — partial
    /// text may already be visible to the user, so re-running would
    /// duplicate. On retryable errors before the first byte we fall back
    /// to the non-streaming retry path.
    async fn exec_chat_request_stream(
        &self,
        model: &str,
        request: ChatRequest,
        options: &ChatOptions,
        on_delta: DeltaCallback<'_>,
    ) -> Result<ChatResponse> {
        let emitted_delta = std::sync::atomic::AtomicBool::new(false);
        let track_delta = |chunk: &str| {
            if !chunk.is_empty() {
                emitted_delta.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            on_delta(chunk);
        };
        match self
            .call_messages_stream(model, request.clone(), options, &track_delta)
            .await
        {
            Ok(response) => Ok(response),
            Err(
                AnthropicOAuthError::RateLimited { .. } | AnthropicOAuthError::Transient { .. },
            ) if !emitted_delta.load(std::sync::atomic::Ordering::Relaxed) => {
                // Pre-stream failure (rate limit / network blip before we
                // got bytes back) — let the non-streaming path retry and
                // surface the full text in one delta.
                let response = self.exec_chat_request(model, request, options).await?;
                if let Some(text) = response.first_text() {
                    on_delta(text);
                }
                Ok(response)
            }
            Err(error) => Err(error.into()),
        }
    }

    async fn call_messages_once(
        &self,
        model: &str,
        request: ChatRequest,
        options: &ChatOptions,
    ) -> Result<ChatResponse, AnthropicOAuthError> {
        self.ensure_access().await?;

        let access_token = {
            let tokens = self.tokens.lock().await;
            tokens
                .access_token
                .clone()
                .ok_or_else(|| anyhow!("Anthropic OAuth access token is missing"))?
        };
        let body = anthropic_request_body(model, request, options);
        let request_log = json!({
            "auth": "anthropic_oauth",
            "endpoint": format!("{ANTHROPIC_MESSAGES_URL}?beta=true"),
            "model": model,
            "body": body.clone(),
        });
        let headers = anthropic_oauth_headers(&access_token);

        let _permit = self
            .request_gate
            .acquire()
            .await
            .map_err(|error| anyhow!("Anthropic OAuth request gate closed: {error}"))?;
        self.wait_for_rate_limit().await;

        let response = self
            .http
            .post(format!("{ANTHROPIC_MESSAGES_URL}?beta=true"))
            .headers(headers)
            .json(&body)
            .send()
            .await
            .map_err(|error| {
                log_llm_interaction(
                    "chat_anthropic_oauth_error",
                    model,
                    request_log.clone(),
                    json!({
                        "ok": false,
                        "error": format!("Anthropic OAuth request failed: {error}"),
                    }),
                );
                AnthropicOAuthError::Transient {
                    message: format!("Anthropic OAuth request failed: {error}"),
                    retry_after: Duration::from_secs(5),
                }
            })?;

        let status = response.status();
        let headers = response.headers().clone();
        let text = response
            .text()
            .await
            .map_err(|error| anyhow!("Anthropic OAuth response read failed: {error}"))?;
        log_llm_interaction(
            if status.is_success() {
                "chat_anthropic_oauth"
            } else {
                "chat_anthropic_oauth_error"
            },
            model,
            request_log,
            json!({
                "ok": status.is_success(),
                "status": status.as_u16(),
                "body": serde_json::from_str::<Value>(&text)
                    .unwrap_or_else(|_| json!({"raw_text": text.clone()})),
            }),
        );

        if status == StatusCode::TOO_MANY_REQUESTS {
            let retry_after = retry_after_from_headers(&headers);
            self.set_rate_limit(retry_after).await;
            return Err(AnthropicOAuthError::RateLimited {
                message: format!(
                    "Anthropic OAuth rate limited (429) - {}",
                    truncate_error(&text)
                ),
                retry_after,
            });
        }

        if status == StatusCode::FORBIDDEN
            && (text.contains("permission_error") || text.contains("OAuth authentication"))
        {
            let retry_after = retry_after_from_headers(&headers);
            self.set_rate_limit(retry_after).await;
            return Err(AnthropicOAuthError::RateLimited {
                message: format!(
                    "Anthropic OAuth throttled (403 permission_error) - {}",
                    truncate_error(&text)
                ),
                retry_after,
            });
        }

        if status.as_u16() == 529 {
            return Err(AnthropicOAuthError::Transient {
                message: format!(
                    "Anthropic OAuth overloaded (529) - {}",
                    truncate_error(&text)
                ),
                retry_after: Duration::from_secs(5),
            });
        }

        if !status.is_success() {
            return Err(anyhow!(
                "Anthropic OAuth API error: {} - {}",
                status.as_u16(),
                truncate_error(&text)
            )
            .into());
        }

        let data: Value = serde_json::from_str(&text).with_context(|| {
            format!(
                "invalid Anthropic OAuth response JSON: {}",
                truncate_error(&text)
            )
        })?;
        anthropic_response_to_chat_response(data, model).map_err(Into::into)
    }

    /// Issue a streaming Anthropic Messages call and forward text deltas
    /// to `on_delta`. Returns a fully-assembled `ChatResponse` matching
    /// what the non-streaming path produces (text + tool_use blocks).
    async fn call_messages_stream(
        &self,
        model: &str,
        request: ChatRequest,
        options: &ChatOptions,
        on_delta: DeltaCallback<'_>,
    ) -> Result<ChatResponse, AnthropicOAuthError> {
        self.ensure_access().await?;

        let access_token = {
            let tokens = self.tokens.lock().await;
            tokens
                .access_token
                .clone()
                .ok_or_else(|| anyhow!("Anthropic OAuth access token is missing"))?
        };

        // Same body as the non-streaming path, with stream:true. The API
        // returns SSE frames; everything else (system prompt cache, tools,
        // message merge) is unchanged.
        let mut body = anthropic_request_body(model, request, options);
        if let Some(obj) = body.as_object_mut() {
            obj.insert("stream".to_string(), json!(true));
        }
        let mut headers = anthropic_oauth_headers(&access_token);
        headers.insert("accept", "text/event-stream".parse().unwrap());

        let _permit = self
            .request_gate
            .acquire()
            .await
            .map_err(|error| anyhow!("Anthropic OAuth request gate closed: {error}"))?;
        self.wait_for_rate_limit().await;

        let response = self
            .http
            .post(format!("{ANTHROPIC_MESSAGES_URL}?beta=true"))
            .headers(headers)
            .json(&body)
            .send()
            .await
            .map_err(|error| AnthropicOAuthError::Transient {
                message: format!("Anthropic OAuth stream request failed: {error}"),
                retry_after: Duration::from_secs(5),
            })?;

        let status = response.status();
        if status == StatusCode::TOO_MANY_REQUESTS {
            let retry_after = retry_after_from_headers(response.headers());
            self.set_rate_limit(retry_after).await;
            let text = response.text().await.unwrap_or_default();
            return Err(AnthropicOAuthError::RateLimited {
                message: format!(
                    "Anthropic OAuth stream rate limited (429) - {}",
                    truncate_error(&text)
                ),
                retry_after,
            });
        }
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return Err(anyhow!(
                "Anthropic OAuth stream error: {} - {}",
                status.as_u16(),
                truncate_error(&text)
            )
            .into());
        }

        let mut state = AnthropicStreamState::new(model);
        let mut events = response.bytes_stream().eventsource();
        while let Some(event) = events.next().await {
            let event = event.map_err(|error| AnthropicOAuthError::Transient {
                message: format!("Anthropic OAuth stream decode failed: {error}"),
                retry_after: Duration::from_secs(2),
            })?;
            if event.data.is_empty() {
                continue;
            }
            let payload: Value = match serde_json::from_str(&event.data) {
                Ok(value) => value,
                Err(_) => continue,
            };
            state.apply(&payload, on_delta);
            if state.done {
                break;
            }
        }
        if let Some(error) = state.error.take() {
            return Err(anyhow!("Anthropic OAuth stream failed: {error}").into());
        }
        if !state.done {
            return Err(anyhow!("Anthropic OAuth stream ended before completion").into());
        }
        Ok(state.into_response())
    }

    async fn ensure_access(&self) -> Result<(), AnthropicOAuthError> {
        {
            let tokens = self.tokens.lock().await;
            if tokens.env_access_token || !tokens.needs_refresh() {
                return Ok(());
            }
        }

        // Lock order (never reversed):
        // 1. per-token-file async refresh lock (single-flight in this process)
        // 2. sidecar file lock (single-flight across processes)
        // 3. token-state mutex, only for short reads/writes with no await
        let _refresh_guard = self.refresh_lock.lock().await;

        {
            let tokens = self.tokens.lock().await;
            if tokens.env_access_token || !tokens.needs_refresh() {
                return Ok(());
            }
        }

        let _file_lock = crate::llm::token_file::lock_token_file(&self.token_file).await?;

        // Another process may have refreshed while we waited for the file
        // lock. Re-read the token file and skip HTTP if the stored token is
        // already fresh.
        let disk_tokens = match read_anthropic_oauth_tokens(&self.token_file) {
            Some(disk_tokens) if disk_tokens.is_fresh() => {
                let mut tokens = self.tokens.lock().await;
                *tokens = disk_tokens;
                return Ok(());
            }
            other => other,
        };
        let disk_refresh_token = disk_tokens
            .as_ref()
            .and_then(|tokens| tokens.refresh_token.clone())
            .filter(|token| !token.trim().is_empty());
        let memory_refresh_token = {
            let tokens = self.tokens.lock().await;
            tokens.refresh_token.clone()
        };
        let Some(refresh_token) =
            disk_refresh_token.or(memory_refresh_token.filter(|token| !token.trim().is_empty()))
        else {
            return Ok(());
        };

        let response = self
            .http
            .post(&self.token_url)
            .json(&json!({
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": ANTHROPIC_OAUTH_CLIENT_ID,
            }))
            .send()
            .await
            .map_err(|error| AnthropicOAuthError::Transient {
                message: format!("Anthropic OAuth token refresh failed: {error}"),
                retry_after: Duration::from_secs(5),
            })?;

        let status = response.status();
        let text = response.text().await.map_err(|error| {
            anyhow!("Anthropic OAuth token refresh response read failed: {error}")
        })?;
        if !status.is_success() {
            return Err(anyhow!(
                "Anthropic OAuth token refresh failed: {} {}",
                status.as_u16(),
                truncate_error(&text)
            )
            .into());
        }

        let data: Value = serde_json::from_str(&text).with_context(|| {
            format!(
                "invalid Anthropic OAuth refresh JSON: {}",
                truncate_error(&text)
            )
        })?;
        let access_token = data
            .get("access_token")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("Anthropic OAuth refresh response is missing access_token"))?
            .to_string();
        let new_refresh_token = data
            .get("refresh_token")
            .and_then(Value::as_str)
            .filter(|token| !token.trim().is_empty())
            .map(str::to_string);
        let expires_in = data
            .get("expires_in")
            .and_then(Value::as_f64)
            .unwrap_or(3600.0);

        let mut snapshot = {
            let tokens = self.tokens.lock().await;
            tokens.clone()
        };
        snapshot.access_token = Some(access_token);
        snapshot.refresh_token = Some(new_refresh_token.unwrap_or(refresh_token));
        snapshot.expires_at = Some(unix_now_seconds() + expires_in);
        write_anthropic_oauth_tokens(&self.token_file, &snapshot)?;
        {
            let mut tokens = self.tokens.lock().await;
            *tokens = snapshot;
        }
        Ok(())
    }

    async fn wait_for_rate_limit(&self) {
        let wait = {
            let until = self.rate_limit_until.lock().await;
            until.and_then(|instant| instant.checked_duration_since(Instant::now()))
        };
        if let Some(wait) = wait {
            tokio::time::sleep(wait).await;
        }
    }

    async fn set_rate_limit(&self, wait: Duration) {
        let mut until = self.rate_limit_until.lock().await;
        *until = Some(Instant::now() + wait);
    }
}

impl AnthropicOAuthTokens {
    fn is_fresh(&self) -> bool {
        self.access_token
            .as_deref()
            .is_some_and(|token| !token.trim().is_empty())
            && self
                .expires_at
                .is_some_and(|expires_at| expires_at > unix_now_seconds() + 60.0)
    }

    fn needs_refresh(&self) -> bool {
        let Some(refresh_token) = &self.refresh_token else {
            return false;
        };
        if refresh_token.trim().is_empty() {
            return false;
        }
        self.expires_at.unwrap_or(0.0) <= unix_now_seconds() + 60.0
    }
}

fn build_client(config: &LlmRouterConfig) -> Client {
    let resolver_config = config.clone();
    let target_resolver = ServiceTargetResolver::from_resolver_fn(
        move |service_target: ServiceTarget| -> genai::resolver::Result<ServiceTarget> {
            let raw_model = service_target.model.model_name.to_string();
            let Some(target) = router_target_for_model(&raw_model, &resolver_config) else {
                return Ok(service_target);
            };
            Ok(target.into_service_target(&resolver_config.auth))
        },
    );
    Client::builder()
        .with_service_target_resolver(target_resolver)
        .build()
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct RouterTarget {
    endpoint: String,
    auth_env: String,
    adapter: AdapterKind,
    model_name: String,
}

impl RouterTarget {
    fn into_service_target(self, configured_auth: &RouterAuth) -> ServiceTarget {
        let auth = match configured_auth.key_for_env(&self.auth_env) {
            Some(key) => AuthData::from_single(key),
            None => AuthData::from_env(self.auth_env),
        };
        ServiceTarget {
            endpoint: Endpoint::from_owned(self.endpoint),
            auth,
            model: ModelIden::new(self.adapter, self.model_name),
        }
    }
}

fn router_target_for_model(raw_model: &str, config: &LlmRouterConfig) -> Option<RouterTarget> {
    let model = raw_model.trim();
    if model.is_empty() {
        return None;
    }

    let api_base = normalize_api_base(&config.api_base);
    let slash_provider = slash_provider(model);
    let configured_provider = normalized_provider(&config.provider);
    let provider = slash_provider
        .or(configured_provider.as_deref())
        .unwrap_or(if api_base.is_some() { "openai" } else { "" });
    if provider.is_empty() {
        return None;
    }

    if let Some(endpoint) = api_base {
        let model_name = strip_slash_provider(model, provider).to_string();
        return Some(RouterTarget {
            endpoint,
            auth_env: auth_env_for_provider(provider).to_string(),
            adapter: adapter_for(provider, &model_name).unwrap_or(AdapterKind::OpenAI),
            model_name,
        });
    }

    if provider == "openrouter" || slash_provider == Some("openrouter") {
        let model_name = strip_slash_provider(model, "openrouter").to_string();
        let adapter = if model_name.starts_with("openai/gpt-6-") {
            AdapterKind::OpenAIResp
        } else {
            AdapterKind::OpenAI
        };
        return Some(RouterTarget {
            endpoint: OPENROUTER_ENDPOINT.to_string(),
            auth_env: "OPENROUTER_API_KEY".to_string(),
            adapter,
            model_name,
        });
    }

    // OpenCode Go fast-path: single endpoint, per-model protocol from catalog.
    // Must come before the generic slash_provider branch because
    // adapter_for_provider returns None for "opencode-go" — the adapter
    // depends on the individual model's protocol, not the provider.
    if provider == "opencode-go" {
        let model_name = strip_slash_provider(model, "opencode-go").to_string();
        let protocol = crate::llm::models::protocol_for_model(model);
        let adapter = match protocol {
            "anthropic" => AdapterKind::Anthropic,
            "openai-responses" => AdapterKind::OpenAIResp,
            _ => AdapterKind::OpenAI,
        };
        return Some(RouterTarget {
            endpoint: OPENCODE_GO_ENDPOINT.to_string(),
            auth_env: "OPENCODE_GO_API_KEY".to_string(),
            adapter,
            model_name,
        });
    }

    if let Some(slash_provider) = slash_provider
        && let Some(endpoint) = default_endpoint_for_provider(slash_provider)
    {
        let model_name = strip_slash_provider(model, slash_provider).to_string();
        return Some(RouterTarget {
            endpoint: endpoint.to_string(),
            auth_env: auth_env_for_provider(slash_provider).to_string(),
            adapter: adapter_for(slash_provider, &model_name)?,
            model_name,
        });
    }

    None
}

fn normalized_provider(provider: &str) -> Option<String> {
    let provider = provider.trim().to_ascii_lowercase();
    (!provider.is_empty()).then_some(provider)
}

fn normalize_api_base(api_base: &str) -> Option<String> {
    let api_base = api_base.trim();
    if api_base.is_empty() {
        return None;
    }
    if api_base.ends_with('/') {
        Some(api_base.to_string())
    } else {
        Some(format!("{api_base}/"))
    }
}

fn slash_provider(model: &str) -> Option<&str> {
    let (provider, rest) = model.split_once('/')?;
    if rest.is_empty() {
        return None;
    }
    match provider.to_ascii_lowercase().as_str() {
        "openrouter" => Some("openrouter"),
        "openai" => Some("openai"),
        "anthropic" => Some("anthropic"),
        "ollama" => Some("ollama"),
        "opencode-go" => Some("opencode-go"),
        _ => None,
    }
}

fn strip_slash_provider<'a>(model: &'a str, provider: &str) -> &'a str {
    let Some((prefix, rest)) = model.split_once('/') else {
        return model;
    };
    if prefix.eq_ignore_ascii_case(provider) && !rest.is_empty() {
        rest
    } else {
        model
    }
}

/// Adapter for `provider`, refined by the model where the protocol depends on
/// it.
///
/// OpenAI's GPT-5 and GPT-6 reasoning families cannot combine function tools with reasoning
/// on `/v1/chat/completions` — the API rejects the request outright and points
/// at `/v1/responses`, which supports both. An agent request always carries
/// tools, so those models go to the Responses adapter; otherwise these turns
/// would have to give up reasoning to keep their tools.
///
/// OpenRouter and OpenCode Go choose their adapters in dedicated branches of
/// [`router_target_for_model`] according to their available endpoints.
fn adapter_for(provider: &str, model_name: &str) -> Option<AdapterKind> {
    let adapter = adapter_for_provider(provider)?;
    if provider == "openai" && adapter == AdapterKind::OpenAI && is_gpt_reasoning(model_name) {
        return Some(AdapterKind::OpenAIResp);
    }
    Some(adapter)
}

fn adapter_for_provider(provider: &str) -> Option<AdapterKind> {
    match provider {
        "openrouter" | "openai" => Some(AdapterKind::OpenAI),
        "anthropic" => Some(AdapterKind::Anthropic),
        "ollama" => Some(AdapterKind::Ollama),
        // "opencode-go" is NOT here — its adapter depends on the
        // per-model protocol field, resolved in the opencode-go fast-path
        // branch of router_target_for_model(), not here.
        _ => None,
    }
}

fn default_endpoint_for_provider(provider: &str) -> Option<&'static str> {
    match provider {
        "openai" => Some(OPENAI_ENDPOINT),
        "anthropic" => Some(ANTHROPIC_ENDPOINT),
        "openrouter" => Some(OPENROUTER_ENDPOINT),
        "opencode-go" => Some(OPENCODE_GO_ENDPOINT),
        _ => None,
    }
}

fn auth_env_for_provider(provider: &str) -> &'static str {
    match provider {
        "openrouter" => "OPENROUTER_API_KEY",
        "anthropic" => "ANTHROPIC_API_KEY",
        "opencode-go" => "OPENCODE_GO_API_KEY",
        _ => "OPENAI_API_KEY",
    }
}

fn llm_debug_request_payload(
    auth: &str,
    model: &str,
    use_aux: bool,
    request: &ChatRequest,
    options: &ChatOptions,
) -> Value {
    json!({
        "auth": auth,
        "model": model,
        "use_aux": use_aux,
        "request": request,
        "options": options,
    })
}

pub(crate) fn log_llm_interaction(label: &str, model: &str, request: Value, response: Value) {
    if !llm_debug_enabled() {
        return;
    }

    let dir = llm_debug_dir();
    let result = (|| -> Result<PathBuf> {
        fs::create_dir_all(&dir)?;
        let sequence = LLM_DEBUG_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let timestamp = Utc::now();
        let file_name = format!(
            "{}_{:06}_{label}.json",
            timestamp.format("%Y%m%d_%H%M%S_%6f"),
            sequence
        );
        let path = dir.join(file_name);
        let payload = json!({
            "timestamp": timestamp.to_rfc3339(),
            "label": label,
            "model": model,
            "request": request,
            "response": response,
        });
        fs::write(&path, serde_json::to_string_pretty(&payload)?)?;
        Ok(path)
    })();

    match result {
        Ok(path) => tracing::debug!(path = %path.display(), label, model, "logged llm interaction"),
        Err(error) => tracing::warn!(error = %error, "failed to log llm interaction"),
    }
}

fn llm_debug_enabled() -> bool {
    env::var("LLM_DEBUG")
        .map(|value| {
            matches!(
                value.to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn llm_debug_dir() -> PathBuf {
    if let Some(path) = env::var_os("LLM_DEBUG_DIR") {
        return PathBuf::from(path);
    }
    if let Some(path) = env::var_os("LOGS_DIR") {
        return PathBuf::from(path).join("llm");
    }
    if let Some(path) = env::var_os("LETHE_HOME") {
        return PathBuf::from(path).join("logs").join("llm");
    }
    PathBuf::from("logs").join("llm")
}

fn should_use_anthropic_oauth(model: &str, config: &LlmRouterConfig) -> bool {
    if normalize_api_base(&config.api_base).is_some() {
        return false;
    }
    if slash_provider(model) == Some("openrouter") {
        return false;
    }
    if slash_provider(model) == Some("opencode-go") {
        return false;
    }
    if normalized_provider(&config.provider).as_deref() == Some("openrouter") {
        return false;
    }
    if normalized_provider(&config.provider).as_deref() == Some("opencode-go") {
        return false;
    }
    let model = strip_slash_provider(model, "anthropic").to_ascii_lowercase();
    slash_provider(model.as_str()) == Some("anthropic")
        || normalized_provider(&config.provider).as_deref() == Some("anthropic")
        || model.contains("claude")
}

fn should_use_openai_oauth(model: &str, config: &LlmRouterConfig) -> bool {
    if normalize_api_base(&config.api_base).is_some() {
        return false;
    }
    if slash_provider(model) == Some("openrouter") {
        return false;
    }
    if slash_provider(model) == Some("opencode-go") {
        return false;
    }
    if normalized_provider(&config.provider).as_deref() == Some("openrouter") {
        return false;
    }
    if normalized_provider(&config.provider).as_deref() == Some("opencode-go") {
        return false;
    }
    // Routes to OAuth when the user has explicitly selected the openai
    // provider (either via LLM_PROVIDER=openai or a model id prefixed
    // with `openai/`). API-key paths via genai's standard OpenAI adapter
    // still work — having an OAuth token doesn't override an explicit
    // OPENAI_API_KEY for openrouter or custom api_base targets, since
    // those branches return false above.
    slash_provider(model) == Some("openai")
        || normalized_provider(&config.provider).as_deref() == Some("openai")
}

pub fn llm_auth_mode_for_settings(settings: &Settings) -> String {
    let config = LlmRouterConfig::from_settings(settings);
    let main = auth_mode_for_model(config.model_for(false), &config);
    let aux = auth_mode_for_model(config.model_for(true), &config);
    if main == aux {
        main
    } else {
        format!("main={main}, aux={aux}")
    }
}

fn auth_mode_for_model(model: &str, config: &LlmRouterConfig) -> String {
    if should_use_openai_oauth(model, config) && crate::llm::openai_oauth::openai_oauth_available()
    {
        return "openai_oauth".to_string();
    }
    if should_use_anthropic_oauth(model, config) && anthropic_oauth_available() {
        return "anthropic_oauth".to_string();
    }
    let configured_provider = normalized_provider(&config.provider);
    let provider = slash_provider(model)
        .or(configured_provider.as_deref())
        .unwrap_or(if normalize_api_base(&config.api_base).is_some() {
            "openai"
        } else if model.to_ascii_lowercase().contains("claude") {
            "anthropic"
        } else {
            ""
        });
    match provider {
        "anthropic" => "anthropic_api_key".to_string(),
        "openrouter" => "openrouter_api_key".to_string(),
        "openai" => "openai_api_key".to_string(),
        "opencode-go" => "opencode_go_api_key".to_string(),
        other if !other.is_empty() => format!("{other}_auth"),
        _ => "auto".to_string(),
    }
}

pub fn anthropic_oauth_available() -> bool {
    env::var("ANTHROPIC_AUTH_TOKEN")
        .map(|token| !token.trim().is_empty())
        .unwrap_or(false)
        || read_anthropic_oauth_tokens(&anthropic_oauth_token_file()).is_some()
}

pub(crate) fn anthropic_oauth_token_file() -> PathBuf {
    if let Some(path) = env::var_os("LETHE_ANTHROPIC_OAUTH_TOKENS") {
        return PathBuf::from(path);
    }
    if let Some(path) = env::var_os("CREDENTIALS_DIR") {
        return PathBuf::from(path).join("anthropic_oauth_tokens.json");
    }
    let home = env::var_os("LETHE_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|home| PathBuf::from(home).join(".lethe")))
        .unwrap_or_else(|| PathBuf::from(".lethe"));
    home.join("credentials").join("anthropic_oauth_tokens.json")
}

fn read_anthropic_oauth_tokens(path: &Path) -> Option<AnthropicOAuthTokens> {
    let text = fs::read_to_string(path).ok()?;
    let mut tokens: AnthropicOAuthTokens = serde_json::from_str(&text).ok()?;
    tokens.env_access_token = false;
    tokens
        .access_token
        .as_ref()
        .is_some_and(|token| !token.trim().is_empty())
        .then_some(tokens)
}

fn write_anthropic_oauth_tokens(path: &Path, tokens: &AnthropicOAuthTokens) -> Result<()> {
    let text = serde_json::to_string_pretty(tokens)?;
    crate::llm::token_file::write_private_atomic(path, text.as_bytes())
}

fn oauth_max_concurrency() -> usize {
    env::var("LETHE_OAUTH_MAX_CONCURRENCY")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1)
}

fn unix_now_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or(0.0)
}

fn retry_after_from_headers(headers: &HeaderMap) -> Duration {
    headers
        .get("retry-after")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<f64>().ok())
        .map(Duration::from_secs_f64)
        .unwrap_or_else(|| Duration::from_secs(30))
}

fn truncate_error(text: &str) -> String {
    const MAX: usize = 500;
    crate::llm::truncate::truncate_bytes_with_ellipsis(text, MAX)
}

fn anthropic_request_body(model: &str, request: ChatRequest, options: &ChatOptions) -> Value {
    let max_tokens = options.max_tokens.unwrap_or(8000);
    let mut system_blocks: Vec<Value> = Vec::new();
    if let Some(system) = request.system.filter(|system| !system.trim().is_empty()) {
        system_blocks.push(json!({"type": "text", "text": system}));
    }

    let mut messages = Vec::new();
    for message in request.messages {
        match message.role {
            ChatRole::System => {
                // Stamp cache_control on the LAST emitted block for this
                // message so the Persistent / Ephemeral breakpoints set by
                // apply_cache_markers in agent.rs survive the OAuth path.
                // Without this every heartbeat re-pays the full system
                // prompt as fresh input.
                let cache = message
                    .options
                    .as_ref()
                    .and_then(|o| o.cache_control.as_ref());
                let prev_len = system_blocks.len();
                for text in message.content.texts() {
                    if !text.trim().is_empty() {
                        system_blocks.push(json!({"type": "text", "text": text}));
                    }
                }
                if let Some(control) = cache
                    && system_blocks.len() > prev_len
                    && let Some(obj) = system_blocks.last_mut().and_then(Value::as_object_mut)
                {
                    obj.insert("cache_control".into(), cache_control_value(control));
                }
            }
            ChatRole::User => messages.push(json!({
                "role": "user",
                "content": anthropic_user_content(message.content),
            })),
            ChatRole::Assistant => {
                let content = anthropic_assistant_content(message.content);
                if !content.is_empty() {
                    messages.push(json!({"role": "assistant", "content": content}));
                }
            }
            ChatRole::Tool => {
                let content = anthropic_tool_result_content(message.content);
                if !content.is_empty() {
                    messages.push(json!({"role": "user", "content": content}));
                }
            }
        }
    }

    let first_user_text = first_user_text(&messages);
    system_blocks.insert(
        0,
        json!({"type": "text", "text": "You are Claude Code, Anthropic's official CLI for Claude."}),
    );
    system_blocks.insert(
        0,
        json!({"type": "text", "text": billing_header(&first_user_text)}),
    );

    let mut messages = merge_anthropic_messages(messages);
    drop_leading_non_user_messages(&mut messages);
    while messages
        .last()
        .and_then(|message| message.get("role"))
        .and_then(Value::as_str)
        == Some("assistant")
    {
        messages.pop();
    }
    if messages.is_empty() {
        messages.push(json!({"role": "user", "content": "[No user message provided.]"}));
    }
    let mut messages = clean_orphaned_tool_pairs(messages);
    drop_leading_non_user_messages(&mut messages);
    if messages.is_empty() {
        messages.push(json!({"role": "user", "content": "[No user message provided.]"}));
    }

    // Tools intentionally carry no cache_control: a 5m marker on the
    // last tool sits before the system 1h marker in Anthropic's
    // tools → system → messages processing order, and the API rejects
    // ttl=5m occurring before ttl=1h. The system breakpoint already
    // caches everything from the start of the prompt (tools included),
    // so the tools marker is redundant anyway. Mirrors what genai's
    // vendored anthropic adapter does on the non-OAuth path.
    let tools: Vec<Value> = request
        .tools
        .unwrap_or_default()
        .into_iter()
        .map(anthropic_tool_schema)
        .collect();

    json!({
        "model": normalize_anthropic_model(model),
        "max_tokens": max_tokens,
        "system": system_blocks,
        "messages": messages,
        "tools": tools,
    })
}

/// Map genai's cache marker onto Anthropic's wire format for the hand-rolled
/// OAuth path. Anthropic accepts only the 5-minute default and an explicit 1h
/// TTL, so longer variants clamp to 1h. Lethe itself only ever produces
/// `Ephemeral` and `Ephemeral1h` — see [`cache_hint_to_genai`].
fn cache_control_value(control: &CacheControl) -> Value {
    match control {
        CacheControl::Ephemeral | CacheControl::Memory => json!({"type": "ephemeral"}),
        CacheControl::Ephemeral5m => json!({"type": "ephemeral", "ttl": "5m"}),
        CacheControl::Ephemeral1h | CacheControl::Ephemeral24h => {
            json!({"type": "ephemeral", "ttl": "1h"})
        }
    }
}

fn anthropic_user_content(content: MessageContent) -> Vec<Value> {
    let mut blocks = Vec::new();
    for part in content.into_parts() {
        match part {
            ContentPart::Text(text) => {
                if !text.trim().is_empty() {
                    blocks.push(json!({"type": "text", "text": text}));
                }
            }
            ContentPart::Binary(binary) => {
                let is_image = binary.is_image();
                let content_type = binary.content_type;
                match binary.source {
                    BinarySource::Base64(data) => {
                        if is_image {
                            blocks.push(json!({
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": content_type,
                                    "data": data.as_ref(),
                                }
                            }));
                        } else {
                            blocks.push(json!({
                                "type": "document",
                                "source": {
                                    "type": "base64",
                                    "media_type": content_type,
                                    "data": data.as_ref(),
                                }
                            }));
                        }
                    }
                    BinarySource::Url(url) => {
                        if is_image {
                            blocks.push(json!({
                                "type": "image",
                                "source": {"type": "url", "url": url}
                            }));
                        } else {
                            blocks.push(json!({
                                "type": "text",
                                "text": format!("[{} attachment: {url}]", content_type),
                            }));
                        }
                    }
                }
            }
            ContentPart::ToolResponse(response) => blocks.push(json!({
                "type": "tool_result",
                "tool_use_id": response.call_id,
                "content": response.content,
            })),
            ContentPart::ToolCall(call) => blocks.push(json!({
                "type": "text",
                "text": format!("[tool call {} omitted in user content]", call.fn_name),
            })),
            ContentPart::ThoughtSignature(_)
            | ContentPart::ReasoningContent(_)
            | ContentPart::Custom(_) => {}
        }
    }
    if blocks.is_empty() {
        blocks.push(json!({"type": "text", "text": ""}));
    }
    blocks
}

fn anthropic_assistant_content(content: MessageContent) -> Vec<Value> {
    let mut blocks = Vec::new();
    for part in content.into_parts() {
        match part {
            ContentPart::Text(text) => {
                if !text.trim().is_empty() {
                    blocks.push(json!({"type": "text", "text": text}));
                }
            }
            ContentPart::ToolCall(call) => {
                if let Some(signatures) = &call.thought_signatures {
                    for signature in signatures {
                        if let Some(raw) = signature.strip_prefix("anthropic-thinking:")
                            && let Ok(block) = serde_json::from_str::<Value>(raw)
                            && matches!(
                                block.get("type").and_then(Value::as_str),
                                Some("thinking" | "redacted_thinking")
                            )
                        {
                            blocks.push(block);
                        }
                    }
                }
                blocks.push(json!({
                    "type": "tool_use",
                    "id": call.call_id,
                    "name": map_tool_name_to_claude(&call.fn_name),
                    "input": call.fn_arguments,
                }));
            }
            // Signed thinking blocks travel on the following tool call.
            ContentPart::ThoughtSignature(_) | ContentPart::ReasoningContent(_) => {}
            ContentPart::Binary(_) | ContentPart::ToolResponse(_) | ContentPart::Custom(_) => {}
        }
    }
    blocks
}

fn anthropic_tool_result_content(content: MessageContent) -> Vec<Value> {
    let mut blocks = Vec::new();
    for part in content.into_parts() {
        match part {
            ContentPart::ToolResponse(response) => blocks.push(json!({
                "type": "tool_result",
                "tool_use_id": response.call_id,
                "content": response.content,
            })),
            ContentPart::Text(text) => {
                if !text.trim().is_empty() {
                    blocks.push(json!({"type": "text", "text": text}));
                }
            }
            ContentPart::ToolCall(_)
            | ContentPart::Binary(_)
            | ContentPart::ThoughtSignature(_)
            | ContentPart::ReasoningContent(_)
            | ContentPart::Custom(_) => {}
        }
    }
    blocks
}

fn anthropic_tool_schema(tool: genai::chat::Tool) -> Value {
    json!({
        "name": map_tool_name_to_claude(tool.name.as_str()),
        "description": tool.description.unwrap_or_default(),
        "input_schema": tool.schema.unwrap_or_else(|| json!({
            "type": "object",
            "properties": {},
            "additionalProperties": false,
        })),
    })
}

fn merge_anthropic_messages(messages: Vec<Value>) -> Vec<Value> {
    let mut merged: Vec<Value> = Vec::new();
    for message in messages {
        let role = message.get("role").and_then(Value::as_str).unwrap_or("");
        if let Some(previous) = merged.last_mut()
            && previous.get("role").and_then(Value::as_str) == Some(role)
        {
            merge_message_content(previous, &message);
            continue;
        }
        merged.push(message);
    }
    merged
}

fn drop_leading_non_user_messages(messages: &mut Vec<Value>) {
    let first_user = messages
        .iter()
        .position(|message| message.get("role").and_then(Value::as_str) == Some("user"));
    match first_user {
        Some(0) => {}
        Some(index) => {
            messages.drain(0..index);
        }
        None => messages.clear(),
    }
}

fn merge_message_content(previous: &mut Value, next: &Value) {
    let previous_content = previous.get_mut("content");
    let next_content = next
        .get("content")
        .cloned()
        .unwrap_or(Value::String(String::new()));
    let Some(previous_content) = previous_content else {
        previous["content"] = next_content;
        return;
    };

    let merged = match (std::mem::take(previous_content), next_content) {
        (Value::String(mut previous), Value::String(next)) => {
            previous.push('\n');
            previous.push_str(&next);
            Value::String(previous)
        }
        (Value::Array(mut previous), Value::Array(next)) => {
            previous.extend(next);
            Value::Array(previous)
        }
        (Value::String(previous), Value::Array(mut next)) => {
            let mut merged = vec![json!({"type": "text", "text": previous})];
            merged.append(&mut next);
            Value::Array(merged)
        }
        (Value::Array(mut previous), Value::String(next)) => {
            previous.push(json!({"type": "text", "text": next}));
            Value::Array(previous)
        }
        (_, next) => next,
    };
    *previous_content = merged;
}

fn clean_orphaned_tool_pairs(messages: Vec<Value>) -> Vec<Value> {
    let mut cleaned = Vec::new();
    let mut previous_tool_use_ids: Vec<String> = Vec::new();
    for message in messages {
        let role = message.get("role").and_then(Value::as_str).unwrap_or("");
        let Some(content) = message.get("content").and_then(Value::as_array) else {
            previous_tool_use_ids.clear();
            cleaned.push(message);
            continue;
        };

        if role == "assistant" {
            previous_tool_use_ids = content
                .iter()
                .filter(|block| block.get("type").and_then(Value::as_str) == Some("tool_use"))
                .filter_map(|block| block.get("id").and_then(Value::as_str).map(str::to_string))
                .collect();
            cleaned.push(message);
            continue;
        }

        if role == "user"
            && content
                .iter()
                .any(|block| block.get("type").and_then(Value::as_str) == Some("tool_result"))
        {
            let filtered = content
                .iter()
                .filter(|block| {
                    block.get("type").and_then(Value::as_str) != Some("tool_result")
                        || block
                            .get("tool_use_id")
                            .and_then(Value::as_str)
                            .is_some_and(|id| {
                                previous_tool_use_ids.iter().any(|use_id| use_id == id)
                            })
                })
                .cloned()
                .collect::<Vec<_>>();
            if !filtered.is_empty() {
                let mut message = message;
                message["content"] = Value::Array(filtered);
                cleaned.push(message);
            }
        } else {
            previous_tool_use_ids.clear();
            cleaned.push(message);
        }
    }
    cleaned
}

fn first_user_text(messages: &[Value]) -> String {
    for message in messages {
        if message.get("role").and_then(Value::as_str) != Some("user") {
            continue;
        }
        let Some(content) = message.get("content") else {
            return String::new();
        };
        if let Some(text) = content.as_str() {
            return text.to_string();
        }
        if let Some(blocks) = content.as_array() {
            for block in blocks {
                if block.get("type").and_then(Value::as_str) == Some("text")
                    && let Some(text) = block.get("text").and_then(Value::as_str)
                {
                    return text.to_string();
                }
            }
        }
    }
    String::new()
}

/// Accumulator for Anthropic SSE streams. Mirrors the content-block model
/// Anthropic exposes: `content_block_start` opens a block at an index;
/// `content_block_delta` carries either `text_delta` (for text blocks) or
/// `input_json_delta` (for tool_use blocks, with `partial_json` to
/// concatenate); `message_delta` carries final usage; `message_stop`
/// closes the stream.
struct AnthropicStreamState {
    requested_model: String,
    provider_model: Option<String>,
    blocks: Vec<StreamBlock>,
    usage: Usage,
    done: bool,
    error: Option<String>,
}

enum StreamBlock {
    Text(String),
    Thinking(Value),
    Tool {
        id: String,
        name: String,
        json: String,
    },
}

impl AnthropicStreamState {
    fn new(model: &str) -> Self {
        Self {
            requested_model: model.to_string(),
            provider_model: None,
            blocks: Vec::new(),
            usage: Usage::default(),
            done: false,
            error: None,
        }
    }

    fn apply(&mut self, payload: &Value, on_delta: DeltaCallback<'_>) {
        let event_type = payload
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        match event_type {
            "message_start" => {
                if let Some(message) = payload.get("message") {
                    self.provider_model = message
                        .get("model")
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    if let Some(usage) = message.get("usage") {
                        self.merge_usage(usage);
                    }
                }
            }
            "content_block_start" => {
                let index = payload.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let block = payload.get("content_block").cloned().unwrap_or(Value::Null);
                let kind = block
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                self.ensure_block(index);
                match kind {
                    "text" => {
                        let initial = block
                            .get("text")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        self.blocks[index] = StreamBlock::Text(initial.clone());
                        if !initial.is_empty() {
                            on_delta(&initial);
                        }
                    }
                    "thinking" | "redacted_thinking" => {
                        self.blocks[index] = StreamBlock::Thinking(block);
                    }
                    "tool_use" => {
                        self.blocks[index] = StreamBlock::Tool {
                            id: block
                                .get("id")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                            name: block
                                .get("name")
                                .and_then(Value::as_str)
                                .map(map_tool_name_from_claude)
                                .unwrap_or_default(),
                            json: String::new(),
                        };
                    }
                    _ => {}
                }
            }
            "content_block_delta" => {
                let index = payload.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let delta = payload.get("delta").cloned().unwrap_or(Value::Null);
                let delta_type = delta
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                self.ensure_block(index);
                match delta_type {
                    "text_delta" => {
                        let text = delta
                            .get("text")
                            .and_then(Value::as_str)
                            .unwrap_or_default();
                        if text.is_empty() {
                            return;
                        }
                        if let StreamBlock::Text(buffer) = &mut self.blocks[index] {
                            buffer.push_str(text);
                        } else {
                            self.blocks[index] = StreamBlock::Text(text.to_string());
                        }
                        on_delta(text);
                    }
                    "input_json_delta" => {
                        let partial = delta
                            .get("partial_json")
                            .and_then(Value::as_str)
                            .unwrap_or_default();
                        if let StreamBlock::Tool { json, .. } = &mut self.blocks[index] {
                            json.push_str(partial);
                        }
                    }
                    "thinking_delta" => {
                        if let StreamBlock::Thinking(block) = &mut self.blocks[index] {
                            let previous = block
                                .get("thinking")
                                .and_then(Value::as_str)
                                .unwrap_or_default();
                            let next = delta
                                .get("thinking")
                                .and_then(Value::as_str)
                                .unwrap_or_default();
                            block["thinking"] = Value::String(format!("{previous}{next}"));
                        }
                    }
                    "signature_delta" => {
                        if let StreamBlock::Thinking(block) = &mut self.blocks[index] {
                            block["signature"] =
                                delta.get("signature").cloned().unwrap_or(Value::Null);
                        }
                    }
                    _ => {}
                }
            }
            "message_delta" => {
                if let Some(usage) = payload.get("usage") {
                    self.merge_usage(usage);
                }
            }
            "message_stop" => self.done = true,
            "error" => {
                let message = payload
                    .get("error")
                    .and_then(|error| error.get("message"))
                    .and_then(Value::as_str)
                    .or_else(|| payload.get("message").and_then(Value::as_str))
                    .unwrap_or("stream error");
                self.error = Some(message.to_string());
                self.done = true;
                tracing::warn!("anthropic stream error frame");
            }
            _ => {}
        }
    }

    fn ensure_block(&mut self, index: usize) {
        while self.blocks.len() <= index {
            self.blocks.push(StreamBlock::Text(String::new()));
        }
    }

    fn merge_usage(&mut self, usage: &Value) {
        let input = usage
            .get("input_tokens")
            .and_then(Value::as_i64)
            .map(|value| value as i32);
        let output = usage
            .get("output_tokens")
            .and_then(Value::as_i64)
            .map(|value| value as i32);
        if let Some(value) = input {
            self.usage.prompt_tokens = Some(value);
        }
        if let Some(value) = output {
            self.usage.completion_tokens = Some(value);
        }
        if let (Some(input), Some(output)) =
            (self.usage.prompt_tokens, self.usage.completion_tokens)
        {
            self.usage.total_tokens = Some(input + output);
        }
        let cache_creation = usage
            .get("cache_creation_input_tokens")
            .and_then(Value::as_i64)
            .map(|value| value as i32);
        let cache_read = usage
            .get("cache_read_input_tokens")
            .and_then(Value::as_i64)
            .map(|value| value as i32);
        if cache_creation.is_some() || cache_read.is_some() {
            self.usage.prompt_tokens_details = Some(PromptTokensDetails {
                cache_creation_tokens: cache_creation,
                cache_creation_details: None,
                cached_tokens: cache_read,
                audio_tokens: None,
            });
        }
        self.usage.compact_details();
    }

    fn into_response(self) -> ChatResponse {
        let mut parts = Vec::new();
        let mut pending_thinking = Vec::new();
        for block in self.blocks {
            match block {
                StreamBlock::Text(text) => {
                    if !text.is_empty() {
                        parts.push(ContentPart::Text(text));
                    }
                }
                StreamBlock::Thinking(block) => {
                    pending_thinking.push(format!("anthropic-thinking:{block}"));
                }
                StreamBlock::Tool { id, name, json } => {
                    let fn_arguments = if json.trim().is_empty() {
                        json!({})
                    } else {
                        serde_json::from_str(&json).unwrap_or(json!({}))
                    };
                    parts.push(ContentPart::ToolCall(ToolCall {
                        call_id: id,
                        fn_name: name,
                        fn_arguments,
                        thought_signatures: (!pending_thinking.is_empty())
                            .then(|| std::mem::take(&mut pending_thinking)),
                    }));
                }
            }
        }
        let requested = normalize_anthropic_model(&self.requested_model);
        let provider = self.provider_model.unwrap_or_else(|| requested.clone());
        ChatResponse {
            content: MessageContent::from_parts(parts),
            reasoning_content: None,
            model_iden: ModelIden::new(AdapterKind::Anthropic, requested),
            provider_model_iden: ModelIden::new(AdapterKind::Anthropic, provider),
            stop_reason: None,
            response_id: None,
            usage: self.usage,
            captured_raw_body: None,
        }
    }
}

fn anthropic_response_to_chat_response(data: Value, requested_model: &str) -> Result<ChatResponse> {
    let mut parts = Vec::new();
    let mut pending_thinking = Vec::new();
    if let Some(blocks) = data.get("content").and_then(Value::as_array) {
        for block in blocks {
            match block.get("type").and_then(Value::as_str).unwrap_or("") {
                "thinking" | "redacted_thinking" => {
                    pending_thinking.push(format!("anthropic-thinking:{block}"));
                }
                "text" => {
                    if let Some(text) = block.get("text").and_then(Value::as_str)
                        && !text.is_empty()
                    {
                        parts.push(ContentPart::Text(text.to_string()));
                    }
                }
                "tool_use" => {
                    let call_id = block
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    let fn_name = block
                        .get("name")
                        .and_then(Value::as_str)
                        .map(map_tool_name_from_claude)
                        .unwrap_or_default();
                    let fn_arguments = block.get("input").cloned().unwrap_or_else(|| json!({}));
                    parts.push(ContentPart::ToolCall(ToolCall {
                        call_id,
                        fn_name,
                        fn_arguments,
                        thought_signatures: (!pending_thinking.is_empty())
                            .then(|| std::mem::take(&mut pending_thinking)),
                    }));
                }
                _ => {}
            }
        }
    }

    let provider_model = data
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| normalize_anthropic_model(requested_model));
    let mut usage = Usage::default();
    if let Some(raw_usage) = data.get("usage") {
        let input_tokens = raw_usage
            .get("input_tokens")
            .and_then(Value::as_i64)
            .map(|value| value as i32);
        let output_tokens = raw_usage
            .get("output_tokens")
            .and_then(Value::as_i64)
            .map(|value| value as i32);
        usage.prompt_tokens = input_tokens;
        usage.completion_tokens = output_tokens;
        usage.total_tokens = input_tokens
            .zip(output_tokens)
            .map(|(input, output)| input + output);
        let cache_creation = raw_usage
            .get("cache_creation_input_tokens")
            .and_then(Value::as_i64)
            .map(|value| value as i32);
        let cache_read = raw_usage
            .get("cache_read_input_tokens")
            .and_then(Value::as_i64)
            .map(|value| value as i32);
        if cache_creation.is_some() || cache_read.is_some() {
            usage.prompt_tokens_details = Some(PromptTokensDetails {
                cache_creation_tokens: cache_creation,
                cache_creation_details: None,
                cached_tokens: cache_read,
                audio_tokens: None,
            });
        }
        usage.compact_details();
    }

    let requested_model = normalize_anthropic_model(requested_model);
    Ok(ChatResponse {
        content: MessageContent::from_parts(parts),
        reasoning_content: None,
        model_iden: ModelIden::new(AdapterKind::Anthropic, requested_model),
        provider_model_iden: ModelIden::new(AdapterKind::Anthropic, provider_model),
        stop_reason: None,
        response_id: None,
        usage,
        captured_raw_body: None,
    })
}

fn anthropic_oauth_headers(access_token: &str) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert("content-type", "application/json".parse().unwrap());
    headers.insert("accept", "application/json".parse().unwrap());
    headers.insert(
        "authorization",
        format!("Bearer {access_token}").parse().unwrap(),
    );
    headers.insert("anthropic-version", "2023-06-01".parse().unwrap());
    headers.insert(
        "user-agent",
        format!("claude-cli/{CLAUDE_CODE_VERSION} (external, cli)")
            .parse()
            .unwrap(),
    );
    headers.insert("x-app", "cli".parse().unwrap());
    headers.insert(
        "anthropic-dangerous-direct-browser-access",
        "true".parse().unwrap(),
    );
    headers.insert("x-stainless-arch", "x64".parse().unwrap());
    headers.insert("x-stainless-lang", "js".parse().unwrap());
    headers.insert("x-stainless-os", "Linux".parse().unwrap());
    headers.insert("x-stainless-package-version", "0.70.0".parse().unwrap());
    headers.insert("x-stainless-runtime", "node".parse().unwrap());
    headers.insert("x-stainless-runtime-version", "v24.3.0".parse().unwrap());
    headers.insert("x-stainless-retry-count", "0".parse().unwrap());
    headers.insert("x-stainless-timeout", "600".parse().unwrap());
    headers.insert(
        "anthropic-beta",
        "claude-code-20250219,oauth-2025-04-20,interleaved-thinking-2025-05-14"
            .parse()
            .unwrap(),
    );
    headers
}

fn normalize_anthropic_model(model: &str) -> String {
    let model = strip_slash_provider(model.trim(), "anthropic");
    match model {
        "claude-opus-4-6" => "claude-opus-4-6",
        "claude-opus-4-5" => "claude-opus-4-5-20251101",
        "claude-sonnet-4-5" => "claude-sonnet-4-5-20250929",
        "claude-haiku-4-5" => "claude-haiku-4-5-20251001",
        other => other,
    }
    .to_string()
}

fn billing_header(first_user_text: &str) -> String {
    let chars = [4usize, 7, 20]
        .into_iter()
        .map(|index| first_user_text.chars().nth(index).unwrap_or('0'))
        .collect::<String>();
    let raw = format!("{CLAUDE_CODE_SALT}{chars}[object Object]");
    let hash = format!("{:x}", Sha256::digest(raw.as_bytes()));
    let entrypoint = env::var("CLAUDE_CODE_ENTRYPOINT").unwrap_or_else(|_| "unknown".to_string());
    format!(
        "x-anthropic-billing-header: cc_version={}.{}; cc_entrypoint={}; cch=00000;",
        CLAUDE_CODE_VERSION,
        &hash[..3],
        entrypoint
    )
}

fn map_tool_name_to_claude(name: &str) -> String {
    match name {
        "bash" => "Bash".to_string(),
        "read_file" => "Read".to_string(),
        "write_file" => "Write".to_string(),
        "edit_file" => "Edit".to_string(),
        "list_directory" => "Glob".to_string(),
        "grep_search" => "Grep".to_string(),
        "web_search" => "WebSearch".to_string(),
        "fetch_webpage" => "WebFetch".to_string(),
        "memory_read" => "mcp__lethe__MemoryRead".to_string(),
        "memory_update" => "mcp__lethe__MemoryUpdate".to_string(),
        "memory_append" => "mcp__lethe__MemoryAppend".to_string(),
        "archival_search" => "mcp__lethe__ArchivalSearch".to_string(),
        "archival_insert" => "mcp__lethe__ArchivalInsert".to_string(),
        "conversation_search" => "mcp__lethe__ConversationSearch".to_string(),
        other => format!("mcp__lethe__{}", to_pascal_case(other)),
    }
}

fn map_tool_name_from_claude(name: &str) -> String {
    match name {
        "Bash" => "bash".to_string(),
        "Read" => "read_file".to_string(),
        "Write" => "write_file".to_string(),
        "Edit" => "edit_file".to_string(),
        "Glob" => "list_directory".to_string(),
        "Grep" => "grep_search".to_string(),
        "WebSearch" => "web_search".to_string(),
        "WebFetch" => "fetch_webpage".to_string(),
        "mcp__lethe__MemoryRead" => "memory_read".to_string(),
        "mcp__lethe__MemoryUpdate" => "memory_update".to_string(),
        "mcp__lethe__MemoryAppend" => "memory_append".to_string(),
        "mcp__lethe__ArchivalSearch" => "archival_search".to_string(),
        "mcp__lethe__ArchivalInsert" => "archival_insert".to_string(),
        "mcp__lethe__ConversationSearch" => "conversation_search".to_string(),
        other if other.starts_with("mcp__") => other
            .split("__")
            .nth(2)
            .map(to_snake_case)
            .unwrap_or_else(|| to_snake_case(other)),
        other if other.starts_with("mcp_") => to_snake_case(&other[4..]),
        other => to_snake_case(other),
    }
}

fn to_pascal_case(name: &str) -> String {
    name.split('_')
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect()
}

fn to_snake_case(name: &str) -> String {
    let mut output = String::new();
    let mut previous_lower_or_digit = false;
    for ch in name.chars() {
        if ch == '-' || ch == ' ' {
            if !output.ends_with('_') {
                output.push('_');
            }
            previous_lower_or_digit = false;
            continue;
        }
        if ch.is_ascii_uppercase() {
            if previous_lower_or_digit && !output.ends_with('_') {
                output.push('_');
            }
            output.push(ch.to_ascii_lowercase());
            previous_lower_or_digit = false;
        } else {
            output.push(ch.to_ascii_lowercase());
            previous_lower_or_digit = ch.is_ascii_lowercase() || ch.is_ascii_digit();
        }
    }
    output.trim_matches('_').to_string()
}

pub fn build_chat_request(messages: Vec<LlmMessage>) -> ChatRequest {
    ChatRequest::new(messages.into_iter().map(into_chat_message).collect())
}

fn into_chat_message(message: LlmMessage) -> ChatMessage {
    use genai::chat::MessageOptions;
    let LlmMessage {
        role,
        content,
        attachments,
        tool_calls,
        tool_responses,
        cache_control,
    } = message;

    // Tool-result-only user message → genai expects a content with ToolResponse
    // parts. Mirrors what the in-turn tool loop emits via ToolResponse::new.
    // Role must be `Tool`, not `User`: genai's OpenAI adapter only emits the
    // required `role:"tool"` message (with tool_call_id) for ChatRole::Tool. As
    // ChatRole::User the strict OpenAI API rejects the turn ("an assistant
    // message with 'tool_calls' must be followed by tool messages ..."). The
    // Anthropic path treats both roles identically (tool_result block under a
    // user message), so this is a no-op there.
    if role == LlmRole::User && !tool_responses.is_empty() {
        let mut parts = Vec::new();
        for response in tool_responses {
            parts.push(ContentPart::ToolResponse(ToolResponse::new(
                response.call_id,
                response.content,
            )));
        }
        let mut chat = ChatMessage {
            role: ChatRole::Tool,
            content: MessageContent::from_parts(parts),
            options: None,
        };
        if let Some(hint) = cache_control {
            chat.options = Some(MessageOptions::from(cache_hint_to_genai(hint)));
        }
        return chat;
    }

    // Assistant message that includes tool calls → text part(s) + ToolCall parts.
    if role == LlmRole::Assistant && !tool_calls.is_empty() {
        let mut parts = Vec::new();
        if !content.trim().is_empty() {
            parts.push(ContentPart::Text(content));
        }
        for call in tool_calls {
            parts.push(ContentPart::ToolCall(ToolCall {
                call_id: call.call_id,
                fn_name: call.fn_name,
                fn_arguments: call.fn_arguments,
                thought_signatures: call.thought_signatures,
            }));
        }
        let mut chat = ChatMessage::assistant(MessageContent::from_parts(parts));
        if let Some(hint) = cache_control {
            chat.options = Some(MessageOptions::from(cache_hint_to_genai(hint)));
        }
        return chat;
    }

    let content = into_message_content(content, attachments);
    let mut chat = match role {
        LlmRole::System => ChatMessage::system(content),
        LlmRole::User => ChatMessage::user(content),
        LlmRole::Assistant => ChatMessage::assistant(content),
    };
    if let Some(hint) = cache_control {
        chat.options = Some(MessageOptions::from(cache_hint_to_genai(hint)));
    }
    chat
}

fn cache_hint_to_genai(hint: CacheHint) -> genai::chat::CacheControl {
    match hint {
        CacheHint::Ephemeral => genai::chat::CacheControl::Ephemeral,
        // Upstream's Ephemeral1h is what the fork used to call Persistent.
        CacheHint::Persistent => genai::chat::CacheControl::Ephemeral1h,
    }
}

fn into_message_content(content: String, attachments: Vec<LlmAttachment>) -> MessageContent {
    if attachments.is_empty() {
        return MessageContent::from(content);
    }
    let mut parts = Vec::new();
    if !content.trim().is_empty() {
        parts.push(ContentPart::from_text(content));
    }
    parts.extend(attachments.into_iter().map(|attachment| {
        ContentPart::from_binary_base64(
            attachment.content_type,
            attachment.base64_content,
            attachment.name,
        )
    }));
    MessageContent::from_parts(parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aux_model_falls_back_to_main_model() {
        let config = LlmRouterConfig {
            model: "gpt-5".to_string(),
            aux_model: String::new(),
            tool_model: String::new(),
            provider: String::new(),
            api_base: String::new(),
            max_output_tokens: 100,
            temperature_millidegrees: 500,
            auth: RouterAuth::default(),
        };

        assert_eq!(config.model_for(false), "gpt-5");
        assert_eq!(config.model_for(true), "gpt-5");
    }

    #[test]
    fn has_tool_model_only_when_set_and_distinct() {
        let mut config = LlmRouterConfig {
            model: "gemma".to_string(),
            aux_model: String::new(),
            tool_model: String::new(),
            provider: String::new(),
            api_base: String::new(),
            max_output_tokens: 100,
            temperature_millidegrees: 500,
            auth: RouterAuth::default(),
        };
        // Unset -> no switching.
        assert!(!config.has_tool_model());
        assert_eq!(config.tool_model(), "");
        // Same as primary -> switching would be a no-op, so report none.
        config.tool_model = "gemma".to_string();
        assert!(!config.has_tool_model());
        // Distinct -> switch.
        config.tool_model = "deepseek".to_string();
        assert!(config.has_tool_model());
        assert_eq!(config.tool_model(), "deepseek");
    }

    #[test]
    fn retryable_status_codes() {
        for code in [429u16, 500, 502, 503, 504] {
            assert!(is_retryable_status(code), "{code} should be retryable");
        }
        for code in [400u16, 401, 403, 404, 422, 200] {
            assert!(!is_retryable_status(code), "{code} should not be retryable");
        }
    }

    #[test]
    fn error_classification_returns_safe_classes() {
        let out_of_credits = anyhow::anyhow!("LLM streaming chat request failed")
            .context("Status: 402 Payment Required Body: {\"message\":\"Out of credits\"}");
        assert_eq!(classify_error(&out_of_credits), ErrorClass::OutOfCredits);

        let context = anyhow::anyhow!("provider error")
            .context("context_length_exceeded: maximum context length reached");
        assert_eq!(classify_error(&context), ErrorClass::ContextLength);

        let rate_limited = anyhow::anyhow!("HTTP 429 Too Many Requests");
        assert_eq!(classify_error(&rate_limited), ErrorClass::RateLimited);

        let incomplete = anyhow::anyhow!("OpenAI OAuth stream ended before completion");
        assert_eq!(classify_error(&incomplete), ErrorClass::StreamIncomplete);
    }

    async fn read_test_http_request(stream: &mut tokio::net::TcpStream) -> String {
        use tokio::io::AsyncReadExt;

        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let header_end = loop {
            let n = stream.read(&mut tmp).await.unwrap();
            assert!(n > 0, "http client closed before sending request headers");
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
                break pos + 4;
            }
        };
        let headers = String::from_utf8_lossy(&buf[..header_end]).to_string();
        let content_length = headers
            .lines()
            .skip(1)
            .filter_map(|line| line.split_once(':'))
            .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
            .and_then(|(_, value)| value.trim().parse::<usize>().ok())
            .unwrap_or(0);
        while buf.len() < header_end + content_length {
            let n = stream.read(&mut tmp).await.unwrap();
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        headers
    }

    async fn write_test_http_response(
        stream: &mut tokio::net::TcpStream,
        content_type: &str,
        body: &str,
    ) {
        use tokio::io::AsyncWriteExt;

        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(response.as_bytes()).await.unwrap();
    }

    struct ScriptedLlmServer {
        base_url: String,
        requests: Arc<std::sync::atomic::AtomicUsize>,
        task: tokio::task::JoinHandle<()>,
    }

    impl Drop for ScriptedLlmServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    async fn start_scripted_llm_server(responses: Vec<(String, String)>) -> ScriptedLlmServer {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let requests = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let requests_clone = requests.clone();
        let task = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let requests = requests_clone.clone();
                let responses = responses.clone();
                tokio::spawn(async move {
                    let _ = read_test_http_request(&mut stream).await;
                    let index = requests.fetch_add(1, Ordering::SeqCst);
                    let (content_type, body) = responses
                        .get(index)
                        .or_else(|| responses.last())
                        .cloned()
                        .unwrap_or_else(|| ("application/json".to_string(), "{}".to_string()));
                    write_test_http_response(&mut stream, &content_type, &body).await;
                });
            }
        });
        ScriptedLlmServer {
            base_url: format!("http://{addr}/v1"),
            requests,
            task,
        }
    }

    fn test_router_for_base(base_url: &str, model: &str) -> LlmRouter {
        LlmRouter::new(LlmRouterConfig {
            model: model.to_string(),
            aux_model: String::new(),
            tool_model: String::new(),
            provider: "openai".to_string(),
            api_base: base_url.to_string(),
            max_output_tokens: 100,
            temperature_millidegrees: 500,
            auth: RouterAuth {
                openai_api_key: "test-key".to_string(),
                openrouter_api_key: String::new(),
                opencode_go_api_key: String::new(),
            },
        })
    }

    fn chat_completion_json(text: &str) -> String {
        json!({
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "test-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        })
        .to_string()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stream_error_before_text_falls_back_to_non_streaming() {
        let server = start_scripted_llm_server(vec![
            (
                "text/event-stream".to_string(),
                "data: {\"error\":{\"message\":\"temporary upstream failure\",\"type\":\"server_error\"}}\n\n"
                    .to_string(),
            ),
            ("application/json".to_string(), chat_completion_json("fallback reply")),
        ])
        .await;
        let router = test_router_for_base(&server.base_url, "test-model");
        let request = build_chat_request(vec![LlmMessage::user("hello")]);
        let deltas = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let captured = deltas.clone();
        let on_delta = move |chunk: &str| captured.lock().unwrap().push(chunk.to_string());

        let response = router
            .exec_chat_request_stream_with_model(request, "test-model", &on_delta, None)
            .await
            .unwrap();

        assert_eq!(response.first_text(), Some("fallback reply"));
        assert_eq!(*deltas.lock().unwrap(), vec!["fallback reply".to_string()]);
        assert_eq!(server.requests.load(Ordering::SeqCst), 2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stream_error_after_text_is_not_retried() {
        let server = start_scripted_llm_server(vec![
            (
                "text/event-stream".to_string(),
                concat!(
                    "data: {\"id\":\"chatcmpl-test\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"partial\"},\"finish_reason\":null}]}\n\n",
                    "data: {\"error\":{\"message\":\"temporary upstream failure\",\"type\":\"server_error\"}}\n\n"
                )
                .to_string(),
            ),
            ("application/json".to_string(), chat_completion_json("duplicate"))
        ])
        .await;
        let router = test_router_for_base(&server.base_url, "test-model");
        let request = build_chat_request(vec![LlmMessage::user("hello")]);
        let deltas = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let captured = deltas.clone();
        let on_delta = move |chunk: &str| captured.lock().unwrap().push(chunk.to_string());

        let error = router
            .exec_chat_request_stream_with_model(request, "test-model", &on_delta, None)
            .await
            .unwrap_err();

        assert_eq!(classify_error(&error), ErrorClass::ProviderUnavailable);
        assert_eq!(*deltas.lock().unwrap(), vec!["partial".to_string()]);
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn genai_http_error_retry_classification() {
        let mk = |code: u16| genai::Error::HttpError {
            status: reqwest::StatusCode::from_u16(code).unwrap(),
            canonical_reason: String::new(),
            body: String::new(),
        };
        assert!(genai_error_is_retryable(&mk(429)));
        assert!(genai_error_is_retryable(&mk(503)));
        assert!(!genai_error_is_retryable(&mk(400)));
        assert!(!genai_error_is_retryable(&mk(404)));
    }

    #[test]
    fn genai_backoff_is_bounded_and_increasing() {
        assert_eq!(genai_retry_backoff(0), Duration::from_secs(1));
        assert_eq!(genai_retry_backoff(1), Duration::from_secs(2));
        assert!(genai_retry_backoff(10) <= Duration::from_secs(4));
    }

    #[test]
    fn request_builder_accepts_core_roles() {
        let request = build_chat_request(vec![
            LlmMessage::system("system"),
            LlmMessage::user("hello"),
            LlmMessage::assistant("hi"),
        ]);

        assert_eq!(request.messages.len(), 3);
    }

    #[test]
    fn request_builder_preserves_user_binary_attachments() {
        let request = build_chat_request(vec![LlmMessage::user_with_attachments(
            "caption",
            vec![LlmAttachment {
                content_type: "image/png".to_string(),
                base64_content: "aGVsbG8=".to_string(),
                name: Some("photo.png".to_string()),
            }],
        )]);

        assert_eq!(request.messages.len(), 1);
        let parts = request.messages[0].content.parts();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].as_text(), Some("caption"));
        assert!(parts[1].is_image());
    }

    #[test]
    fn tool_results_serialize_as_tool_role() {
        // Regression: a reconstructed historical tool result must map to genai
        // ChatRole::Tool so the OpenAI adapter emits a `role:"tool"` message.
        // With ChatRole::User the strict OpenAI API 400s the whole turn with
        // "the following tool_call_ids did not have response messages".
        let request = build_chat_request(vec![
            LlmMessage::assistant_with_tool_calls(
                "",
                vec![HistoricalToolCall {
                    call_id: "call_1".to_string(),
                    fn_name: "calculator".to_string(),
                    fn_arguments: serde_json::json!({"expression": "2+2"}),
                    thought_signatures: None,
                }],
            ),
            LlmMessage::tool_results(vec![HistoricalToolResponse {
                call_id: "call_1".to_string(),
                content: "4".to_string(),
                source_message_id: None,
            }]),
        ]);

        assert_eq!(request.messages.len(), 2);
        assert!(matches!(request.messages[0].role, ChatRole::Assistant));
        assert!(
            matches!(request.messages[1].role, ChatRole::Tool),
            "historical tool results must serialize as ChatRole::Tool, not User"
        );
    }

    #[test]
    fn tool_results_still_render_as_anthropic_tool_result_block() {
        // The Anthropic path must be unchanged by the Tool-role mapping: tool
        // results still become a `tool_result` block under a user message.
        let body = anthropic_request_body(
            "claude-opus-4-6",
            build_chat_request(vec![
                LlmMessage::user("what is 2+2?"),
                LlmMessage::assistant_with_tool_calls(
                    "",
                    vec![HistoricalToolCall {
                        call_id: "call_1".to_string(),
                        fn_name: "calculator".to_string(),
                        fn_arguments: serde_json::json!({"expression": "2+2"}),
                        thought_signatures: None,
                    }],
                ),
                LlmMessage::tool_results(vec![HistoricalToolResponse {
                    call_id: "call_1".to_string(),
                    content: "4".to_string(),
                    source_message_id: None,
                }]),
            ]),
            &ChatOptions::default(),
        );
        let messages = body["messages"].as_array().unwrap();
        let tool_result = messages
            .iter()
            .flat_map(|m| m["content"].as_array().cloned().unwrap_or_default())
            .find(|block| block["type"] == "tool_result")
            .expect("a tool_result block must be present");
        assert_eq!(tool_result["tool_use_id"], "call_1");
        assert_eq!(tool_result["content"], "4");
    }

    #[test]
    fn anthropic_body_drops_leading_assistant_instead_of_inserting_continue() {
        let request = build_chat_request(vec![
            LlmMessage::assistant("orphaned prior assistant"),
            LlmMessage::user("real user message"),
        ]);

        let body = anthropic_request_body("claude-opus-4-6", request, &ChatOptions::default());
        let messages = body["messages"].as_array().unwrap();

        assert_eq!(messages[0]["role"], "user");
        assert_eq!(messages[0]["content"][0]["text"], "real user message");
        assert!(
            !serde_json::to_string(messages)
                .unwrap()
                .contains("[Continue]")
        );
    }

    #[test]
    fn anthropic_signed_thinking_survives_response_and_tool_replay() {
        let thinking = json!({"type":"thinking","thinking":"","signature":"signed"});
        let response = anthropic_response_to_chat_response(
            json!({
                "model":"claude-opus-5-5",
                "content":[thinking, {"type":"tool_use","id":"call_1","name":"lookup","input":{}}]
            }),
            "claude-opus-5-5",
        )
        .unwrap();
        let call = response.tool_calls()[0].clone();
        assert_eq!(call.thought_signatures.as_ref().unwrap().len(), 1);
        let replay =
            anthropic_assistant_content(MessageContent::from_parts(vec![ContentPart::ToolCall(
                call,
            )]));
        assert_eq!(replay[0], thinking);
        assert_eq!(replay[1]["type"], "tool_use");
    }

    #[test]
    fn anthropic_stream_captures_signed_thinking_for_tool_replay() {
        let mut state = AnthropicStreamState::new("claude-opus-5-5");
        let on_delta = |_: &str| {};
        state.apply(&json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}), &on_delta);
        state.apply(&json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"signed"}}), &on_delta);
        state.apply(&json!({"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"call_1","name":"lookup","input":{}}}), &on_delta);
        state.apply(&json!({"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{}"}}), &on_delta);
        let response = state.into_response();
        let signature = &response.tool_calls()[0]
            .thought_signatures
            .as_ref()
            .unwrap()[0];
        let block: Value =
            serde_json::from_str(signature.strip_prefix("anthropic-thinking:").unwrap()).unwrap();
        assert_eq!(block["signature"], "signed");
    }

    #[test]
    fn anthropic_stream_records_error_frame_as_failure() {
        let mut state = AnthropicStreamState::new("claude-opus-5-5");
        let on_delta = |_: &str| {};
        state.apply(
            &json!({"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}),
            &on_delta,
        );
        assert!(state.done);
        assert_eq!(state.error.as_deref(), Some("Overloaded"));
    }

    #[test]
    fn router_target_maps_openrouter_prefix_to_openai_compatible_endpoint() {
        let config = LlmRouterConfig {
            model: "openrouter/moonshotai/kimi-k2.6".to_string(),
            aux_model: String::new(),
            tool_model: String::new(),
            provider: String::new(),
            api_base: String::new(),
            max_output_tokens: 100,
            temperature_millidegrees: 500,
            auth: RouterAuth::default(),
        };

        let target = router_target_for_model(&config.model, &config).unwrap();

        assert_eq!(target.endpoint, OPENROUTER_ENDPOINT);
        assert_eq!(target.auth_env, "OPENROUTER_API_KEY");
        assert_eq!(target.adapter, AdapterKind::OpenAI);
        assert_eq!(target.model_name, "moonshotai/kimi-k2.6");
    }

    fn config_for(model: &str, provider: &str) -> LlmRouterConfig {
        LlmRouterConfig {
            model: model.to_string(),
            aux_model: String::new(),
            tool_model: String::new(),
            provider: provider.to_string(),
            api_base: String::new(),
            max_output_tokens: 100,
            temperature_millidegrees: 700,
            auth: RouterAuth::default(),
        }
    }

    #[test]
    fn direct_openai_reasoning_models_route_to_the_responses_adapter() {
        // GPT-5 and GPT-6 reasoning models reject function tools on /v1/chat/completions
        // and must go to /v1/responses, which supports tools + reasoning.
        for model in [
            "openai/gpt-6-astra",
            "openai/gpt-6-sol",
            "openai/gpt-6-luna",
            "openai/gpt-5.6-terra",
        ] {
            let config = config_for(model, "");
            let target = router_target_for_model(model, &config).unwrap();
            assert_eq!(
                target.adapter,
                AdapterKind::OpenAIResp,
                "{model} must use the Responses API"
            );
            assert_eq!(target.endpoint, OPENAI_ENDPOINT);
        }
    }

    #[test]
    fn direct_openai_non_reasoning_models_stay_on_chat_completions() {
        // gpt-5-chat* is conversational, not a reasoning model.
        for model in ["openai/gpt-5-chat-latest", "openai/gpt-4o"] {
            let config = config_for(model, "");
            let target = router_target_for_model(model, &config).unwrap();
            assert_eq!(
                target.adapter,
                AdapterKind::OpenAI,
                "{model} must stay on chat completions"
            );
        }
    }

    #[test]
    fn openrouter_gpt6_uses_responses() {
        let config = config_for("openrouter/openai/gpt-6-sol", "");
        let target = router_target_for_model(&config.model, &config).unwrap();
        assert_eq!(target.adapter, AdapterKind::OpenAIResp);
        assert_eq!(target.endpoint, OPENROUTER_ENDPOINT);
    }

    #[test]
    fn opencode_go_responses_model_uses_responses_adapter() {
        let model = "opencode-go/gpt-6-luna";
        let target = router_target_for_model(model, &config_for(model, "")).unwrap();
        assert_eq!(target.adapter, AdapterKind::OpenAIResp);
        assert_eq!(target.endpoint, OPENCODE_GO_ENDPOINT);
        assert_eq!(target.model_name, "gpt-6-luna");
    }

    #[test]
    fn models_rejecting_sampling_parameters_drop_temperature() {
        let config = config_for("gpt-6-sol", "openai");
        for model in [
            "gpt-6-astra",
            "gpt-6-sol",
            "gpt-6-luna",
            "openai/gpt-6-sol",
            "openrouter/openai/gpt-6-sol",
            "opencode-go/gpt-6-luna",
            "gpt-5.6-terra",
            "o3-mini",
            "claude-opus-5-5",
            "claude-fable-5-1",
            "claude-sonnet-5",
            "openrouter/anthropic/claude-opus-5.5",
        ] {
            assert!(
                config.chat_options(model).temperature.is_none(),
                "{model} rejects a non-default temperature"
            );
            assert_eq!(config.chat_options(model).max_tokens, Some(100));
        }
    }

    #[test]
    fn everything_else_keeps_its_temperature() {
        let config = config_for("claude-haiku-4-5", "anthropic");
        for model in [
            "claude-haiku-4-5",
            "gpt-5-chat-latest",
            "gpt-4o",
            // Relayed ids are normalized by the relay, so they are left alone.
            "openrouter/google/gemini-3.8-flash",
            "claude-haiku-4-5",
        ] {
            assert_eq!(
                config.chat_options(model).temperature,
                Some(0.7),
                "{model} must keep its configured temperature"
            );
        }
    }

    #[test]
    fn router_target_uses_configured_openrouter_provider_without_prefix() {
        let config = LlmRouterConfig {
            model: "moonshotai/kimi-k2.6".to_string(),
            aux_model: String::new(),
            tool_model: String::new(),
            provider: "openrouter".to_string(),
            api_base: String::new(),
            max_output_tokens: 100,
            temperature_millidegrees: 500,
            auth: RouterAuth::default(),
        };

        let target = router_target_for_model(&config.model, &config).unwrap();

        assert_eq!(target.endpoint, OPENROUTER_ENDPOINT);
        assert_eq!(target.auth_env, "OPENROUTER_API_KEY");
        assert_eq!(target.model_name, "moonshotai/kimi-k2.6");
    }

    #[test]
    fn router_target_normalizes_custom_openai_base_and_strips_prefix() {
        let config = LlmRouterConfig {
            model: "openai/gemma-4-31B-it-Q8_0.gguf".to_string(),
            aux_model: String::new(),
            tool_model: String::new(),
            provider: "openai".to_string(),
            api_base: "http://localhost:8090/v1".to_string(),
            max_output_tokens: 100,
            temperature_millidegrees: 500,
            auth: RouterAuth::default(),
        };

        let target = router_target_for_model(&config.model, &config).unwrap();

        assert_eq!(target.endpoint, "http://localhost:8090/v1/");
        assert_eq!(target.auth_env, "OPENAI_API_KEY");
        assert_eq!(target.adapter, AdapterKind::OpenAI);
        assert_eq!(target.model_name, "gemma-4-31B-it-Q8_0.gguf");
    }

    #[test]
    fn router_target_strips_anthropic_slash_prefix() {
        let config = LlmRouterConfig {
            model: "anthropic/claude-sonnet-4-6".to_string(),
            aux_model: String::new(),
            tool_model: String::new(),
            provider: String::new(),
            api_base: String::new(),
            max_output_tokens: 100,
            temperature_millidegrees: 500,
            auth: RouterAuth::default(),
        };

        let target = router_target_for_model(&config.model, &config).unwrap();

        assert_eq!(target.endpoint, ANTHROPIC_ENDPOINT);
        assert_eq!(target.auth_env, "ANTHROPIC_API_KEY");
        assert_eq!(target.adapter, AdapterKind::Anthropic);
        assert_eq!(target.model_name, "claude-sonnet-4-6");
    }

    #[test]
    fn openai_oauth_routes_when_provider_is_openai() {
        let mut config = LlmRouterConfig {
            model: "gpt-5.2".to_string(),
            aux_model: String::new(),
            tool_model: String::new(),
            provider: "openai".to_string(),
            api_base: String::new(),
            max_output_tokens: 100,
            temperature_millidegrees: 500,
            auth: RouterAuth::default(),
        };
        assert!(should_use_openai_oauth(&config.model, &config));

        config.model = "openai/gpt-5.2".to_string();
        config.provider = String::new();
        assert!(should_use_openai_oauth(&config.model, &config));
    }

    #[test]
    fn openai_oauth_skips_openrouter_and_custom_api_base() {
        // openrouter slash-prefix wins regardless of provider
        let config = LlmRouterConfig {
            model: "openrouter/openai/gpt-5.2".to_string(),
            aux_model: String::new(),
            tool_model: String::new(),
            provider: "openai".to_string(),
            api_base: String::new(),
            max_output_tokens: 100,
            temperature_millidegrees: 500,
            auth: RouterAuth::default(),
        };
        assert!(!should_use_openai_oauth(&config.model, &config));

        // custom api_base means the user wired their own gateway
        let config = LlmRouterConfig {
            model: "gpt-5.2".to_string(),
            aux_model: String::new(),
            tool_model: String::new(),
            provider: "openai".to_string(),
            api_base: "http://localhost:8080/v1/".to_string(),
            max_output_tokens: 100,
            temperature_millidegrees: 500,
            auth: RouterAuth::default(),
        };
        assert!(!should_use_openai_oauth(&config.model, &config));
    }

    #[test]
    fn openai_oauth_skipped_when_provider_is_unrelated() {
        let config = LlmRouterConfig {
            model: "claude-opus-4-6".to_string(),
            aux_model: String::new(),
            tool_model: String::new(),
            provider: "anthropic".to_string(),
            api_base: String::new(),
            max_output_tokens: 100,
            temperature_millidegrees: 500,
            auth: RouterAuth::default(),
        };
        assert!(!should_use_openai_oauth(&config.model, &config));
    }

    fn sample_anthropic_tokens(access_token: &str) -> AnthropicOAuthTokens {
        AnthropicOAuthTokens {
            access_token: Some(access_token.to_string()),
            refresh_token: Some("rt".to_string()),
            expires_at: Some(1_700_000_000.0),
            env_access_token: false,
        }
    }

    fn anthropic_token_dir_entries(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn anthropic_token_file_replaces_existing_file_and_leaves_no_temp_files() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("anthropic_oauth_tokens.json");
        fs::write(&path, "{\"access_token\":\"old\"}").unwrap();

        write_anthropic_oauth_tokens(&path, &sample_anthropic_tokens("new-access")).unwrap();

        let raw = fs::read_to_string(&path).unwrap();
        let parsed: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed["access_token"], json!("new-access"));
        assert_eq!(
            anthropic_token_dir_entries(tmp.path()),
            vec!["anthropic_oauth_tokens.json"]
        );
    }

    #[cfg(unix)]
    #[test]
    fn anthropic_token_file_is_0600_on_unix() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("anthropic_oauth_tokens.json");

        write_anthropic_oauth_tokens(&path, &sample_anthropic_tokens("secret")).unwrap();
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );

        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        write_anthropic_oauth_tokens(&path, &sample_anthropic_tokens("secret-2")).unwrap();
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    #[test]
    fn anthropic_token_file_preserves_old_file_and_cleans_temp_on_pre_rename_failure() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("anthropic_oauth_tokens.json");
        write_anthropic_oauth_tokens(&path, &sample_anthropic_tokens("old-token")).unwrap();
        let old_raw = fs::read_to_string(&path).unwrap();

        crate::llm::token_file::fail_next_write_before_rename();
        let error = write_anthropic_oauth_tokens(&path, &sample_anthropic_tokens("new-token"))
            .expect_err("pre-rename failure must surface as an error");
        assert!(!error.to_string().contains("new-token"));
        assert_eq!(fs::read_to_string(&path).unwrap(), old_raw);
        assert_eq!(
            anthropic_token_dir_entries(tmp.path()),
            vec!["anthropic_oauth_tokens.json"]
        );

        write_anthropic_oauth_tokens(&path, &sample_anthropic_tokens("after")).unwrap();
        assert_eq!(
            read_anthropic_oauth_tokens(&path)
                .unwrap()
                .access_token
                .as_deref(),
            Some("after")
        );
    }

    #[test]
    fn concurrent_anthropic_token_writes_do_not_collide_or_corrupt() {
        use std::sync::{Arc, Barrier};

        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("anthropic_oauth_tokens.json");
        write_anthropic_oauth_tokens(&path, &sample_anthropic_tokens("seed")).unwrap();

        let threads = 8;
        let barrier = Arc::new(Barrier::new(threads));
        let mut handles = Vec::new();
        for thread in 0..threads {
            let path = path.clone();
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                for i in 0..25 {
                    let tokens = sample_anthropic_tokens(&format!("access-{thread}-{i}"));
                    write_anthropic_oauth_tokens(&path, &tokens).unwrap();
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }

        let raw = fs::read_to_string(&path).unwrap();
        let parsed: Value = serde_json::from_str(&raw).unwrap();
        assert!(
            parsed["access_token"]
                .as_str()
                .is_some_and(|token| token.starts_with("access-"))
        );
        assert_eq!(
            anthropic_token_dir_entries(tmp.path()),
            vec!["anthropic_oauth_tokens.json"]
        );
    }

    fn expired_anthropic_tokens(access_token: &str, refresh_token: &str) -> AnthropicOAuthTokens {
        AnthropicOAuthTokens {
            access_token: Some(access_token.to_string()),
            refresh_token: Some(refresh_token.to_string()),
            expires_at: Some(unix_now_seconds() - 120.0),
            env_access_token: false,
        }
    }

    fn anthropic_refresh_test_client(path: &Path, token_url: &str) -> AnthropicOAuthClient {
        AnthropicOAuthClient {
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(5))
                .build()
                .unwrap(),
            token_file: path.to_path_buf(),
            token_url: token_url.to_string(),
            tokens: Arc::new(Mutex::new(expired_anthropic_tokens("old-at", "old-rt"))),
            refresh_lock: crate::llm::token_file::refresh_lock_for(path),
            request_gate: Arc::new(Semaphore::new(4)),
            rate_limit_until: Arc::new(Mutex::new(None)),
        }
    }

    #[tokio::test]
    async fn concurrent_anthropic_refreshes_single_flight_and_rotate_refresh_token() {
        use crate::llm::token_file::test_support::{MockResponse, MockServer};

        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("anthropic_oauth_tokens.json");
        write_anthropic_oauth_tokens(&path, &expired_anthropic_tokens("old-at", "old-rt")).unwrap();
        let server = MockServer::start(vec![
            MockResponse::json(
                200,
                json!({
                    "access_token": "new-at",
                    "refresh_token": "new-rt",
                    "expires_in": 3600
                }),
            )
            .with_delay(Duration::from_millis(150)),
        ])
        .await;

        let first = anthropic_refresh_test_client(&path, &server.url);
        let second = anthropic_refresh_test_client(&path, &server.url);
        let (first_result, second_result) =
            tokio::join!(first.ensure_access(), second.ensure_access());
        first_result.unwrap();
        second_result.unwrap();

        assert_eq!(server.request_count(), 1);
        let request: Value = serde_json::from_str(&server.requests().remove(0)).unwrap();
        assert_eq!(request["refresh_token"], json!("old-rt"));

        for client in [&first, &second] {
            let state = client.tokens.lock().await;
            assert_eq!(state.access_token.as_deref(), Some("new-at"));
            assert_eq!(state.refresh_token.as_deref(), Some("new-rt"));
        }
        let on_disk = read_anthropic_oauth_tokens(&path).unwrap();
        assert_eq!(on_disk.access_token.as_deref(), Some("new-at"));
        assert_eq!(on_disk.refresh_token.as_deref(), Some("new-rt"));

        first.ensure_access().await.unwrap();
        second.ensure_access().await.unwrap();
        assert_eq!(server.request_count(), 1);
    }

    #[tokio::test]
    async fn anthropic_refresh_waits_for_file_lock_and_reads_fresh_token_from_disk() {
        use crate::llm::token_file::test_support::MockServer;

        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("anthropic_oauth_tokens.json");
        write_anthropic_oauth_tokens(&path, &expired_anthropic_tokens("old-at", "old-rt")).unwrap();
        let server = MockServer::start(Vec::new()).await;
        let client = anthropic_refresh_test_client(&path, &server.url);
        let probe = client.clone();
        let file_lock = crate::llm::token_file::lock_token_file(&path)
            .await
            .unwrap();
        let mut task = tokio::spawn(async move {
            client
                .ensure_access()
                .await
                .map_err(|error| error.to_string())
        });

        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!task.is_finished(), "refresh must wait for the file lock");
        assert_eq!(server.request_count(), 0);

        let fresh = AnthropicOAuthTokens {
            access_token: Some("external-at".to_string()),
            refresh_token: Some("external-rt".to_string()),
            expires_at: Some(unix_now_seconds() + 3600.0),
            env_access_token: false,
        };
        write_anthropic_oauth_tokens(&path, &fresh).unwrap();
        drop(file_lock);

        let joined = tokio::time::timeout(Duration::from_secs(5), &mut task)
            .await
            .expect("refresh should finish after the file lock is released");
        joined
            .expect("refresh task panicked")
            .expect("refresh should reuse the fresh token from disk");

        assert_eq!(server.request_count(), 0);
        let state = probe.tokens.lock().await;
        assert_eq!(state.access_token.as_deref(), Some("external-at"));
        assert_eq!(state.refresh_token.as_deref(), Some("external-rt"));
        let on_disk = read_anthropic_oauth_tokens(&path).unwrap();
        assert_eq!(on_disk.access_token.as_deref(), Some("external-at"));
    }

    #[tokio::test]
    async fn anthropic_refresh_failure_releases_locks_and_allows_retry() {
        use crate::llm::token_file::test_support::{MockResponse, MockServer};

        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("anthropic_oauth_tokens.json");
        write_anthropic_oauth_tokens(&path, &expired_anthropic_tokens("old-at", "old-rt")).unwrap();
        let server = MockServer::start(vec![
            MockResponse::json(500, json!({"error": "temporary failure"})),
            MockResponse::json(
                200,
                json!({
                    "access_token": "retry-at",
                    "refresh_token": "retry-rt",
                    "expires_in": 3600
                }),
            ),
        ])
        .await;
        let client = anthropic_refresh_test_client(&path, &server.url);

        let error = client
            .ensure_access()
            .await
            .expect_err("HTTP failure must fail the refresh");
        assert!(!error.to_string().contains("old-rt"));
        assert_eq!(server.request_count(), 1);
        let unchanged = read_anthropic_oauth_tokens(&path).unwrap();
        assert_eq!(unchanged.access_token.as_deref(), Some("old-at"));
        assert_eq!(unchanged.refresh_token.as_deref(), Some("old-rt"));

        client.ensure_access().await.unwrap();
        assert_eq!(server.request_count(), 2);
        let state = client.tokens.lock().await;
        assert_eq!(state.access_token.as_deref(), Some("retry-at"));
        assert_eq!(state.refresh_token.as_deref(), Some("retry-rt"));
    }

    #[tokio::test]
    async fn anthropic_refresh_coordinates_across_processes() {
        use crate::llm::token_file::test_support::{MockResponse, MockServer, RefreshChildGate};

        if let Some(gate) = RefreshChildGate::from_env() {
            let client = anthropic_refresh_test_client(&gate.token_file, &gate.token_url);
            gate.signal_ready();
            gate.wait_until_go().await;
            let result = client.ensure_access().await;
            let (access_token, refresh_token) = {
                let state = client.tokens.lock().await;
                (state.access_token.clone(), state.refresh_token.clone())
            };
            let outcome = result.as_ref().map(|_| ()).map_err(ToString::to_string);
            gate.write_result(&outcome, access_token.as_deref(), refresh_token.as_deref());
            result.expect("child refresh must succeed");
            return;
        }

        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("anthropic_oauth_tokens.json");
        write_anthropic_oauth_tokens(&path, &expired_anthropic_tokens("old-at", "old-rt")).unwrap();
        let server = MockServer::start(vec![
            MockResponse::json(
                200,
                json!({
                    "access_token": "new-at",
                    "refresh_token": "new-rt",
                    "expires_in": 3600
                }),
            )
            .with_delay(Duration::from_millis(300)),
        ])
        .await;

        let client = anthropic_refresh_test_client(&path, &server.url);
        let gate = RefreshChildGate::new(tmp.path(), &path, &server.url);
        let module = module_path!();
        let test_name = format!(
            "{}::anthropic_refresh_coordinates_across_processes",
            module.strip_prefix("lethe::").unwrap_or(module)
        );
        let child = gate.spawn_child(&test_name);
        gate.wait_for_ready().await;
        gate.signal_go();
        client
            .ensure_access()
            .await
            .expect("parent refresh must succeed");
        gate.wait_for_child(child).await;

        assert_eq!(server.request_count(), 1);
        let request: Value = serde_json::from_str(&server.requests().remove(0)).unwrap();
        assert_eq!(request["refresh_token"], json!("old-rt"));

        let state = client.tokens.lock().await;
        assert_eq!(state.access_token.as_deref(), Some("new-at"));
        assert_eq!(state.refresh_token.as_deref(), Some("new-rt"));
        drop(state);

        let child_result = gate.read_result();
        assert_eq!(
            child_result["ok"],
            json!(true),
            "child result: {child_result}"
        );
        assert_eq!(child_result["access_token"], json!("new-at"));
        assert_eq!(child_result["refresh_token"], json!("new-rt"));

        let on_disk = read_anthropic_oauth_tokens(&path).unwrap();
        assert_eq!(on_disk.access_token.as_deref(), Some("new-at"));
        assert_eq!(on_disk.refresh_token.as_deref(), Some("new-rt"));
    }
}

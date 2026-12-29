//! Telegram service loop: long-polling driver, conversation manager wiring,
//! per-update dispatch, actor-update fan-in, and heartbeat tick handling.
//!
//! Owns the `lethe telegram` subcommand surface area. Helpers that are also
//! useful elsewhere (`empty_marker`, `prompt_store`, `active_reminders_text`)
//! live in `main.rs` and are reached via `crate::`.
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use clap::Subcommand;
use rand::Rng as _;
use serde_json::json;

use lethe::actor::ActorNamedEvent;
use lethe::agent::{Agent, AgentOptions, TurnRequest};
use lethe::config::Settings;
use lethe::conversation::transcription::{
    choose_transcription_provider, default_model_for_provider, transcribe_audio,
};
use lethe::conversation::{ConversationManager, ProcessCallback, ProcessContext};
use lethe::interfaces::telegram::{
    FirstUserLockCallback, IncomingTelegramCallback, IncomingTelegramText, SharedTelegramTurnGuard,
    TelegramClient, TelegramError, TelegramSendTrace, TelegramToolContext, TelegramTurnGuard,
    TelegramTypingObserver, VisibleTelegramChannel, forget_pending_reply_keyboard_match,
    image_mime_type_from_path, is_emoji_only_reply, pending_reply_keyboard_matches,
    split_telegram_messages, telegram_error_class,
};
use lethe::llm::{ErrorClass, classify_error};
use lethe::memory::MessageRole;
use lethe::memory::message_metadata::{
    MessageKind, MessageVisibility, annotate_map, metadata_value as message_metadata_value,
};
use lethe::scheduler::brainstem::{self, BrainstemEmission, BrainstemHandle};
use lethe::tools::registry::ToolRuntime;

use super::handlers::empty_marker;

const TELEGRAM_TYPING_REFRESH_SECONDS: u64 = 3;
const TELEGRAM_ACTOR_UPDATE_POLL_SECONDS: u64 = 1;
const TELEGRAM_ACTOR_UPDATE_QUERY_LIMIT: usize = 50;
const CONSUMED_CALLBACK_TTL: Duration = Duration::from_secs(30 * 60);

#[derive(Debug, Subcommand)]
pub enum TelegramCommand {
    /// Split a response into Telegram message chunks without sending it.
    Split { text: String },
    /// Poll Telegram once and process any received text messages.
    PollOnce {
        #[arg(long, default_value_t = 30)]
        timeout: u64,
        #[arg(long)]
        no_recall: bool,
    },
    /// Run Telegram long polling until interrupted.
    Run {
        #[arg(long, default_value_t = 30)]
        timeout: u64,
        #[arg(long)]
        no_recall: bool,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TelegramRuntimeCommand {
    Start,
    Help,
    Status,
    Stop,
    Heartbeat,
    Model(Option<String>),
    Aux(Option<String>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TelegramModelSlot {
    Main,
    Aux,
}

#[derive(Debug)]
pub struct TelegramTurnInput {
    pub chat_id: i64,
    pub user_id: i64,
    pub message_id: i64,
    pub content: String,
    pub metadata: Option<serde_json::Value>,
    pub attachments: Vec<lethe::llm::LlmAttachment>,
}

pub struct TelegramPollContext<'a> {
    pub client: &'a TelegramClient,
    pub agent: &'a Agent,
    pub settings: &'a Settings,
    pub options: &'a AgentOptions,
    pub conversation_manager: Option<&'a ConversationManager>,
    pub process_callback: Option<ProcessCallback>,
}

pub async fn telegram_command(command: TelegramCommand) -> Result<()> {
    match command {
        TelegramCommand::Split { text } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&split_telegram_messages(&text))?
            );
            Ok(())
        }
        TelegramCommand::PollOnce { timeout, no_recall } => {
            let settings = Settings::from_env();
            let client = TelegramClient::new(
                settings.telegram.bot_token.clone(),
                settings.telegram.allowed_user_ids.clone(),
            )?;
            let agent = Agent::from_settings(settings.clone())?;
            let options = AgentOptions {
                use_hippocampus: !no_recall,
                ..Default::default()
            };
            let processed = process_telegram_once(
                TelegramPollContext {
                    client: &client,
                    agent: &agent,
                    settings: &settings,
                    options: &options,
                    conversation_manager: None,
                    process_callback: None,
                },
                None,
                timeout,
            )
            .await?;
            println!("processed_updates: {}", processed.1);
            Ok(())
        }
        TelegramCommand::Run { timeout, no_recall } => {
            let settings = Settings::from_env();
            if let Err(message) = settings.llm.ensure_ready() {
                anyhow::bail!(message);
            }
            if settings.telegram.bot_token.trim().is_empty() {
                anyhow::bail!(
                    "TELEGRAM_BOT_TOKEN is not set. Get one from @BotFather and \n\
                     re-run, or run `lethe init` for guided Telegram setup."
                );
            }
            let agent = Arc::new(Agent::from_settings(settings.clone())?);
            let options = AgentOptions {
                use_hippocampus: !no_recall,
                ..Default::default()
            };
            // Standalone telegram runs its own Brainstem; combined api+telegram
            // mode in handlers::api_command shares a single Brainstem instead.
            let brainstem = BrainstemHandle::new();
            let brainstem_task = tokio::spawn(brainstem::run(
                agent.clone(),
                settings.clone(),
                options.clone(),
                brainstem.clone(),
            ));
            let result =
                run_telegram_with_agent(agent, settings, options, timeout, &brainstem, None).await;
            brainstem_task.abort();
            let _ = brainstem_task.await;
            result
        }
    }
}

/// Runs the telegram polling + actor-update loop against a shared
/// agent. Extracted from `TelegramCommand::Run` so the API server can
/// spawn it as a background task in the same process. Brainstem
/// emissions (heartbeat-driven proactive messages) arrive via the
/// supplied handle's broadcast and are forwarded to the
/// last-interacted Telegram chat.
pub async fn run_telegram_with_agent(
    agent: Arc<Agent>,
    settings: Settings,
    options: AgentOptions,
    timeout: u64,
    brainstem: &BrainstemHandle,
    lock_on_first: Option<FirstUserLockCallback>,
) -> Result<()> {
    let mut client = TelegramClient::new(
        settings.telegram.bot_token.clone(),
        settings.telegram.allowed_user_ids.clone(),
    )?;
    if let Some(on_lock) = lock_on_first {
        client = client.with_first_user_lock(on_lock);
    }
    let conversation_manager = ConversationManager::new(std::time::Duration::from_secs_f64(
        settings.background.debounce_seconds.max(0.0),
    ));
    let process_callback = telegram_process_callback(
        client.clone(),
        agent.clone(),
        settings.clone(),
        options.clone(),
    );
    let mut offset = None;
    let mut target_chat_id = settings.telegram.allowed_user_ids.first().copied();
    let target_chat_id_state = Arc::new(AtomicI64::new(target_chat_id.unwrap_or(0)));
    let actor_update_monitor = spawn_telegram_actor_update_monitor(
        client.clone(),
        agent.clone(),
        settings.clone(),
        options.clone(),
        target_chat_id_state.clone(),
    );

    let mut brainstem_rx = brainstem.subscribe();
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                println!("telegram_runner_stopped: interrupt");
                break;
            }
            emission = brainstem_rx.recv() => {
                match emission {
                    Ok(BrainstemEmission { message, .. }) => {
                        if let Some(chat_id) = target_chat_id {
                            let trace = TelegramSendTrace::new(new_turn_id(), "brainstem_proactive");
                            if let Err(error) = send_telegram_messages_with_delays(
                                &client,
                                chat_id,
                                split_telegram_messages(&message),
                                Some(&trace),
                            ).await {
                                tracing::warn!(
                                    chat_id,
                                    turn_id = %trace.turn_id,
                                    source = %trace.source,
                                    error_class = classify_telegram_send_error(&error),
                                    "brainstem emission to telegram failed"
                                );
                            }
                        } else {
                            tracing::debug!("brainstem emission dropped: no target chat yet");
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
            result = process_telegram_once(
                TelegramPollContext {
                    client: &client,
                    agent: &agent,
                    settings: &settings,
                    options: &options,
                    conversation_manager: Some(&conversation_manager),
                    process_callback: Some(process_callback.clone()),
                },
                offset,
                timeout,
            ) => {
                let (next_offset, processed, last_chat_id) = match result {
                    Ok(value) => value,
                    Err(error) => {
                        tracing::error!(error = %error, "telegram polling failed");
                        return Err(error);
                    }
                };
                offset = next_offset;
                if let Some(chat_id) = last_chat_id {
                    target_chat_id = Some(chat_id);
                    target_chat_id_state.store(chat_id, Ordering::SeqCst);
                }
                if processed > 0 {
                    println!("processed_updates: {processed}");
                }
            }
        }
    }
    if let Some(task) = actor_update_monitor {
        task.abort();
        let _ = task.await;
    }
    Ok(())
}

pub fn parse_telegram_runtime_command(text: &str) -> Option<TelegramRuntimeCommand> {
    let trimmed = text.trim();
    if !trimmed.starts_with('/') {
        return None;
    }

    let token = trimmed.split_whitespace().next()?;
    let command = token
        .trim_start_matches('/')
        .split('@')
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase();
    let args = trimmed.get(token.len()..).unwrap_or_default().trim();
    let args = (!args.is_empty()).then(|| args.to_string());

    match command.as_str() {
        "start" => Some(TelegramRuntimeCommand::Start),
        "help" => Some(TelegramRuntimeCommand::Help),
        "status" => Some(TelegramRuntimeCommand::Status),
        "stop" => Some(TelegramRuntimeCommand::Stop),
        "heartbeat" => Some(TelegramRuntimeCommand::Heartbeat),
        "model" => Some(TelegramRuntimeCommand::Model(args)),
        "aux" => Some(TelegramRuntimeCommand::Aux(args)),
        _ => None,
    }
}

pub fn telegram_help_text(settings: &Settings) -> String {
    format!(
        "Hello. I'm {}.\n\nSend me any message and I'll help.\n\nCommands:\n/status - Check runtime status\n/stop - Cancel current processing when supported\n/heartbeat - Force a check-in\n/model [model-id] - Show or change the main model\n/aux [model-id] - Show or change the auxiliary model",
        settings.agent_name
    )
}

pub async fn telegram_status_text(agent: &Agent, settings: &Settings) -> Result<String> {
    let stats = agent.memory().stats()?;
    let router = agent.router_config()?;
    let actor_summary = if let Some(registry) = agent.actor_registry() {
        format!("enabled, active={}", registry.active_count().await)
    } else {
        "disabled".to_string()
    };

    Ok(format!(
        "Status: ready\nMemory: {} blocks, {} archival, {} messages, {} notes\nModel: {}\nAux model: {}\nHeartbeat: {}, interval={}s\nActors: {}",
        stats.memory_blocks,
        stats.archival_memories,
        stats.message_history,
        stats.notes,
        empty_marker(&router.model),
        empty_marker(&router.aux_model),
        if settings.background.heartbeat_enabled {
            "enabled"
        } else {
            "disabled"
        },
        settings.background.heartbeat_interval_seconds,
        actor_summary
    ))
}

pub async fn telegram_conversation_status_text(
    manager: Option<&ConversationManager>,
    chat_id: i64,
) -> String {
    let Some(manager) = manager else {
        return "Conversation: direct polling".to_string();
    };

    let pending = manager.pending_count(chat_id).await;
    let state = if manager.is_processing(chat_id).await {
        "processing"
    } else if manager.is_debouncing(chat_id).await {
        "debouncing"
    } else {
        "idle"
    };
    format!("Conversation: {state}, pending={pending}")
}

pub fn telegram_model_text(
    agent: &Agent,
    slot: TelegramModelSlot,
    requested_model: Option<&str>,
) -> Result<String> {
    let before = agent.router_config()?;
    let (label, current) = match slot {
        TelegramModelSlot::Main => ("Main model", before.model.as_str()),
        TelegramModelSlot::Aux => ("Aux model", before.aux_model.as_str()),
    };

    let Some(model) = requested_model
        .map(str::trim)
        .filter(|model| !model.is_empty())
    else {
        let command = match slot {
            TelegramModelSlot::Main => "/model",
            TelegramModelSlot::Aux => "/aux",
        };
        return Ok(format!(
            "{label}: {}\nUse `{command} <model-id>` to change it for this process.",
            empty_marker(current)
        ));
    };

    let changed = match slot {
        TelegramModelSlot::Main => agent.reconfigure_models(Some(model), None)?,
        TelegramModelSlot::Aux => agent.reconfigure_models(None, Some(model))?,
    };
    if changed
        .as_object()
        .is_some_and(|changes| changes.is_empty())
    {
        return Ok(format!("{label} unchanged: {}", empty_marker(model)));
    }

    let after = agent.router_config()?;
    let updated = match slot {
        TelegramModelSlot::Main => after.model.as_str(),
        TelegramModelSlot::Aux => after.aux_model.as_str(),
    };
    Ok(format!(
        "{label} updated: {} -> {}",
        empty_marker(current),
        empty_marker(updated)
    ))
}

fn telegram_text_metadata(
    incoming: &IncomingTelegramText,
) -> serde_json::Map<String, serde_json::Value> {
    let mut metadata = serde_json::Map::from_iter([
        ("source".to_string(), json!("telegram_text")),
        ("chat_id".to_string(), json!(incoming.chat_id)),
        ("user_id".to_string(), json!(incoming.user_id)),
        ("message_id".to_string(), json!(incoming.message_id)),
        ("update_id".to_string(), json!(incoming.update_id)),
    ]);
    annotate_map(
        &mut metadata,
        MessageVisibility::UserVisible,
        MessageKind::Chat,
        "telegram",
    );
    metadata
}

fn telegram_callback_metadata(
    incoming: &IncomingTelegramCallback,
    callback_answered: bool,
    callback_consumed: bool,
    callback_reply_markup_removed: bool,
) -> serde_json::Value {
    incoming.metadata_with_status(
        callback_answered,
        callback_consumed,
        callback_reply_markup_removed,
    )
}

fn callback_consumed(callback: &IncomingTelegramCallback) -> bool {
    let Ok(mut consumed) = consumed_callbacks().lock() else {
        return false;
    };
    purge_consumed_callbacks(&mut consumed);
    consumed.contains_key(&callback_consumed_key(callback))
}

fn mark_callback_consumed(callback: &IncomingTelegramCallback) {
    if let Ok(mut consumed) = consumed_callbacks().lock() {
        purge_consumed_callbacks(&mut consumed);
        consumed.insert(
            callback_consumed_key(callback),
            Instant::now() + CONSUMED_CALLBACK_TTL,
        );
    }
}

fn callback_consumed_key(callback: &IncomingTelegramCallback) -> String {
    if !callback.callback_query_id.trim().is_empty() {
        callback.callback_query_id.clone()
    } else {
        format!(
            "{}:{}:{}",
            callback.message_id.unwrap_or(0),
            callback.data,
            callback.user_id
        )
    }
}

fn consumed_callbacks() -> &'static Mutex<HashMap<String, Instant>> {
    static CONSUMED: OnceLock<Mutex<HashMap<String, Instant>>> = OnceLock::new();
    CONSUMED.get_or_init(|| Mutex::new(HashMap::new()))
}

fn purge_consumed_callbacks(consumed: &mut HashMap<String, Instant>) {
    let now = Instant::now();
    consumed.retain(|_, expires_at| *expires_at > now);
}

fn metadata_i64(metadata: &serde_json::Map<String, serde_json::Value>, key: &str) -> Option<i64> {
    metadata.get(key).and_then(serde_json::Value::as_i64)
}

fn metadata_value_from_map(
    metadata: &serde_json::Map<String, serde_json::Value>,
) -> Option<serde_json::Value> {
    (!metadata.is_empty()).then(|| serde_json::Value::Object(metadata.clone()))
}

fn metadata_map_from_value(
    metadata: Option<&serde_json::Value>,
) -> Option<serde_json::Map<String, serde_json::Value>> {
    match metadata {
        Some(serde_json::Value::Object(map)) => Some(map.clone()),
        Some(value) => Some(serde_json::Map::from_iter([(
            "metadata".to_string(),
            value.clone(),
        )])),
        None => None,
    }
}

const OUT_OF_CREDITS_MESSAGE: &str = "You're out of credits. Top up to keep chatting with Lethe.";
const TURN_FAILED_MESSAGE: &str =
    "I couldn't finish that reply because the model request failed. Please try again.";
const HEARTBEAT_FAILED_MESSAGE: &str =
    "I couldn't finish the heartbeat check because the model request failed. Please try again.";

fn new_turn_id() -> String {
    uuid::Uuid::new_v4().simple().to_string()
}

fn metadata_i64_value(metadata: Option<&serde_json::Value>, key: &str) -> Option<i64> {
    metadata
        .and_then(serde_json::Value::as_object)
        .and_then(|map| metadata_i64(map, key))
}

fn classify_telegram_send_error(error: &anyhow::Error) -> &'static str {
    for cause in error.chain() {
        if let Some(error) = cause.downcast_ref::<TelegramError>() {
            return telegram_error_class(error);
        }
    }
    classify_error(error).as_str()
}

/// True when an LLM turn failed because the user is out of credits — the hosted
/// metering proxy rejects the call with HTTP 402 and this message. Lets the
/// Telegram path surface a clear note instead of failing silently.
fn error_is_out_of_credits(error: &anyhow::Error) -> bool {
    classify_error(error) == ErrorClass::OutOfCredits
}

async fn handle_telegram_turn_failure(
    client: &TelegramClient,
    agent: &Agent,
    chat_id: i64,
    trace: &TelegramSendTrace,
    error: &anyhow::Error,
    elapsed_ms: u64,
) {
    let error_class = classify_error(error);
    tracing::warn!(
        turn_id = %trace.turn_id,
        chat_id,
        update_id = ?trace.update_id,
        incoming_message_id = ?trace.incoming_message_id,
        source = %trace.source,
        error_class = error_class.as_str(),
        elapsed_ms,
        "telegram turn failed"
    );
    let notice = if error_class == ErrorClass::OutOfCredits {
        OUT_OF_CREDITS_MESSAGE
    } else {
        TURN_FAILED_MESSAGE
    };
    match send_telegram_messages_with_delays(
        client,
        chat_id,
        split_telegram_messages(notice),
        Some(trace),
    )
    .await
    {
        Ok(_) => {
            agent.emit_conversation_event(
                "message",
                serde_json::json!({
                    "role": "assistant",
                    "content": notice,
                    "source": "telegram",
                }),
            );
        }
        Err(error) => {
            tracing::warn!(
                turn_id = %trace.turn_id,
                chat_id,
                update_id = ?trace.update_id,
                incoming_message_id = ?trace.incoming_message_id,
                source = %trace.source,
                error_class = classify_telegram_send_error(&error),
                "telegram failure notice send failed"
            );
        }
    }
}

async fn send_telegram_message_with_trace(
    client: &TelegramClient,
    chat_id: i64,
    text: &str,
    trace: &TelegramSendTrace,
) -> Result<()> {
    send_telegram_messages_with_delays(client, chat_id, split_telegram_messages(text), Some(trace))
        .await
        .map(|_| ())
}

fn telegram_process_callback(
    client: TelegramClient,
    agent: Arc<Agent>,
    settings: Settings,
    options: AgentOptions,
) -> ProcessCallback {
    Arc::new(move |context: ProcessContext| {
        let client = client.clone();
        let agent = agent.clone();
        let settings = settings.clone();
        let options = options.clone();
        Box::pin(async move {
            let trace = TelegramSendTrace::new(context.turn_id.clone(), "telegram_conversation")
                .with_ids(
                    metadata_i64(&context.metadata, "update_id"),
                    metadata_i64(&context.metadata, "message_id"),
                );
            let started = Instant::now();
            tracing::info!(
                turn_id = %trace.turn_id,
                chat_id = context.chat_id,
                user_id = context.user_id,
                update_id = ?trace.update_id,
                message_id = ?trace.incoming_message_id,
                source = %trace.source,
                attachments = context.attachments.len(),
                message_chars = context.message.chars().count(),
                "telegram conversation turn started"
            );

            // Mirror the incoming message to any open web client (via /events), so a
            // Telegram conversation shows up live in the web transcript too.
            agent.emit_conversation_event(
                "message",
                serde_json::json!({
                    "role": "user",
                    "content": context.message,
                    "source": "telegram",
                }),
            );

            let guard = Arc::new(Mutex::new(TelegramTurnGuard::new()));
            let runtime = ToolRuntime {
                telegram: Some(TelegramToolContext {
                    token: settings.telegram.bot_token.clone(),
                    chat_id: context.chat_id,
                    user_id: Some(context.user_id),
                    last_message_id: metadata_i64(&context.metadata, "message_id"),
                    guard: Some(guard.clone()),
                    dry_run: false,
                    sent_messages: Some(client.sent_message_log()),
                    trace: Some(trace.clone()),
                }),
                observer: Some(Arc::new(TelegramTypingObserver::new(
                    settings.telegram.bot_token.clone(),
                    context.chat_id,
                ))),
                ..ToolRuntime::default()
            };
            let mut req = TurnRequest::new(&context.message)
                .with_attachments(context.attachments.clone())
                .with_runtime(runtime)
                .with_options(options.clone());
            if let Some(metadata) = metadata_value_from_map(&context.metadata) {
                req = req.with_metadata(metadata);
            }
            let response =
                match with_telegram_typing(&client, context.chat_id, agent.chat_once(req)).await {
                    Ok(response) => response,
                    Err(error) => {
                        let error = anyhow::Error::new(error);
                        handle_telegram_turn_failure(
                            &client,
                            &agent,
                            context.chat_id,
                            &trace,
                            &error,
                            started.elapsed().as_millis() as u64,
                        )
                        .await;
                        return Ok(());
                    }
                };
            // Deliver the completed reply even if a new message set the
            // interrupt token mid-turn. The work is done and already persisted
            // to history; dropping it here loses the reply from the chat. The
            // queued message is processed after this turn (same contract as
            // the API transport).
            tracing::info!(
                turn_id = %trace.turn_id,
                chat_id = context.chat_id,
                update_id = ?trace.update_id,
                message_id = ?trace.incoming_message_id,
                source = %trace.source,
                response_chars = response.chars().count(),
                "telegram conversation turn completed"
            );
            send_guarded_telegram_final_response(
                &client,
                context.chat_id,
                &response,
                guard,
                &trace,
            )
            .await?;
            agent.emit_conversation_event(
                "message",
                serde_json::json!({
                    "role": "assistant",
                    "content": response,
                    "source": "telegram",
                }),
            );
            Ok(())
        })
    })
}

async fn handle_telegram_runtime_command(
    client: &TelegramClient,
    agent: &Agent,
    settings: &Settings,
    incoming: &IncomingTelegramText,
    options: &AgentOptions,
    conversation_manager: Option<&ConversationManager>,
) -> Result<bool> {
    let Some(command) = parse_telegram_runtime_command(&incoming.text) else {
        return Ok(false);
    };
    let trace = TelegramSendTrace::new(new_turn_id(), "telegram_command")
        .with_ids(Some(incoming.update_id), Some(incoming.message_id));

    match command {
        TelegramRuntimeCommand::Start | TelegramRuntimeCommand::Help => {
            send_telegram_message_with_trace(
                client,
                incoming.chat_id,
                &telegram_help_text(settings),
                &trace,
            )
            .await?;
        }
        TelegramRuntimeCommand::Status => {
            let mut status = telegram_status_text(agent, settings).await?;
            status.push('\n');
            status.push_str(
                &telegram_conversation_status_text(conversation_manager, incoming.chat_id).await,
            );
            send_telegram_message_with_trace(client, incoming.chat_id, &status, &trace).await?;
        }
        TelegramRuntimeCommand::Stop => {
            let message = if let Some(manager) = conversation_manager {
                if manager.cancel(incoming.chat_id).await {
                    "Processing cancelled."
                } else {
                    "Nothing to cancel."
                }
            } else {
                "Nothing to cancel in this Rust polling mode."
            };
            send_telegram_message_with_trace(client, incoming.chat_id, message, &trace).await?;
        }
        TelegramRuntimeCommand::Heartbeat => {
            // Manual trigger flows through Brainstem so it stays the
            // sole owner of beats. The configured Brainstem subscriber
            // (this same telegram loop) will receive any proactive
            // emission and forward it to the user — no special path
            // needed here beyond firing the tick.
            send_telegram_message_with_trace(
                client,
                incoming.chat_id,
                "Triggering brainstem tick...",
                &trace,
            )
            .await?;
            match brainstem::trigger_once(agent, settings, options).await {
                Ok(Some(message)) => {
                    send_telegram_messages_with_delays(
                        client,
                        incoming.chat_id,
                        split_telegram_messages(&message),
                        Some(&trace),
                    )
                    .await?;
                }
                Ok(None) => {
                    send_telegram_message_with_trace(
                        client,
                        incoming.chat_id,
                        "Brainstem: nothing to say.",
                        &trace,
                    )
                    .await?;
                }
                Err(error) => {
                    let error_class = classify_error(&error);
                    tracing::warn!(
                        turn_id = %trace.turn_id,
                        chat_id = incoming.chat_id,
                        update_id = incoming.update_id,
                        message_id = incoming.message_id,
                        source = %trace.source,
                        error_class = error_class.as_str(),
                        "telegram heartbeat command failed"
                    );
                    let notice = if error_class == ErrorClass::OutOfCredits {
                        OUT_OF_CREDITS_MESSAGE
                    } else {
                        HEARTBEAT_FAILED_MESSAGE
                    };
                    send_telegram_message_with_trace(client, incoming.chat_id, notice, &trace)
                        .await?;
                }
            }
        }
        TelegramRuntimeCommand::Model(model) => {
            let response = telegram_model_text(agent, TelegramModelSlot::Main, model.as_deref())?;
            send_telegram_message_with_trace(client, incoming.chat_id, &response, &trace).await?;
        }
        TelegramRuntimeCommand::Aux(model) => {
            let response = telegram_model_text(agent, TelegramModelSlot::Aux, model.as_deref())?;
            send_telegram_message_with_trace(client, incoming.chat_id, &response, &trace).await?;
        }
    }

    Ok(true)
}

async fn handle_telegram_turn(
    client: &TelegramClient,
    agent: &Agent,
    settings: &Settings,
    options: &AgentOptions,
    conversation_manager: Option<&ConversationManager>,
    process_callback: Option<ProcessCallback>,
    turn: TelegramTurnInput,
) -> Result<()> {
    let incoming_update_id = metadata_i64_value(turn.metadata.as_ref(), "update_id");
    tracing::info!(
        chat_id = turn.chat_id,
        user_id = turn.user_id,
        update_id = ?incoming_update_id,
        message_id = turn.message_id,
        source = "telegram_direct",
        attachments = turn.attachments.len(),
        message_chars = turn.content.chars().count(),
        "telegram turn started"
    );
    if let (Some(manager), Some(callback)) = (conversation_manager, process_callback) {
        manager
            .add_message_with_attachments(
                turn.chat_id,
                turn.user_id,
                turn.content,
                metadata_map_from_value(turn.metadata.as_ref()),
                turn.attachments,
                Some(callback),
            )
            .await;
        return Ok(());
    }

    let TelegramTurnInput {
        chat_id,
        user_id,
        message_id,
        content,
        metadata,
        attachments,
    } = turn;
    let trace = TelegramSendTrace::new(new_turn_id(), "telegram_direct")
        .with_ids(incoming_update_id, Some(message_id));
    let started = Instant::now();
    let guard = Arc::new(Mutex::new(TelegramTurnGuard::new()));
    let runtime = ToolRuntime {
        telegram: Some(TelegramToolContext {
            token: settings.telegram.bot_token.clone(),
            chat_id,
            user_id: Some(user_id),
            last_message_id: Some(message_id),
            guard: Some(guard.clone()),
            dry_run: false,
            sent_messages: Some(client.sent_message_log()),
            trace: Some(trace.clone()),
        }),
        observer: Some(Arc::new(TelegramTypingObserver::new(
            settings.telegram.bot_token.clone(),
            chat_id,
        ))),
        ..ToolRuntime::default()
    };
    let mut req = TurnRequest::new(&content)
        .with_attachments(attachments)
        .with_runtime(runtime)
        .with_options(options.clone());
    if let Some(metadata) = metadata {
        req = req.with_metadata(metadata);
    }
    let response = match with_telegram_typing(client, chat_id, agent.chat_once(req)).await {
        Ok(response) => response,
        Err(error) => {
            let error = anyhow::Error::new(error);
            handle_telegram_turn_failure(
                client,
                agent,
                chat_id,
                &trace,
                &error,
                started.elapsed().as_millis() as u64,
            )
            .await;
            return Ok(());
        }
    };
    tracing::info!(
        turn_id = %trace.turn_id,
        chat_id,
        update_id = ?trace.update_id,
        message_id = ?trace.incoming_message_id,
        source = %trace.source,
        response_chars = response.chars().count(),
        "telegram turn completed"
    );
    send_guarded_telegram_final_response(client, chat_id, &response, guard, &trace).await?;
    Ok(())
}

fn start_telegram_typing(client: TelegramClient, chat_id: i64) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        loop {
            match client.send_chat_action(chat_id, "typing").await {
                Ok(_) => {
                    tokio::time::sleep(std::time::Duration::from_secs(
                        TELEGRAM_TYPING_REFRESH_SECONDS,
                    ))
                    .await;
                }
                Err(error) => {
                    tracing::debug!(chat_id, error = %error, "telegram typing action failed");
                    break;
                }
            }
        }
    })
}

async fn with_telegram_typing<F, T>(client: &TelegramClient, chat_id: i64, future: F) -> T
where
    F: std::future::Future<Output = T>,
{
    let typing_task = start_telegram_typing(client.clone(), chat_id);
    let output = future.await;
    typing_task.abort();
    let _ = typing_task.await;
    output
}

fn spawn_telegram_actor_update_monitor(
    client: TelegramClient,
    agent: Arc<Agent>,
    settings: Settings,
    options: AgentOptions,
    target_chat_id: Arc<AtomicI64>,
) -> Option<tokio::task::JoinHandle<()>> {
    let actor_runtime = agent.actor_registry()?;
    let principal_actor_id = agent.principal_actor_id()?.to_string();
    Some(tokio::spawn(async move {
        let mut processed_event_ids = HashSet::<String>::new();
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(
            TELEGRAM_ACTOR_UPDATE_POLL_SECONDS,
        ));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            interval.tick().await;
            let chat_id = target_chat_id.load(Ordering::SeqCst);
            if chat_id == 0 {
                continue;
            }
            let events = match actor_runtime
                .principal_task_update_events(
                    &principal_actor_id,
                    TELEGRAM_ACTOR_UPDATE_QUERY_LIMIT,
                )
                .await
            {
                Ok(events) => events,
                Err(error) => {
                    tracing::warn!(error = %error, "actor update query failed");
                    continue;
                }
            };
            let fresh_events = events
                .into_iter()
                .filter(|event| processed_event_ids.insert(event.event.id.clone()))
                .collect::<Vec<_>>();
            if fresh_events.is_empty() {
                continue;
            }
            if let Err(error) = process_telegram_actor_updates(
                &client,
                &agent,
                &settings,
                &options,
                chat_id,
                &fresh_events,
            )
            .await
            {
                tracing::warn!(
                    chat_id,
                    error_class = classify_error(&error).as_str(),
                    "actor update cortex turn failed"
                );
            }
        }
    }))
}

async fn process_telegram_actor_updates(
    client: &TelegramClient,
    agent: &Agent,
    settings: &Settings,
    options: &AgentOptions,
    chat_id: i64,
    updates: &[ActorNamedEvent],
) -> Result<()> {
    let trace = TelegramSendTrace::new(new_turn_id(), "actor_update");
    let started = Instant::now();
    tracing::info!(
        turn_id = %trace.turn_id,
        chat_id,
        source = %trace.source,
        event_count = updates.len(),
        "telegram actor update turn started"
    );
    let guard = Arc::new(Mutex::new(TelegramTurnGuard::new()));
    let runtime = ToolRuntime {
        telegram: Some(TelegramToolContext {
            token: settings.telegram.bot_token.clone(),
            chat_id,
            user_id: None,
            last_message_id: None,
            guard: Some(guard.clone()),
            dry_run: false,
            sent_messages: Some(client.sent_message_log()),
            trace: Some(trace.clone()),
        }),
        observer: Some(Arc::new(TelegramTypingObserver::new(
            settings.telegram.bot_token.clone(),
            chat_id,
        ))),
        ..ToolRuntime::default()
    };
    let synthetic_message = actor_update_synthetic_message(updates);
    let req = TurnRequest::new(&synthetic_message)
        .with_runtime(runtime)
        .with_options(options.clone())
        .with_metadata(message_metadata_value(
            MessageVisibility::Internal,
            MessageKind::ActorUpdate,
            "actor_update",
        ));
    let response = match with_telegram_typing(client, chat_id, agent.chat_once(req)).await {
        Ok(response) => response,
        Err(error) => {
            let error = anyhow::Error::new(error);
            tracing::warn!(
                turn_id = %trace.turn_id,
                chat_id,
                source = %trace.source,
                event_count = updates.len(),
                error_class = classify_error(&error).as_str(),
                elapsed_ms = started.elapsed().as_millis() as u64,
                "telegram actor update turn failed"
            );
            return Err(error);
        }
    };
    // Match Python heartbeat: the synthetic prompt explicitly instructs the
    // model to reply with literal "ok" when there's nothing to surface.
    // Anything else is forwarded. This is a sentinel contract, not pattern
    // matching arbitrary acknowledgments.
    let is_idle_ack = response.trim().eq_ignore_ascii_case("ok");
    if !is_idle_ack {
        send_guarded_telegram_final_response(client, chat_id, &response, guard, &trace).await?;
    }
    tracing::info!(
        turn_id = %trace.turn_id,
        chat_id,
        source = %trace.source,
        event_count = updates.len(),
        response_chars = response.chars().count(),
        elapsed_ms = started.elapsed().as_millis() as u64,
        "telegram actor update turn completed"
    );
    if !response.trim().is_empty() {
        agent.memory().messages.add(
            MessageRole::Assistant,
            &response,
            Some(json!({
                "source": "actor_update",
                "actor_event_ids": updates
                    .iter()
                    .map(|update| update.event.id.clone())
                    .collect::<Vec<_>>(),
            })),
        )?;
    }
    Ok(())
}

fn actor_update_synthetic_message(updates: &[ActorNamedEvent]) -> String {
    let terminal = updates
        .iter()
        .any(|update| actor_update_is_terminal(actor_update_kind(update)));
    let mut lines = vec![
        "[System: actor update]".to_string(),
        "One or more subagents sent task updates to your cortex inbox.".to_string(),
        "The authoritative details are in your actor inbox; review them before responding."
            .to_string(),
        String::new(),
        "<updates>".to_string(),
    ];
    for update in updates {
        let kind = actor_update_kind(update);
        lines.push(format!("- {} ({kind})", update.actor_name));
    }
    lines.push("</updates>".to_string());
    lines.push(String::new());
    if terminal {
        lines.push(
            "At least one subagent finished or failed. Send the user a concise update with the result, blocker, or next action. Respond with `ok` only if there's truly nothing worth telling them."
                .to_string(),
        );
    } else {
        lines.push(
            "These are progress updates. Respond with `ok` unless something here is worth surfacing to the user — in which case send a brief status."
                .to_string(),
        );
    }
    lines.join("\n")
}

fn actor_update_kind(update: &ActorNamedEvent) -> &str {
    update
        .event
        .payload
        .get("intent")
        .or_else(|| update.event.payload.get("kind"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("progress")
}

fn actor_update_is_terminal(kind: &str) -> bool {
    matches!(kind, "done" | "failed" | "error" | "max_turns")
}

async fn process_telegram_once(
    context: TelegramPollContext<'_>,
    offset: Option<i64>,
    timeout: u64,
) -> Result<(Option<i64>, usize, Option<i64>)> {
    let client = context.client;
    let agent = context.agent;
    let settings = context.settings;
    let options = context.options;
    let conversation_manager = context.conversation_manager;
    let process_callback = context.process_callback;
    let updates = client.get_updates(offset, timeout).await?;
    let mut next_offset = offset;
    let mut processed = 0;
    let mut last_chat_id = None;
    for update in updates {
        next_offset = Some(update.update_id + 1);

        if let Some(callback) = update.incoming_callback() {
            if !client.user_allowed(callback.user_id) {
                continue;
            }
            last_chat_id = Some(callback.chat_id);
            if callback_consumed(&callback) {
                let _ = client
                    .answer_callback_query(
                        &callback.callback_query_id,
                        Some("Already handled"),
                        false,
                    )
                    .await;
                processed += 1;
                continue;
            }

            let callback_answered = match client
                .answer_callback_query(&callback.callback_query_id, None, false)
                .await
            {
                Ok(_) => true,
                Err(error) => {
                    tracing::warn!(
                        error = %error,
                        callback_query_id = %callback.callback_query_id,
                        "failed to answer Telegram callback query"
                    );
                    false
                }
            };
            let callback_reply_markup_removed = if let Some(message_id) = callback.message_id {
                match client
                    .remove_inline_keyboard(callback.chat_id, message_id)
                    .await
                {
                    Ok(value) => value,
                    Err(error) => {
                        tracing::warn!(
                            error = %error,
                            chat_id = callback.chat_id,
                            message_id,
                            "failed to remove Telegram inline keyboard"
                        );
                        false
                    }
                }
            } else {
                false
            };

            handle_telegram_turn(
                client,
                agent,
                settings,
                options,
                conversation_manager,
                process_callback.clone(),
                TelegramTurnInput {
                    chat_id: callback.chat_id,
                    user_id: callback.user_id,
                    message_id: callback.message_id.unwrap_or(0),
                    content: callback.content(),
                    metadata: Some(telegram_callback_metadata(
                        &callback,
                        callback_answered,
                        true,
                        callback_reply_markup_removed,
                    )),
                    attachments: Vec::new(),
                },
            )
            .await?;
            mark_callback_consumed(&callback);
            processed += 1;
            continue;
        }

        if let Some(incoming) = update.incoming_text() {
            if !client.user_allowed(incoming.user_id) {
                continue;
            }
            last_chat_id = Some(incoming.chat_id);
            if pending_reply_keyboard_matches(incoming.chat_id, incoming.user_id, &incoming.text) {
                match client.remove_reply_keyboard(incoming.chat_id).await {
                    Ok(_) => {
                        forget_pending_reply_keyboard_match(
                            incoming.chat_id,
                            incoming.user_id,
                            &incoming.text,
                        );
                    }
                    Err(error) => tracing::warn!(
                        error = %error,
                        chat_id = incoming.chat_id,
                        "failed to remove Telegram reply keyboard"
                    ),
                }
            }
            if handle_telegram_runtime_command(
                client,
                agent,
                settings,
                &incoming,
                options,
                conversation_manager,
            )
            .await?
            {
                processed += 1;
                continue;
            }
            let metadata = telegram_text_metadata(&incoming);
            handle_telegram_turn(
                client,
                agent,
                settings,
                options,
                conversation_manager,
                process_callback.clone(),
                TelegramTurnInput {
                    chat_id: incoming.chat_id,
                    user_id: incoming.user_id,
                    message_id: incoming.message_id,
                    content: incoming.text,
                    metadata: Some(serde_json::Value::Object(metadata)),
                    attachments: Vec::new(),
                },
            )
            .await?;
            processed += 1;
            continue;
        }

        if let Some(incoming) = update.incoming_photo() {
            if !client.user_allowed(incoming.user_id) {
                continue;
            }
            last_chat_id = Some(incoming.chat_id);
            let photo_result = async {
                let file = client.get_file(&incoming.file_id).await?;
                let image_bytes = client.download_file(&file.file_path).await?;
                let content_type = image_mime_type_from_path(&file.file_path).to_string();
                let attachment = lethe::llm::LlmAttachment {
                    content_type: content_type.clone(),
                    base64_content: BASE64_STANDARD.encode(&image_bytes),
                    name: Some(incoming.attachment_name(&content_type)),
                };
                Ok::<(String, lethe::llm::LlmAttachment), anyhow::Error>((content_type, attachment))
            }
            .await;

            let (content_type, attachment) = match photo_result {
                Ok(value) => value,
                Err(error) => {
                    let trace = TelegramSendTrace::new(new_turn_id(), "telegram_media_error")
                        .with_ids(Some(incoming.update_id), Some(incoming.message_id));
                    send_telegram_message_with_trace(
                        client,
                        incoming.chat_id,
                        &format!("Failed to process photo: {error}"),
                        &trace,
                    )
                    .await?;
                    processed += 1;
                    continue;
                }
            };

            let content = incoming.content_text();
            let metadata = incoming.metadata(&content_type);
            handle_telegram_turn(
                client,
                agent,
                settings,
                options,
                conversation_manager,
                process_callback.clone(),
                TelegramTurnInput {
                    chat_id: incoming.chat_id,
                    user_id: incoming.user_id,
                    message_id: incoming.message_id,
                    content,
                    metadata: Some(metadata),
                    attachments: vec![attachment],
                },
            )
            .await?;
            processed += 1;
            continue;
        }

        if let Some(incoming) = update.incoming_audio() {
            if !client.user_allowed(incoming.user_id) {
                continue;
            }
            last_chat_id = Some(incoming.chat_id);
            if !settings.telegram.transcription_enabled {
                let trace = TelegramSendTrace::new(new_turn_id(), "telegram_media_status")
                    .with_ids(Some(incoming.update_id), Some(incoming.message_id));
                send_telegram_message_with_trace(
                    client,
                    incoming.chat_id,
                    "Voice transcription is disabled.",
                    &trace,
                )
                .await?;
                processed += 1;
                continue;
            }

            let transcript_result = async {
                let provider = choose_transcription_provider(settings)?;
                let model = if settings.transcription.model.trim().is_empty() {
                    default_model_for_provider(provider).to_string()
                } else {
                    settings.transcription.model.trim().to_string()
                };
                let file = client.get_file(&incoming.file_id).await?;
                let audio_bytes = client.download_file(&file.file_path).await?;
                let transcript = transcribe_audio(
                    &audio_bytes,
                    &incoming.file_name,
                    incoming.mime_type.as_deref(),
                    settings,
                )?;
                Ok::<(String, String, String), anyhow::Error>((
                    transcript,
                    provider.as_str().to_string(),
                    model,
                ))
            }
            .await;

            let (transcript, provider, model) = match transcript_result {
                Ok(value) => value,
                Err(error) => {
                    let trace = TelegramSendTrace::new(new_turn_id(), "telegram_media_error")
                        .with_ids(Some(incoming.update_id), Some(incoming.message_id));
                    send_telegram_message_with_trace(
                        client,
                        incoming.chat_id,
                        &format!("Failed to transcribe audio: {error}"),
                        &trace,
                    )
                    .await?;
                    processed += 1;
                    continue;
                }
            };

            let content = incoming.content_with_transcript(&transcript);
            let metadata = incoming.metadata(&provider, &model);
            handle_telegram_turn(
                client,
                agent,
                settings,
                options,
                conversation_manager,
                process_callback.clone(),
                TelegramTurnInput {
                    chat_id: incoming.chat_id,
                    user_id: incoming.user_id,
                    message_id: incoming.message_id,
                    content,
                    metadata: Some(metadata),
                    attachments: Vec::new(),
                },
            )
            .await?;
            processed += 1;
            continue;
        }

        if let Some(incoming) = update.incoming_document() {
            if !client.user_allowed(incoming.user_id) {
                continue;
            }
            last_chat_id = Some(incoming.chat_id);
            let document_result = async {
                let file = client.get_file(&incoming.file_id).await?;
                let downloads_dir = settings.paths.workspace_dir.join("Downloads");
                std::fs::create_dir_all(&downloads_dir)?;
                let file_path = downloads_dir.join(&incoming.file_name);
                let bytes = client.download_file(&file.file_path).await?;
                std::fs::write(&file_path, bytes)?;
                Ok::<std::path::PathBuf, anyhow::Error>(file_path)
            }
            .await;

            let file_path = match document_result {
                Ok(path) => path,
                Err(error) => {
                    let trace = TelegramSendTrace::new(new_turn_id(), "telegram_media_error")
                        .with_ids(Some(incoming.update_id), Some(incoming.message_id));
                    send_telegram_message_with_trace(
                        client,
                        incoming.chat_id,
                        &format!("Failed to download file: {error}"),
                        &trace,
                    )
                    .await?;
                    processed += 1;
                    continue;
                }
            };

            let content = incoming.content_with_path(&file_path);
            let metadata = incoming.metadata(&file_path);
            handle_telegram_turn(
                client,
                agent,
                settings,
                options,
                conversation_manager,
                process_callback.clone(),
                TelegramTurnInput {
                    chat_id: incoming.chat_id,
                    user_id: incoming.user_id,
                    message_id: incoming.message_id,
                    content,
                    metadata: Some(metadata),
                    attachments: Vec::new(),
                },
            )
            .await?;
            processed += 1;
            continue;
        }

        if let Some(incoming) = update.incoming_sticker() {
            if !client.user_allowed(incoming.user_id) {
                continue;
            }
            last_chat_id = Some(incoming.chat_id);
            let content = incoming.content();
            let metadata = incoming.metadata();
            handle_telegram_turn(
                client,
                agent,
                settings,
                options,
                conversation_manager,
                process_callback.clone(),
                TelegramTurnInput {
                    chat_id: incoming.chat_id,
                    user_id: incoming.user_id,
                    message_id: incoming.message_id,
                    content,
                    metadata: Some(metadata),
                    attachments: Vec::new(),
                },
            )
            .await?;
            processed += 1;
            continue;
        }

        if let Some(reaction) = update.incoming_reaction() {
            if !client.user_allowed(reaction.user_id) {
                continue;
            }
            last_chat_id = Some(reaction.chat_id);
            match client.recent_sent_message(reaction.chat_id, reaction.message_id) {
                Some(sent) => {
                    // The reaction landed on one of Lethe's own messages. Run a
                    // real turn so she can answer — but the prompt makes silence
                    // the default, and an empty reply sends nothing.
                    handle_telegram_turn(
                        client,
                        agent,
                        settings,
                        options,
                        conversation_manager,
                        process_callback.clone(),
                        TelegramTurnInput {
                            chat_id: reaction.chat_id,
                            user_id: reaction.user_id,
                            message_id: reaction.message_id,
                            content: reaction.self_message_prompt(&sent.text),
                            metadata: Some(reaction.self_message_metadata(&sent.text)),
                            attachments: Vec::new(),
                        },
                    )
                    .await?;
                }
                None => {
                    // Reaction on a message Lethe didn't send (the user's own
                    // message, or one predating this process): file it into
                    // memory without replying, as before.
                    agent.memory().messages.add(
                        MessageRole::User,
                        &reaction.content(),
                        Some(reaction.metadata()),
                    )?;
                }
            }
            processed += 1;
        }
    }
    Ok((next_offset, processed, last_chat_id))
}

async fn send_guarded_telegram_final_response(
    client: &TelegramClient,
    chat_id: i64,
    response: &str,
    guard: SharedTelegramTurnGuard,
    trace: &TelegramSendTrace,
) -> Result<()> {
    tracing::info!(
        turn_id = %trace.turn_id,
        chat_id,
        update_id = ?trace.update_id,
        incoming_message_id = ?trace.incoming_message_id,
        source = %trace.source,
        response_chars = response.chars().count(),
        "telegram final response send started"
    );
    let started = Instant::now();
    let (pending_reactions, channel) = {
        let mut guard = guard
            .lock()
            .map_err(|error| anyhow!("telegram turn guard poisoned: {error}"))?;
        (
            guard.drain_pending_reactions(),
            guard.choose_visible_channel(),
        )
    };

    if is_emoji_only_reply(response) && !pending_reactions.is_empty() {
        if channel == VisibleTelegramChannel::Reaction {
            let pending = &pending_reactions[0];
            if client
                .set_message_reaction(pending.chat_id, pending.message_id, &pending.emoji)
                .await
                .unwrap_or(false)
            {
                tracing::info!(
                    turn_id = %trace.turn_id,
                    chat_id,
                    update_id = ?trace.update_id,
                    incoming_message_id = ?trace.incoming_message_id,
                    source = %trace.source,
                    delivery_mode = "reaction",
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    "telegram final response sent"
                );
                return Ok(());
            }
        }
        let message_ids = match send_telegram_messages_with_delays(
            client,
            chat_id,
            split_telegram_messages(response),
            Some(trace),
        )
        .await
        {
            Ok(message_ids) => message_ids,
            Err(error) => {
                tracing::warn!(
                    turn_id = %trace.turn_id,
                    chat_id,
                    update_id = ?trace.update_id,
                    incoming_message_id = ?trace.incoming_message_id,
                    source = %trace.source,
                    delivery_mode = "reply",
                    error_class = classify_telegram_send_error(&error),
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    "telegram final response send failed"
                );
                return Err(error);
            }
        };
        tracing::info!(
            turn_id = %trace.turn_id,
            chat_id,
            update_id = ?trace.update_id,
            incoming_message_id = ?trace.incoming_message_id,
            source = %trace.source,
            delivery_mode = "reply",
            outgoing_message_ids = ?message_ids,
            elapsed_ms = started.elapsed().as_millis() as u64,
            "telegram final response sent"
        );
        return Ok(());
    }

    for pending in pending_reactions {
        let _ = client
            .set_message_reaction(pending.chat_id, pending.message_id, &pending.emoji)
            .await
            .unwrap_or(false);
    }

    let mut message_ids = Vec::new();
    if !response.trim().is_empty() {
        message_ids = match send_telegram_messages_with_delays(
            client,
            chat_id,
            split_telegram_messages(response),
            Some(trace),
        )
        .await
        {
            Ok(message_ids) => message_ids,
            Err(error) => {
                tracing::warn!(
                    turn_id = %trace.turn_id,
                    chat_id,
                    update_id = ?trace.update_id,
                    incoming_message_id = ?trace.incoming_message_id,
                    source = %trace.source,
                    delivery_mode = "reply",
                    error_class = classify_telegram_send_error(&error),
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    "telegram final response send failed"
                );
                return Err(error);
            }
        };
    }
    tracing::info!(
        turn_id = %trace.turn_id,
        chat_id,
        update_id = ?trace.update_id,
        incoming_message_id = ?trace.incoming_message_id,
        source = %trace.source,
        delivery_mode = "reply",
        chunks = message_ids.len(),
        outgoing_message_ids = ?message_ids,
        elapsed_ms = started.elapsed().as_millis() as u64,
        "telegram final response sent"
    );
    Ok(())
}

async fn send_telegram_messages_with_delays(
    client: &TelegramClient,
    chat_id: i64,
    chunks: Vec<String>,
    trace: Option<&TelegramSendTrace>,
) -> Result<Vec<i64>> {
    let total = chunks.len();
    let turn_id = trace.map(|value| value.turn_id.as_str());
    let source = trace.map_or("telegram", |value| value.source.as_str());
    let update_id = trace.and_then(|value| value.update_id);
    let incoming_message_id = trace.and_then(|value| value.incoming_message_id);
    let mut message_ids = Vec::with_capacity(total);
    for (index, chunk) in chunks.into_iter().enumerate() {
        let chunk_chars = chunk.chars().count();
        let started = Instant::now();
        tracing::info!(
            turn_id = ?turn_id,
            chat_id,
            update_id = ?update_id,
            incoming_message_id = ?incoming_message_id,
            source,
            chunk_index = index + 1,
            chunk_total = total,
            chunk_chars,
            "telegram send attempted"
        );
        match client.send_message(chat_id, &chunk).await {
            Ok(message_id) => {
                message_ids.push(message_id);
                tracing::info!(
                    turn_id = ?turn_id,
                    chat_id,
                    update_id = ?update_id,
                    incoming_message_id = ?incoming_message_id,
                    source,
                    chunk_index = index + 1,
                    chunk_total = total,
                    outgoing_message_id = message_id,
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    "telegram send completed"
                );
            }
            Err(error) => {
                tracing::warn!(
                    turn_id = ?turn_id,
                    chat_id,
                    update_id = ?update_id,
                    incoming_message_id = ?incoming_message_id,
                    source,
                    chunk_index = index + 1,
                    chunk_total = total,
                    error_class = telegram_error_class(&error),
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    "telegram send failed"
                );
                return Err(error.into());
            }
        }
        if index + 1 < total {
            let delay = telegram_inter_message_delay(&chunk);
            let _ = client.send_chat_action(chat_id, "typing").await;
            tokio::time::sleep(delay).await;
        }
    }
    Ok(message_ids)
}

fn telegram_inter_message_delay(chunk: &str) -> std::time::Duration {
    let chars = chunk.chars().count() as f64;
    let mut rng = rand::rng();
    let think = rng.random_range(0.35..=1.0);
    let typing = chars * 0.012;
    let jitter = rng.random_range(0.75..=1.15);
    let seconds = ((think + typing).min(4.0) * jitter).clamp(0.25, 4.6);
    std::time::Duration::from_secs_f64(seconds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_out_of_credits_errors() {
        let err = anyhow::anyhow!("LLM streaming chat request failed")
            .context("Status: 402 Payment Required Body: {\"message\":\"Out of credits\"}");
        assert!(error_is_out_of_credits(&err));
        assert!(!error_is_out_of_credits(&anyhow::anyhow!(
            "connection reset by peer"
        )));
    }

    fn test_settings(root: &std::path::Path) -> Settings {
        let mut settings = lethe::config::test_settings(root);
        settings.llm.llm_model = "openai/gpt-5".to_string();
        settings.llm.llm_model_aux = "openai/gpt-5-mini".to_string();
        settings
    }

    #[test]
    fn telegram_runtime_command_parser_accepts_known_commands() {
        assert_eq!(
            parse_telegram_runtime_command("/status@LetheBot"),
            Some(TelegramRuntimeCommand::Status)
        );
        assert_eq!(
            parse_telegram_runtime_command("/model openai/gpt-5.1"),
            Some(TelegramRuntimeCommand::Model(Some(
                "openai/gpt-5.1".to_string()
            )))
        );
        assert_eq!(
            parse_telegram_runtime_command("/aux   anthropic/claude-sonnet-4.5"),
            Some(TelegramRuntimeCommand::Aux(Some(
                "anthropic/claude-sonnet-4.5".to_string()
            )))
        );
        assert_eq!(parse_telegram_runtime_command("hello"), None);
        assert_eq!(parse_telegram_runtime_command("/unknown"), None);
    }

    #[test]
    fn telegram_model_text_shows_and_updates_process_models() {
        let tmp = tempfile::tempdir().unwrap();
        let settings = test_settings(tmp.path());
        let agent = Agent::from_settings(settings).unwrap();

        let current = telegram_model_text(&agent, TelegramModelSlot::Main, None).unwrap();
        assert!(current.contains("openai/gpt-5"));

        let updated =
            telegram_model_text(&agent, TelegramModelSlot::Main, Some("openrouter/kimi-k2"))
                .unwrap();
        assert!(updated.contains("openai/gpt-5 -> openrouter/kimi-k2"));
        assert_eq!(agent.router_config().unwrap().model, "openrouter/kimi-k2");

        let updated_aux =
            telegram_model_text(&agent, TelegramModelSlot::Aux, Some("google/gemini-flash"))
                .unwrap();
        assert!(updated_aux.contains("openai/gpt-5-mini -> google/gemini-flash"));
        assert_eq!(
            agent.router_config().unwrap().aux_model,
            "google/gemini-flash"
        );
    }

    #[tokio::test]
    async fn telegram_status_text_includes_runtime_summary() {
        let tmp = tempfile::tempdir().unwrap();
        let settings = test_settings(tmp.path());
        let agent = Agent::from_settings(settings.clone()).unwrap();

        let status = telegram_status_text(&agent, &settings).await.unwrap();

        assert!(status.contains("Status: ready"));
        assert!(status.contains("Memory:"));
        assert!(status.contains("Model: openai/gpt-5"));
        assert!(status.contains("Heartbeat: enabled"));
        assert!(status.contains("Actors: enabled"));
    }

    #[test]
    fn telegram_text_metadata_preserves_transport_ids() {
        let incoming = IncomingTelegramText {
            update_id: 10,
            chat_id: 20,
            user_id: 30,
            message_id: 40,
            text: "hello".to_string(),
        };

        let metadata = telegram_text_metadata(&incoming);

        assert_eq!(metadata.get("source"), Some(&json!("telegram_text")));
        assert_eq!(metadata_i64(&metadata, "chat_id"), Some(20));
        assert_eq!(metadata_i64(&metadata, "user_id"), Some(30));
        assert_eq!(metadata_i64(&metadata, "message_id"), Some(40));
        assert_eq!(metadata_i64(&metadata, "update_id"), Some(10));
    }

    async fn read_http_request(stream: &mut tokio::net::TcpStream) -> (String, Vec<u8>) {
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
        let request_line = headers.lines().next().unwrap_or("").to_string();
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
        let body_end = (header_end + content_length).min(buf.len());
        (request_line, buf[header_end..body_end].to_vec())
    }

    async fn write_http_response_with_status(
        stream: &mut tokio::net::TcpStream,
        status: &str,
        content_type: &str,
        body: &str,
    ) {
        use tokio::io::AsyncWriteExt;

        let response = format!(
            "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(response.as_bytes()).await.unwrap();
    }

    async fn write_http_response(
        stream: &mut tokio::net::TcpStream,
        content_type: &str,
        body: &str,
    ) {
        write_http_response_with_status(stream, "200 OK", content_type, body).await;
    }

    struct MockTelegramServer {
        base_url: String,
        sent_messages: Arc<tokio::sync::Mutex<Vec<String>>>,
        task: tokio::task::JoinHandle<()>,
    }

    impl Drop for MockTelegramServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    async fn start_mock_telegram() -> MockTelegramServer {
        start_mock_telegram_failing_send(None).await
    }

    async fn start_mock_telegram_failing_send(
        fail_on_attempt: Option<usize>,
    ) -> MockTelegramServer {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let sent_messages = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let send_attempts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let sent_clone = sent_messages.clone();
        let attempts_clone = send_attempts.clone();
        let task = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let sent_messages = sent_clone.clone();
                let send_attempts = attempts_clone.clone();
                tokio::spawn(async move {
                    let (request_line, body) = read_http_request(&mut stream).await;
                    if request_line.contains("/sendMessage") {
                        let attempt =
                            send_attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                        if Some(attempt) == fail_on_attempt {
                            write_http_response_with_status(
                                &mut stream,
                                "500 Internal Server Error",
                                "application/json",
                                r#"{"ok":false,"error_code":500,"description":"Internal Server Error"}"#,
                            )
                            .await;
                            return;
                        }
                        if let Ok(value) = serde_json::from_slice::<serde_json::Value>(&body)
                            && let Some(text) = value.get("text").and_then(|text| text.as_str())
                        {
                            sent_messages.lock().await.push(text.to_string());
                        }
                        write_http_response(
                            &mut stream,
                            "application/json",
                            r#"{"ok":true,"result":{"message_id":1}}"#,
                        )
                        .await;
                    } else {
                        write_http_response(
                            &mut stream,
                            "application/json",
                            r#"{"ok":true,"result":true}"#,
                        )
                        .await;
                    }
                });
            }
        });
        MockTelegramServer {
            base_url: format!("http://{addr}"),
            sent_messages,
            task,
        }
    }

    struct MockLlmServer {
        base_url: String,
        first_started: Arc<tokio::sync::Notify>,
        release_first: Arc<tokio::sync::Notify>,
        requests: Arc<std::sync::atomic::AtomicUsize>,
        task: tokio::task::JoinHandle<()>,
    }

    impl Drop for MockLlmServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    fn openai_sse_reply(text: &str) -> String {
        let content = json!({
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": text},
                "finish_reason": null
            }]
        });
        let stop = json!({
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "stop"
            }]
        });
        format!("data: {content}\n\ndata: {stop}\n\ndata: [DONE]\n\n")
    }

    async fn start_mock_llm() -> MockLlmServer {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let first_started = Arc::new(tokio::sync::Notify::new());
        let release_first = Arc::new(tokio::sync::Notify::new());
        let requests = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let started_clone = first_started.clone();
        let release_clone = release_first.clone();
        let requests_clone = requests.clone();
        let task = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let first_started = started_clone.clone();
                let release_first = release_clone.clone();
                let requests = requests_clone.clone();
                tokio::spawn(async move {
                    let _ = read_http_request(&mut stream).await;
                    let index = requests.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let text = if index == 0 {
                        first_started.notify_one();
                        release_first.notified().await;
                        "first reply"
                    } else {
                        "second reply"
                    };
                    let body = openai_sse_reply(text);
                    write_http_response(&mut stream, "text/event-stream", &body).await;
                });
            }
        });
        MockLlmServer {
            base_url: format!("http://{addr}/v1"),
            first_started,
            release_first,
            requests,
            task,
        }
    }

    async fn start_mock_llm_with_reply(reply: String) -> MockLlmServer {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let reply = reply.clone();
                tokio::spawn(async move {
                    let _ = read_http_request(&mut stream).await;
                    let body = openai_sse_reply(&reply);
                    write_http_response(&mut stream, "text/event-stream", &body).await;
                });
            }
        });
        MockLlmServer {
            base_url: format!("http://{addr}/v1"),
            first_started: Arc::new(tokio::sync::Notify::new()),
            release_first: Arc::new(tokio::sync::Notify::new()),
            requests: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            task,
        }
    }

    async fn start_mock_llm_stream_error() -> MockLlmServer {
        start_mock_llm_stream_error_with_message("context_length_exceeded").await
    }

    async fn start_mock_llm_stream_error_with_message(message: &str) -> MockLlmServer {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let requests = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let requests_clone = requests.clone();
        let message = message.to_string();
        let task = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let requests = requests_clone.clone();
                let message = message.clone();
                tokio::spawn(async move {
                    let _ = read_http_request(&mut stream).await;
                    requests.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let body = format!(
                        "data: {{\"error\":{{\"message\":\"{message}\",\"type\":\"invalid_request_error\"}}}}\n\n"
                    );
                    write_http_response(&mut stream, "text/event-stream", &body).await;
                });
            }
        });
        MockLlmServer {
            base_url: format!("http://{addr}/v1"),
            first_started: Arc::new(tokio::sync::Notify::new()),
            release_first: Arc::new(tokio::sync::Notify::new()),
            requests,
            task,
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn long_reply_retries_transient_http_failure_and_delivers_all_chunks() {
        let telegram = start_mock_telegram_failing_send(Some(2)).await;
        let reply = "x".repeat(9000);
        let llm = start_mock_llm_with_reply(reply).await;

        let tmp = tempfile::tempdir().unwrap();
        let mut settings = lethe::config::test_settings(tmp.path());
        settings.llm.llm_model = "test-model".to_string();
        settings.llm.llm_model_aux = "test-model".to_string();
        settings.llm.llm_provider = "openai".to_string();
        settings.llm.llm_api_base = llm.base_url.clone();
        settings.llm.openai_api_key = "test-key".to_string();
        settings.telegram.bot_token = "test-token".to_string();
        settings.background.actors_enabled = false;
        settings.background.hippocampus_enabled = false;
        settings.background.curator_enabled = false;
        settings.background.heartbeat_enabled = false;
        settings.background.debounce_seconds = 0.02;

        let agent = Arc::new(Agent::from_settings(settings.clone()).unwrap());
        let client = TelegramClient::new("test-token", vec![7])
            .unwrap()
            .with_api_base(telegram.base_url.clone());
        let options = AgentOptions {
            use_hippocampus: false,
            ..Default::default()
        };
        let manager = ConversationManager::new(Duration::from_millis(20));
        let callback = telegram_process_callback(client, agent, settings, options);

        manager
            .add_message(100, 7, "question", None, Some(callback))
            .await;
        tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                if !manager.is_processing(100).await
                    && !manager.is_debouncing(100).await
                    && manager.pending_count(100).await == 0
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();

        let sent = telegram.sent_messages.lock().await.clone();
        assert_eq!(
            sent.len(),
            3,
            "a transient send failure must not drop the rest of a long reply"
        );
        assert_eq!(sent.iter().map(String::len).sum::<usize>(), 9000);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn failed_turn_sends_a_safe_notice_instead_of_silence() {
        let telegram = start_mock_telegram().await;
        let llm = start_mock_llm_stream_error().await;

        let tmp = tempfile::tempdir().unwrap();
        let mut settings = lethe::config::test_settings(tmp.path());
        settings.llm.llm_model = "test-model".to_string();
        settings.llm.llm_model_aux = "test-model".to_string();
        settings.llm.llm_provider = "openai".to_string();
        settings.llm.llm_api_base = llm.base_url.clone();
        settings.llm.openai_api_key = "test-key".to_string();
        settings.telegram.bot_token = "test-token".to_string();
        settings.background.actors_enabled = false;
        settings.background.hippocampus_enabled = false;
        settings.background.curator_enabled = false;
        settings.background.heartbeat_enabled = false;
        settings.background.debounce_seconds = 0.02;

        let agent = Arc::new(Agent::from_settings(settings.clone()).unwrap());
        let client = TelegramClient::new("test-token", vec![7])
            .unwrap()
            .with_api_base(telegram.base_url.clone());
        let options = AgentOptions {
            use_hippocampus: false,
            ..Default::default()
        };
        let manager = ConversationManager::new(Duration::from_millis(20));
        let callback = telegram_process_callback(client, agent, settings, options);
        let metadata = serde_json::Map::from_iter([
            ("update_id".to_string(), json!(501)),
            ("message_id".to_string(), json!(601)),
        ]);

        manager
            .add_message(100, 7, "question", Some(metadata), Some(callback))
            .await;
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if !manager.is_processing(100).await
                    && !manager.is_debouncing(100).await
                    && manager.pending_count(100).await == 0
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();

        let sent = telegram.sent_messages.lock().await.clone();
        assert_eq!(sent, vec![TURN_FAILED_MESSAGE.to_string()]);
        assert_eq!(llm.requests.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn heartbeat_failure_sends_a_safe_notice_without_provider_error_text() {
        let telegram = start_mock_telegram().await;
        let llm = start_mock_llm_stream_error_with_message(
            "context_length_exceeded secret-provider-body https://internal.example?token=abc123",
        )
        .await;

        let tmp = tempfile::tempdir().unwrap();
        let mut settings = lethe::config::test_settings(tmp.path());
        settings.llm.llm_model = "test-model".to_string();
        settings.llm.llm_model_aux = "test-model".to_string();
        settings.llm.llm_provider = "openai".to_string();
        settings.llm.llm_api_base = llm.base_url.clone();
        settings.llm.openai_api_key = "test-key".to_string();
        settings.telegram.bot_token = "test-token".to_string();
        settings.background.actors_enabled = false;
        settings.background.hippocampus_enabled = false;
        settings.background.curator_enabled = false;
        settings.background.heartbeat_enabled = false;
        settings.background.debounce_seconds = 0.02;

        let agent = Agent::from_settings(settings.clone()).unwrap();
        let client = TelegramClient::new("test-token", vec![7])
            .unwrap()
            .with_api_base(telegram.base_url.clone());
        let options = AgentOptions {
            use_hippocampus: false,
            ..Default::default()
        };
        let incoming = IncomingTelegramText {
            update_id: 501,
            chat_id: 100,
            user_id: 7,
            message_id: 601,
            text: "/heartbeat".to_string(),
        };

        let handled =
            handle_telegram_runtime_command(&client, &agent, &settings, &incoming, &options, None)
                .await
                .unwrap();
        assert!(handled);

        let sent = telegram.sent_messages.lock().await.clone();
        assert_eq!(
            sent,
            vec![
                "Triggering brainstem tick...".to_string(),
                HEARTBEAT_FAILED_MESSAGE.to_string(),
            ]
        );
        assert!(
            sent.iter()
                .all(|message| !message.contains("secret-provider-body")
                    && !message.contains("internal.example")),
            "provider error text must not reach the user"
        );
        assert_eq!(llm.requests.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn interrupted_telegram_turn_still_delivers_its_reply() {
        let telegram = start_mock_telegram().await;
        let llm = start_mock_llm().await;

        let tmp = tempfile::tempdir().unwrap();
        let mut settings = lethe::config::test_settings(tmp.path());
        settings.llm.llm_model = "test-model".to_string();
        settings.llm.llm_model_aux = "test-model".to_string();
        settings.llm.llm_provider = "openai".to_string();
        settings.llm.llm_api_base = llm.base_url.clone();
        settings.llm.openai_api_key = "test-key".to_string();
        settings.telegram.bot_token = "test-token".to_string();
        settings.background.actors_enabled = false;
        settings.background.hippocampus_enabled = false;
        settings.background.curator_enabled = false;
        settings.background.heartbeat_enabled = false;
        settings.background.debounce_seconds = 0.02;

        let agent = Arc::new(Agent::from_settings(settings.clone()).unwrap());
        let client = TelegramClient::new("test-token", vec![7])
            .unwrap()
            .with_api_base(telegram.base_url.clone());
        let options = AgentOptions {
            use_hippocampus: false,
            ..Default::default()
        };
        let manager = ConversationManager::new(Duration::from_millis(20));
        let callback = telegram_process_callback(client, agent, settings, options);

        manager
            .add_message(100, 7, "first question", None, Some(callback.clone()))
            .await;
        tokio::time::timeout(Duration::from_secs(10), llm.first_started.notified())
            .await
            .unwrap();
        // A second user message arrives while the first turn is still running.
        manager
            .add_message(100, 7, "second question", None, Some(callback))
            .await;
        llm.release_first.notify_one();

        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if llm.requests.load(std::sync::atomic::Ordering::SeqCst) >= 2
                    && !manager.is_processing(100).await
                    && !manager.is_debouncing(100).await
                    && manager.pending_count(100).await == 0
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();

        let sent = telegram.sent_messages.lock().await.clone();
        assert_eq!(
            sent,
            vec!["first reply".to_string(), "second reply".to_string()]
        );
    }

    #[tokio::test]
    async fn telegram_conversation_status_reports_direct_and_managed_modes() {
        assert_eq!(
            telegram_conversation_status_text(None, 1).await,
            "Conversation: direct polling"
        );

        let manager = ConversationManager::new(std::time::Duration::from_millis(5));
        manager.add_message(1, 2, "queued", None, None).await;

        assert_eq!(
            telegram_conversation_status_text(Some(&manager), 1).await,
            "Conversation: idle, pending=1"
        );
    }
}

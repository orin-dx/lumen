use chrono::{DateTime, Utc};
use compact_str::CompactString;
use lumen_model::*;
use smallvec::SmallVec;
use std::collections::HashMap;
use std::io::BufRead;

use crate::adapter::{AdapterCapabilities, IngestionError, SessionAdapter, SessionSource};
use crate::fingerprint::detect_orchestrator;
use crate::jsonl::{jsonl_lines, JsonlLine};

pub struct ClaudeCodeAdapter;

impl SessionAdapter for ClaudeCodeAdapter {
    fn name(&self) -> &'static str {
        "claude-code"
    }

    fn matches_fingerprint(&self, sample: &str) -> bool {
        // Delegates to detect_orchestrator (the single source of truth for orchestrator
        // precedence) instead of maintaining an independently-coded condition that can drift.
        detect_orchestrator(sample.as_bytes()) == Some(OrchestratorKind::ClaudeCode)
    }

    fn capabilities(&self) -> AdapterCapabilities {
        AdapterCapabilities {
            has_token_usage: true,
            has_tool_results: true,
            has_shell_commands: true,
            has_file_events: true,
            has_lifecycle_hooks: true,
            supports_incremental_offsets: true,
            supports_cost_estimation: true,
        }
    }

    fn load(&self, source: SessionSource) -> Result<Vec<CanonicalTranscript>, IngestionError> {
        match source {
            SessionSource::Stream(reader) => self.parse_stream(reader).map(|t| vec![t]),
            SessionSource::Database(_) => {
                Err(IngestionError::UnsupportedSourceKind { adapter: self.name(), source_kind: "database" })
            }
        }
    }
}

/// Parse state for one conversation chain. A Claude Code file can hold more than one: the main
/// chain plus subagent branches (`isSidechain: true` in session files, a non-null
/// `parent_tool_use_id` in `claude -p --output-format stream-json` output). Each branch is billed
/// on its own requests, so each is priced and reported as its own child transcript.
struct ChainState {
    model_family: CompactString,
    turns: Vec<CanonicalTurn>,
    started_at: DateTime<Utc>,
    ended_at: DateTime<Utc>,
    has_start: bool,
    /// Whether any entry was routed to this chain. A file whose main chain stays empty is a
    /// subagent's own file, whose single sidechain is the transcript.
    has_entries: bool,
    // One TurnPricingInput per API message with usage, priced independently at its own
    // timestamp, so a session spanning a rate-table change is priced on both sides of it.
    pricing_inputs: Vec<TurnPricingInput>,
    otel_conversation_id: Option<CompactString>,
    compaction_events: SmallVec<[CompactionEvent; 4]>,
    compaction_sequence: u32,
    // CRIT-LUMEN-182: carries a Skill invocation's attribution forward across subsequent
    // assistant turns, since Claude Code gives no structural signal for "this turn happened
    // because of that earlier skill" -- see attribution_from_tool_calls's own doc comment.
    // Reset on the next real user turn (a new top-level request); carried through ToolResult
    // turns unchanged. Overwritten (not reset) by a newer Skill invocation.
    current_attribution: Option<AttributionSource>,
    // Claude Code's own reported cost (`costUSD` in session files, `total_cost_usd` on a
    // stream-json `result` line), wired through TokenEconomics::calculate's provided_cost_usd
    // twin-field (CRIT-LUMEN-160) for drift detection. Treated last-write-wins.
    last_cost_usd: Option<f64>,
    // Claude Code writes one line per content block of an API message, each repeating that
    // message's usage. Keyed by `message.id` so every block lands on one turn and one priced
    // usage row instead of being counted once per block.
    messages: HashMap<CompactString, MessageSlot>,
}

/// Where an already-seen API message's usage and turn live.
#[derive(Debug, Clone, Copy, Default)]
struct MessageSlot {
    pricing_index: Option<usize>,
    turn_index: Option<usize>,
}

impl ChainState {
    fn new() -> Self {
        let now = Utc::now();
        Self {
            model_family: CompactString::new("claude-code-unknown-model"),
            turns: Vec::new(),
            started_at: now,
            ended_at: now,
            has_start: false,
            has_entries: false,
            pricing_inputs: Vec::new(),
            otel_conversation_id: None,
            compaction_events: SmallVec::new(),
            compaction_sequence: 0,
            current_attribution: None,
            last_cost_usd: None,
            messages: HashMap::new(),
        }
    }

    fn ingest(
        &mut self,
        val: &serde_json::Value,
        line_number: usize,
        line_start_offset: usize,
        session_id: &CompactString,
        parse_failures: &mut SmallVec<[ParseFailureRecord; 2]>,
    ) {
        self.has_entries = true;

        // CRIT-LUMEN-164: otel_conversation_id is set from the chain's first entry's requestId
        // encountered in file order, and never overwritten thereafter.
        if self.otel_conversation_id.is_none() {
            if let Some(rid) = val.get("requestId").and_then(|v| v.as_str()) {
                self.otel_conversation_id = Some(CompactString::new(rid));
            }
        }

        // costUSD's explicit-null case was already rejected (and the line skipped) by the
        // CRIT-LUMEN-163 null-guard; here we only need to handle a real number or an absent field.
        if let Some(cost) = val.get("costUSD").and_then(|v| v.as_f64()) {
            self.last_cost_usd = Some(cost);
        }

        if let Some(ts_str) = val.get("timestamp").and_then(|v| v.as_str()) {
            if let Ok(ts) = DateTime::parse_from_rfc3339(ts_str) {
                let utc_ts = ts.with_timezone(&Utc);
                if !self.has_start {
                    self.started_at = utc_ts;
                    self.has_start = true;
                }
                self.ended_at = utc_ts;
            }
        }

        match val.get("type").and_then(|v| v.as_str()).unwrap_or("") {
            "assistant" => self.ingest_assistant(val),
            "user" => self.ingest_user(val),
            "system" => self.ingest_system(val, line_number, line_start_offset, session_id, parse_failures),
            "result" => {
                if let Some(cost) = val.get("total_cost_usd").and_then(|v| v.as_f64()) {
                    self.last_cost_usd = Some(cost);
                }
            }
            _ => {}
        }
    }

    fn ingest_assistant(&mut self, val: &serde_json::Value) {
        let Some(message) = val.get("message").and_then(|m| m.as_object()) else {
            return;
        };
        if let Some(m) = message.get("model").and_then(|v| v.as_str()) {
            if !m.starts_with("<synthetic>") {
                self.model_family = CompactString::new(m);
            }
        }

        let message_id = message.get("id").and_then(|v| v.as_str()).map(CompactString::new);
        let mut slot = message_id.as_ref().and_then(|id| self.messages.get(id).copied()).unwrap_or_default();

        if let Some(usage) = message.get("usage").and_then(|u| u.as_object()).map(parse_usage) {
            match slot.pricing_index {
                // A later block of the same message: its usage is a snapshot of the same request,
                // so merge with component-wise max (output_tokens grows as blocks stream), never sum.
                Some(i) => self.pricing_inputs[i].usage = self.pricing_inputs[i].usage.component_max(&usage),
                None => {
                    slot.pricing_index = Some(self.pricing_inputs.len());
                    self.pricing_inputs.push(TurnPricingInput { usage, timestamp: self.ended_at, tier: None });
                }
            }
        }
        let turn_usage = slot.pricing_index.map(|i| self.pricing_inputs[i].usage);

        let (tool_calls, turn_text) = parse_assistant_content(message);

        // A fresh Skill invocation takes over the carried context; otherwise this turn inherits
        // whatever skill (if any) is currently active from an earlier turn.
        if let Some(skill) = attribution_from_tool_calls(&tool_calls) {
            self.current_attribution = Some(skill);
        }

        match slot.turn_index {
            Some(i) => {
                let turn = &mut self.turns[i];
                turn.tool_calls.extend(tool_calls);
                if turn_text.is_some() {
                    turn.text = turn_text;
                }
                turn.usage = turn_usage;
                turn.attribution = self.current_attribution.clone();
            }
            None => {
                if turn_usage.is_some() || !tool_calls.is_empty() || turn_text.is_some() {
                    slot.turn_index = Some(self.turns.len());
                    self.turns.push(CanonicalTurn {
                        attribution: self.current_attribution.clone(),
                        turn_index: self.turns.len(),
                        role: TurnRole::Assistant,
                        timestamp: self.ended_at,
                        latency_ms: 0,
                        text: turn_text,
                        tool_calls,
                        tool_results: SmallVec::new(),
                        usage: turn_usage,
                    });
                }
            }
        }

        if let Some(id) = message_id {
            self.messages.insert(id, slot);
        }
    }

    fn ingest_user(&mut self, val: &serde_json::Value) {
        let mut tool_results = SmallVec::new();
        let mut user_text = None;

        if let Some(msg) = val.get("message") {
            if let Some(txt) = msg.get("content").and_then(|c| c.as_str()) {
                user_text = Some(txt.to_string());
            } else if let Some(arr) = msg.get("content").and_then(|c| c.as_array()) {
                for b in arr {
                    let block_type = b.get("type").and_then(|t| t.as_str()).unwrap_or("");
                    if block_type == "tool_result" {
                        let tool_use_id = b.get("tool_use_id").and_then(|v| v.as_str()).unwrap_or("");
                        let is_error = b.get("is_error").and_then(|v| v.as_bool()).unwrap_or(false);
                        let content_str = b.get("content").and_then(|v| v.as_str()).unwrap_or("");
                        tool_results.push(CanonicalToolResult {
                            call_id: CompactString::new(tool_use_id),
                            output_bytes: content_str.len(),
                            line_count: content_str.lines().count(),
                            is_error,
                            error_class: if is_error { Some(CompactString::new("ToolError")) } else { None },
                            truncated_output: None,
                            otel_span_id: None,
                        });
                    } else if block_type == "text" {
                        if let Some(txt) = b.get("text").and_then(|t| t.as_str()) {
                            user_text = Some(txt.to_string());
                        }
                    }
                }
            }
        } else if let Some(txt) = val.get("text").and_then(|v| v.as_str()) {
            user_text = Some(txt.to_string());
        }

        if !tool_results.is_empty() {
            self.turns.push(CanonicalTurn {
                attribution: None,
                turn_index: self.turns.len(),
                role: TurnRole::ToolResult,
                timestamp: self.ended_at,
                latency_ms: 0,
                text: None,
                tool_calls: SmallVec::new(),
                tool_results,
                usage: None,
            });
        } else if let Some(text) = user_text {
            // A new real user turn is the one real signal Claude Code gives that context has
            // shifted -- ends any carried skill attribution from before it.
            self.current_attribution = None;
            self.turns.push(CanonicalTurn {
                attribution: None,
                turn_index: self.turns.len(),
                role: TurnRole::User,
                timestamp: self.ended_at,
                latency_ms: 0,
                text: Some(text),
                tool_calls: SmallVec::new(),
                tool_results: SmallVec::new(),
                usage: None,
            });
        }
    }

    fn ingest_system(
        &mut self,
        val: &serde_json::Value,
        line_number: usize,
        line_start_offset: usize,
        session_id: &CompactString,
        parse_failures: &mut SmallVec<[ParseFailureRecord; 2]>,
    ) {
        let subtype = val.get("subtype").and_then(|v| v.as_str()).unwrap_or("");
        if subtype != "compact_boundary" {
            return;
        }
        let seq = self.compaction_sequence;
        self.compaction_sequence += 1;
        let Some(meta) = val.get("compactMetadata").and_then(|m| m.as_object()) else {
            parse_failures.push(ParseFailureRecord {
                session_id: session_id.clone(),
                line_number,
                byte_offset: line_start_offset,
                error: CompactString::new(format!("compact_boundary event (sequence {seq}): missing compactMetadata")),
            });
            return;
        };
        let trigger_str = meta.get("trigger").and_then(|v| v.as_str());
        let pre = meta.get("preTokens").and_then(|v| v.as_u64());
        let post = meta.get("postTokens").and_then(|v| v.as_u64());
        let dropped = meta.get("cumulativeDroppedTokens").and_then(|v| v.as_u64());
        let dur = meta.get("durationMs").and_then(|v| v.as_u64());
        let trigger = match trigger_str {
            Some("auto") => Some(CompactionTrigger::Auto),
            Some("manual") => Some(CompactionTrigger::Manual),
            _ => None,
        };
        let missing: Vec<&str> = [
            ("trigger", trigger.is_some()),
            ("preTokens", pre.is_some()),
            ("postTokens", post.is_some()),
            ("cumulativeDroppedTokens", dropped.is_some()),
            ("durationMs", dur.is_some()),
        ]
        .into_iter()
        .filter(|(_, ok)| !ok)
        .map(|(name, _)| name)
        .collect();

        if let (Some(trigger), Some(pre), Some(post), Some(dropped), Some(dur)) = (trigger, pre, post, dropped, dur) {
            self.compaction_events.push(CompactionEvent {
                sequence: seq,
                trigger,
                pre_tokens: pre,
                post_tokens: post,
                cumulative_dropped_tokens: dropped,
                duration_ms: dur,
            });
        } else {
            parse_failures.push(ParseFailureRecord {
                session_id: session_id.clone(),
                line_number,
                byte_offset: line_start_offset,
                error: CompactString::new(format!(
                    "compact_boundary event (sequence {seq}): invalid or missing field(s): {}",
                    missing.join(", ")
                )),
            });
        }
    }

    fn finish(self, session_id: CompactString) -> CanonicalTranscript {
        let wall_duration_ms = (self.ended_at - self.started_at).num_milliseconds().max(0) as u64;
        let economics =
            TokenEconomics::calculate(&self.pricing_inputs, &self.model_family, &pricing::SEEDED, self.last_cost_usd);

        CanonicalTranscript {
            session_id,
            parent_session_id: None,
            subagent_role: None,
            orchestrator: OrchestratorKind::ClaudeCode,
            model_family: self.model_family,
            timing: ExecutionTiming {
                started_at: self.started_at,
                ended_at: self.ended_at,
                wall_duration_ms,
                active_duration_ms: wall_duration_ms,
                idle_duration_ms: 0,
                idle_gap_count: 0,
            },
            economics,
            turns: self.turns,
            subagents: Vec::new(),
            extracted_schemas: SmallVec::new(),
            detected_anomalies: SmallVec::new(),
            compaction_events: self.compaction_events,
            otel_conversation_id: self.otel_conversation_id,
            service_tier: None,
            parse_failures: SmallVec::new(),
        }
    }
}

/// The subagent branch an entry belongs to, as the role its child transcript is reported
/// under, or `None` for the main chain. Session files mark branch entries `isSidechain: true`
/// with an `agentId` (named `agent-<agentId>`, the same stem Claude Code gives the branch's own
/// `subagents/agent-<agentId>.jsonl` file); stream-json output marks them with the
/// `parent_tool_use_id` of the Agent tool call that started the branch.
fn branch_role(val: &serde_json::Value) -> Option<CompactString> {
    if val.get("isSidechain").and_then(|v| v.as_bool()).unwrap_or(false) {
        return Some(match val.get("agentId").and_then(|v| v.as_str()) {
            Some(agent) => CompactString::new(format!("agent-{agent}")),
            None => CompactString::new("sidechain"),
        });
    }
    val.get("parent_tool_use_id").and_then(|v| v.as_str()).map(CompactString::new)
}

fn parse_usage(u: &serde_json::Map<String, serde_json::Value>) -> TurnTokenUsage {
    let field = |name: &str| u.get(name).and_then(|v| v.as_u64()).unwrap_or(0);

    // usage.cache_creation carries the 5m/1h split as a nested object whose two fields sum to
    // the flat cache_creation_input_tokens; when absent (older turns), the whole write is 5m.
    let cache_write_1h = u
        .get("cache_creation")
        .and_then(|c| c.as_object())
        .and_then(|c| c.get("ephemeral_1h_input_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    // usage.output_tokens_details.thinking_tokens carries extended thinking's reasoning count.
    let reasoning = u
        .get("output_tokens_details")
        .and_then(|d| d.as_object())
        .and_then(|d| d.get("thinking_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    TurnTokenUsage {
        input_tokens: field("input_tokens"),
        output_tokens: field("output_tokens"),
        cache_creation_tokens: field("cache_creation_input_tokens"),
        cache_creation_1h_tokens: cache_write_1h,
        cache_read_tokens: field("cache_read_input_tokens"),
        reasoning_tokens: reasoning,
    }
}

fn parse_assistant_content(
    message: &serde_json::Map<String, serde_json::Value>,
) -> (SmallVec<[CanonicalToolCall; 2]>, Option<String>) {
    let mut tool_calls = SmallVec::new();
    let mut turn_text = None;

    if let Some(contents) = message.get("content").and_then(|c| c.as_array()) {
        for block_obj in contents.iter().filter_map(|b| b.as_object()) {
            match block_obj.get("type").and_then(|t| t.as_str()).unwrap_or("") {
                "tool_use" => {
                    let id = block_obj.get("id").and_then(|v| v.as_str()).unwrap_or("");
                    let name = block_obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    if !id.is_empty() || !name.is_empty() {
                        let input = block_obj.get("input").cloned().unwrap_or(serde_json::Value::Null);
                        let intent = parse_tool_intent(name, &input);
                        tool_calls.push(CanonicalToolCall {
                            call_id: CompactString::new(id),
                            tool_name: CompactString::new(name),
                            intent,
                            raw_arguments: input,
                        });
                    }
                }
                "text" => {
                    if let Some(txt) = block_obj.get("text").and_then(|v| v.as_str()) {
                        turn_text = Some(txt.to_string());
                    }
                }
                _ => {}
            }
        }
    } else if let Some(txt) = message.get("content").and_then(|c| c.as_str()) {
        turn_text = Some(txt.to_string());
    }

    (tool_calls, turn_text)
}

impl ClaudeCodeAdapter {
    /// Parses one Claude Code JSONL stream: a session file or `claude -p --output-format
    /// stream-json` output. Subagent branch entries are parsed into child transcripts under
    /// `subagents`, so their spend is counted and attributed to the branch. A stream holding only
    /// one branch's entries (a subagent's own `subagents/agent-<id>.jsonl` file) parses to that
    /// branch itself.
    pub fn parse_stream<'a>(&self, reader: Box<dyn BufRead + 'a>) -> Result<CanonicalTranscript, IngestionError> {
        let mut session_id = CompactString::new("unknown");
        let mut parse_failures: SmallVec<[ParseFailureRecord; 2]> = SmallVec::new();
        let mut main = ChainState::new();
        // In first-seen order, so child transcripts are reported in file order.
        let mut branches: Vec<(CompactString, ChainState)> = Vec::new();

        'lines: for jsonl_line in jsonl_lines(reader) {
            let (line_number, line_start_offset, raw_text) = match jsonl_line {
                JsonlLine::Unreadable { line_number, byte_offset, error } => {
                    parse_failures.push(ParseFailureRecord {
                        session_id: session_id.clone(),
                        line_number,
                        byte_offset,
                        error: CompactString::new(error),
                    });
                    continue;
                }
                JsonlLine::Line { line_number, byte_offset, text } => (line_number, byte_offset, text),
            };

            // ClaudeCodeAdapter-specific: a real UTF-8 BOM has been observed prefixing a line in
            // practice, unlike CodexAdapter/AgyAdapter's real data -- stripped here rather than
            // in the shared jsonl_lines helper, which every other adapter would then pay for
            // without needing it.
            let clean_line = raw_text.strip_prefix('\u{FEFF}').unwrap_or(&raw_text).trim();
            if clean_line.is_empty() {
                continue;
            }

            let val: serde_json::Value = match serde_json::from_str(clean_line) {
                Ok(v) => v,
                Err(e) => {
                    // Skip corrupted or incomplete JSON lines gracefully, but record the
                    // failure so it survives the parse_stream call (CRIT-LUMEN-025).
                    parse_failures.push(ParseFailureRecord {
                        session_id: session_id.clone(),
                        line_number,
                        byte_offset: line_start_offset,
                        error: CompactString::new(e.to_string()),
                    });
                    continue;
                }
            };

            if !val.is_object() {
                continue;
            }

            // CRIT-LUMEN-163: an explicit JSON null on one of these known top-level fields is
            // malformed, not a valid empty/zero value -- reject the whole line rather than
            // silently treating the null the same as an absent field.
            for field in ["id", "cwd", "sessionId", "requestId", "version", "costUSD"] {
                if val.get(field).map(|v| v.is_null()).unwrap_or(false) {
                    parse_failures.push(ParseFailureRecord {
                        session_id: session_id.clone(),
                        line_number,
                        byte_offset: line_start_offset,
                        error: CompactString::new(format!("explicit null on field '{field}'")),
                    });
                    continue 'lines;
                }
            }

            // CRIT-LUMEN-163 (nested paths): model and the two cache token fields are actually
            // read from nested paths (message.model, message.usage.cache_*_input_tokens), not
            // the entry's top level -- check them there. Only meaningful when a `message`
            // object is present at all; a missing message object is a different, already
            // handled case (no usage/model to misparse).
            if let Some(message) = val.get("message").and_then(|m| m.as_object()) {
                if message.get("model").map(|v| v.is_null()).unwrap_or(false) {
                    parse_failures.push(ParseFailureRecord {
                        session_id: session_id.clone(),
                        line_number,
                        byte_offset: line_start_offset,
                        error: CompactString::new("explicit null on field 'message.model'"),
                    });
                    continue 'lines;
                }

                if let Some(usage) = message.get("usage").and_then(|u| u.as_object()) {
                    for field in ["cache_creation_input_tokens", "cache_read_input_tokens"] {
                        if usage.get(field).map(|v| v.is_null()).unwrap_or(false) {
                            parse_failures.push(ParseFailureRecord {
                                session_id: session_id.clone(),
                                line_number,
                                byte_offset: line_start_offset,
                                error: CompactString::new(format!("explicit null on field 'message.usage.{field}'")),
                            });
                            continue 'lines;
                        }
                    }
                }
            }

            // Session files spell it `sessionId`; stream-json output spells it `session_id`.
            if session_id == "unknown" {
                if let Some(s) = val.get("sessionId").or_else(|| val.get("session_id")).and_then(|v| v.as_str()) {
                    session_id = CompactString::new(s);
                }
            }

            let chain = match branch_role(&val) {
                None => &mut main,
                Some(role) => match branches.iter().position(|(r, _)| *r == role) {
                    Some(i) => &mut branches[i].1,
                    None => {
                        branches.push((role, ChainState::new()));
                        let last = branches.len() - 1;
                        &mut branches[last].1
                    }
                },
            };
            chain.ingest(&val, line_number, line_start_offset, &session_id, &mut parse_failures);
        }

        let mut transcript = if !main.has_entries && branches.len() == 1 {
            let (_, only_branch) = branches.remove(0);
            only_branch.finish(session_id.clone())
        } else {
            main.finish(session_id.clone())
        };
        for (role, branch) in branches {
            let mut child = branch.finish(session_id.clone());
            child.parent_session_id = Some(session_id.clone());
            child.subagent_role = Some(role);
            transcript.subagents.push(child);
        }
        transcript.parse_failures = parse_failures;
        Ok(transcript)
    }

    /// Parses a session's main transcript file plus its subagent transcript files, linking each
    /// as a child transcript via `parent_session_id` and `subagent_role` (CRIT-LUMEN-026).
    /// Claude Code writes a session's subagents to `<session-id>/subagents/agent-<id>.jsonl`
    /// beside `<session-id>.jsonl`; a `subagents/` directory directly beside the main file is
    /// read too. A subagent file replaces any branch of the same role parsed inline from the
    /// main file, so a branch present in both is counted once. Missing directories are not an
    /// error.
    pub fn parse_session_with_subagents(
        &self,
        session_dir: &std::path::Path,
        main_file_name: &str,
    ) -> Result<CanonicalTranscript, IngestionError> {
        let main_path = session_dir.join(main_file_name);
        let main_file = std::fs::File::open(&main_path).map_err(IngestionError::Io)?;
        let mut transcript = self.parse_stream(Box::new(std::io::BufReader::new(main_file)))?;

        let session_stem = std::path::Path::new(main_file_name).file_stem().unwrap_or_default();
        let mut subagent_paths = Vec::new();
        for dir in [session_dir.join(session_stem).join("subagents"), session_dir.join("subagents")] {
            if let Ok(entries) = std::fs::read_dir(&dir) {
                subagent_paths.extend(
                    entries
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("jsonl")),
                );
            }
        }
        // read_dir order is platform-dependent; sort so child order is deterministic.
        subagent_paths.sort();

        for path in subagent_paths {
            let worker = path.file_stem().and_then(|s| s.to_str()).unwrap_or("unknown").to_string();
            let file = std::fs::File::open(&path).map_err(IngestionError::Io)?;
            let mut child = self.parse_stream(Box::new(std::io::BufReader::new(file)))?;
            child.parent_session_id = Some(transcript.session_id.clone());
            child.subagent_role = Some(CompactString::new(&worker));
            transcript.subagents.retain(|inline| inline.subagent_role.as_deref() != Some(worker.as_str()));
            transcript.subagents.push(child);
        }

        Ok(transcript)
    }
}

/// Detects a fresh skill invocation in this turn's own tool_calls (and, when the name is
/// plugin-namespaced, its plugin) -- CRIT-LUMEN-178. Returns `None` for a turn that doesn't
/// itself invoke a `Skill` tool -- this function only ever looks at THIS turn; carrying that
/// attribution forward across later turns (CRIT-LUMEN-182, since Claude Code gives no
/// structural signal for "this later turn happened because of that earlier skill invocation")
/// is `parse_stream`'s `current_attribution` state, not this function's concern.
fn attribution_from_tool_calls(tool_calls: &[CanonicalToolCall]) -> Option<AttributionSource> {
    let skill_call = tool_calls.iter().find(|c| c.tool_name == "Skill")?;
    let raw_name = skill_call.raw_arguments.get("skill").and_then(|v| v.as_str())?;

    // Plugin-provided skills are named "plugin:skill" (e.g. "canon:architect", "proof:proof");
    // a built-in skill with no plugin owner (e.g. "artifact-design") has no colon.
    match raw_name.split_once(':') {
        Some((plugin, skill)) => {
            Some(AttributionSource::Skill { name: CompactString::new(skill), plugin: Some(CompactString::new(plugin)) })
        }
        None => Some(AttributionSource::Skill { name: CompactString::new(raw_name), plugin: None }),
    }
}

fn parse_tool_intent(name: &str, input: &serde_json::Value) -> ToolIntent {
    match name {
        "view_file" | "Read" | "read_file" => {
            let path =
                input.get("AbsolutePath").or_else(|| input.get("file_path")).and_then(|v| v.as_str()).unwrap_or("");
            ToolIntent::FileRead { path: CompactString::new(path), line_range: None }
        }
        "replace_file_content" | "Edit" | "edit_file" => {
            let path =
                input.get("TargetFile").or_else(|| input.get("file_path")).and_then(|v| v.as_str()).unwrap_or("");
            ToolIntent::FileEdit { path: CompactString::new(path), lines_added: 0, lines_removed: 0 }
        }
        "write_to_file" | "Write" => {
            let path =
                input.get("TargetFile").or_else(|| input.get("file_path")).and_then(|v| v.as_str()).unwrap_or("");
            ToolIntent::FileCreate { path: CompactString::new(path) }
        }
        "grep_search" | "rg" => {
            let q = input.get("Query").or_else(|| input.get("pattern")).and_then(|v| v.as_str()).unwrap_or("");
            ToolIntent::CodeSearch { tool: CompactString::new(name), query: CompactString::new(q), is_ast: false }
        }
        "find_by_name" | "fd" => {
            let p = input.get("Pattern").and_then(|v| v.as_str()).unwrap_or("");
            ToolIntent::FileDiscovery { tool: CompactString::new(name), pattern: CompactString::new(p) }
        }
        "run_command" | "Bash" | "bash" => {
            let cmd = input.get("CommandLine").or_else(|| input.get("command")).and_then(|v| v.as_str()).unwrap_or("");
            if cmd.starts_with("git") {
                ToolIntent::VersionControl { action: CompactString::new(cmd) }
            } else if cmd.contains("test") {
                ToolIntent::TestExecution { runner: CompactString::new("shell"), target_suite: None }
            } else {
                ToolIntent::Other { raw_name: CompactString::new(name) }
            }
        }
        _ => ToolIntent::Other { raw_name: CompactString::new(name) },
    }
}

//! Claude Code usage accounting against synthesized fixture transcripts in
//! `tests/fixtures/claude-code/`. Each fixture is shaped like real Claude Code output (one line
//! per content block, repeated usage, subagent files under `<session-id>/subagents/`, stream-json
//! envelopes) with made-up content.

use lumen_model::*;
use lumen_session::*;
use std::io::Cursor;
use std::path::{Path, PathBuf};

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/claude-code")
}

fn parse_fixture(name: &str) -> CanonicalTranscript {
    let text = std::fs::read_to_string(fixture_dir().join(name)).expect("read fixture");
    ClaudeCodeAdapter.parse_stream(Box::new(Cursor::new(text))).expect("parse fixture")
}

fn tokens(eco: &TokenEconomics) -> (u64, u64, u64, u64) {
    (eco.input_tokens, eco.output_tokens, eco.cache_read_tokens, eco.cache_creation_tokens)
}

fn assert_usd(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-9, "expected ${expected}, got ${actual}");
}

#[test]
fn content_blocks_of_one_message_are_counted_once() {
    // msg_A spans 3 lines (output_tokens 1, 1, 250), msg_B spans 2 (4, 120); each line repeats
    // the message's usage. One message is one request: its final usage counts once.
    let transcript = parse_fixture("multi-block-messages.jsonl");

    assert_eq!(tokens(&transcript.economics), (3 + 2, 250 + 120, 10_000 + 12_000, 2_000 + 500));
    // claude-opus-5: $5 input, $25 output, $0.50 cache read, $6.25 5m cache write per MTok.
    assert_usd(transcript.economics.total_cost_usd, (5.0 * 5.0 + 370.0 * 25.0 + 22_000.0 * 0.5 + 2_500.0 * 6.25) / 1e6);
    assert_eq!(transcript.economics.per_model["claude-opus-5"].turns, 2);
}

#[test]
fn content_blocks_of_one_message_merge_into_one_turn() {
    let transcript = parse_fixture("multi-block-messages.jsonl");

    let roles: Vec<TurnRole> = transcript.turns.iter().map(|t| t.role).collect();
    assert_eq!(roles, vec![TurnRole::User, TurnRole::Assistant, TurnRole::ToolResult, TurnRole::Assistant]);

    let first = &transcript.turns[1];
    assert_eq!(first.text.as_deref(), Some("Listing them."));
    assert_eq!(first.tool_calls.iter().map(|c| c.call_id.as_str()).collect::<Vec<_>>(), vec!["toolu_1"]);
    assert_eq!(first.usage.map(|u| u.output_tokens), Some(250));
    assert_eq!(transcript.turns[3].usage.map(|u| u.output_tokens), Some(120));
}

#[test]
fn subagent_file_parsed_alone_counts_its_own_usage() {
    // Every line of a subagent's own file is `isSidechain: true`.
    let transcript = parse_fixture("subagent-session/sess-parent/subagents/agent-a1.jsonl");

    assert_eq!(tokens(&transcript.economics), (5 + 4, 60 + 30, 3_000, 3_000 + 200));
    assert!(transcript.economics.is_fully_priced);
    assert!(transcript.subagents.is_empty());
    assert_eq!(transcript.model_family, "claude-haiku-4-5");
}

#[test]
fn session_links_subagents_from_the_session_id_directory() {
    let dir = fixture_dir().join("subagent-session");
    let transcript = ClaudeCodeAdapter.parse_session_with_subagents(&dir, "sess-parent.jsonl").expect("parse session");

    assert_eq!(tokens(&transcript.economics), (10, 40, 0, 1_000));
    assert_eq!(transcript.subagents.len(), 1);
    let child = &transcript.subagents[0];
    assert_eq!(child.subagent_role.as_deref(), Some("agent-a1"));
    assert_eq!(child.parent_session_id.as_deref(), Some("sess-parent"));
    assert_eq!(tokens(&child.economics), (9, 90, 3_000, 3_200));

    // claude-haiku-4-5: $1 input, $5 output, $0.10 cache read, $1.25 5m cache write per MTok.
    let parent_cost = (10.0 + 40.0 * 5.0 + 1_000.0 * 1.25) / 1e6;
    let child_cost = (9.0 + 90.0 * 5.0 + 3_000.0 * 0.1 + 3_200.0 * 1.25) / 1e6;
    let rolled = transcript.rolled_up_economics();
    assert_usd(rolled.total_cost_usd, parent_cost + child_cost);
    assert!(rolled.is_fully_priced);
}

#[test]
fn inline_sidechain_entries_become_a_subagent_transcript() {
    let transcript = parse_fixture("inline-sidechain.jsonl");

    assert_eq!(tokens(&transcript.economics), (10, 20, 0, 0));
    assert_eq!(transcript.turns.len(), 2);
    assert_eq!(transcript.subagents.len(), 1);
    let child = &transcript.subagents[0];
    assert_eq!(child.subagent_role.as_deref(), Some("agent-b7"));
    assert_eq!(child.parent_session_id.as_deref(), Some("sess-inline"));
    assert_eq!(tokens(&child.economics), (7, 9, 0, 0));
    assert_eq!(child.turns.len(), 2);
}

#[test]
fn claude_haiku_5_5_is_priced() {
    // Prompt is 55,000 tokens, under Haiku 5.5's 100,000-token price tier: $0.10 input, $0.50
    // output, $0.01 cache read, $0.125 5m cache write per MTok.
    let transcript = parse_fixture("haiku-5-5.jsonl");

    assert!(transcript.economics.is_fully_priced);
    assert_usd(
        transcript.economics.total_cost_usd,
        (1_000.0 * 0.10 + 2_000.0 * 0.50 + 50_000.0 * 0.01 + 4_000.0 * 0.125) / 1e6,
    );
}

#[test]
fn claude_sonnet_5_5_is_priced_at_its_own_rates() {
    // $2 input, $10 output, $0.10 cache read (not Sonnet 5's $0.20), $2.50 5m write per MTok.
    let transcript = parse_fixture("sonnet-5-5.jsonl");

    assert!(transcript.economics.is_fully_priced);
    assert_usd(
        transcript.economics.total_cost_usd,
        (1_000.0 * 2.0 + 2_000.0 * 10.0 + 50_000.0 * 0.10 + 4_000.0 * 2.5) / 1e6,
    );
}

#[test]
fn stream_json_output_is_recognized_as_claude_code() {
    let bytes = std::fs::read(fixture_dir().join("stream-json.jsonl")).expect("read fixture");
    let sample = &bytes[..bytes.len().min(2048)];
    assert_eq!(detect_orchestrator(sample), Some(OrchestratorKind::ClaudeCode));
}

#[test]
fn stream_json_output_is_parsed_and_priced() {
    let transcript = parse_fixture("stream-json.jsonl");

    assert_eq!(transcript.session_id, "sess-stream");
    assert_eq!(transcript.model_family, "claude-sonnet-5-5");
    assert_eq!(tokens(&transcript.economics), (4 + 2, 80 + 9, 6_000 + 10_000, 4_000 + 100));
    assert_eq!(transcript.economics.provided_cost_usd, Some(0.0321));

    // The Agent tool's branch (parent_tool_use_id = toolu_a) is its own child transcript.
    assert_eq!(transcript.subagents.len(), 1);
    let child = &transcript.subagents[0];
    assert_eq!(child.subagent_role.as_deref(), Some("toolu_a"));
    assert_eq!(tokens(&child.economics), (6, 12, 0, 1_500));

    let main_cost = (6.0 * 2.0 + 89.0 * 10.0 + 16_000.0 * 0.10 + 4_100.0 * 2.5) / 1e6;
    let child_cost = (6.0 * 2.0 + 12.0 * 10.0 + 1_500.0 * 2.5) / 1e6;
    assert_usd(transcript.rolled_up_economics().total_cost_usd, main_cost + child_cost);
}

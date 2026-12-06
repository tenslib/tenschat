//! # What some templates need before they render
//!
//! A few chat templates read a conversation in a shape of their own, or refuse one that the API allows: they are
//! given the messages and variables in that shape here, before rendering ([`super::request::prepare`]). Nothing here
//! decides how a reply is written or read; that is learned from the template (the private `wire` module).
//!
//! ```text
//!   Ministral 3        reasoning and text as content blocks
//!   TranslateGemma     a user message as one block with the languages to translate between
//!   DeepSeek V4, V4.1  tool results in the order of their calls; V4.1's reasoning efforts by its own names;
//!                      V4.1's tools also on a system message
//! ```
//!
//! The templates are known by texts their sources hold. Each adjustment follows what the template's own code
//! expects, as llama.cpp's chat layer gives it too (cited per function; MIT licence, see NOTICE.md).

use serde_json::Value;

/// Whether a template is LFM2's: its tool list stands between `<|tool_list_start|>` and `<|tool_list_end|>`.
fn is_lfm2(source: &str) -> bool {
    source.contains("<|tool_list_start|>") && source.contains("<|tool_list_end|>")
}

/// Whether a template is LFM2's or LFM2.5's.
pub(crate) fn is_lfm2_family(source: &str) -> bool {
    is_lfm2(source) || (source.contains("List of tools: ") && !source.contains("<|tool_list_start|>"))
}

/// Whether a template is Ministral 3's (or Mistral Large 3's): Mistral Small 3.2 has `[CALL_ID]`, which these
/// have not.
pub(crate) fn is_ministral3(source: &str) -> bool {
    let has = |text: &str| source.contains(text);
    has("[SYSTEM_PROMPT]") && has("[TOOL_CALLS]") && has("[ARGS]") && !has("[CALL_ID]")
}

/// Whether a template is DeepSeek's of V3.2 or later: one that defines `dsml_token` and writes calls with it, or
/// V4.1's, which never names the variable and spells its tags with a space after the mark.
pub(crate) fn is_deepseek_v3_2(source: &str) -> bool {
    let has = |text: &str| source.contains(text);
    (has("dsml_token") && has("DSML") && (has("function_calls") || has("tool_calls"))) || has("｜DSML｜ calls>")
}

/// Whether a template is TranslateGemma's: "user content must follow a custom schema with language codes".
pub(crate) fn is_translate_gemma(source: &str) -> bool {
    source.contains("[source_lang_code]") && source.contains("[target_lang_code]")
}

/// Whether a template is K2 Horizon's.
pub(crate) fn is_k2_horizon(source: &str) -> bool {
    source.contains("<|ifm|im_start|>") && source.contains("<ifm|tool_calls>")
}

/// Whether a template is Gemma 4's.
pub(crate) fn is_gemma4(source: &str) -> bool {
    source.contains("'<|tool_call>call:'")
}

/// The messages as Ministral 3's template reads them: a system or assistant message's content is a list of
/// blocks, its reasoning first as `{"type": "thinking", "thinking": ...}`, then its text as `{"type": "text",
/// "text": ...}` (content that is a list already is taken as it is), and it has no `reasoning_content`.
///
/// UPSTREAM llama.cpp f6d944f6d5d3 common/parsers/ministral3.cpp 7-43.
pub(crate) fn ministral3_messages(messages: &mut Value) {
    for message in messages.as_array_mut().into_iter().flatten() {
        if !matches!(message["role"].as_str(), Some("system" | "assistant")) {
            continue;
        }
        let mut blocks = Vec::new();
        if let Some(reasoning) = message["reasoning_content"].as_str() {
            blocks.push(serde_json::json!({"type": "thinking", "thinking": reasoning}));
        }
        match message.get("content") {
            Some(Value::String(text)) => blocks.push(serde_json::json!({"type": "text", "text": text})),
            Some(Value::Array(given)) => blocks.extend(given.iter().cloned()),
            _ => {}
        }
        if let Some(members) = message.as_object_mut() {
            members.insert("content".into(), Value::Array(blocks));
            members.remove("reasoning_content");
        }
    }
}

/// The messages as TranslateGemma's template reads them: a user message's content is one part, its text (the
/// text parts joined by line breaks) with the languages to translate from and to, which a request gives as the
/// template variables `source_lang_code` and `target_lang_code` ("defaulting to en-GB").
///
/// UPSTREAM llama.cpp f6d944f6d5d3 common/parsers/translate-gemma.cpp 10-44.
pub(crate) fn translate_gemma_messages(messages: &mut Value, variables: &serde_json::Map<String, Value>) {
    let language = |name: &str| variables.get(name).and_then(Value::as_str).unwrap_or("en-GB").to_string();
    let (source, target) = (language("source_lang_code"), language("target_lang_code"));
    for message in messages.as_array_mut().into_iter().flatten() {
        if message["role"] != "user" {
            continue;
        }
        let text = match &message["content"] {
            Value::String(text) => text.clone(),
            Value::Array(parts) => {
                let mut text = String::new();
                for part in parts {
                    if !text.is_empty() {
                        text.push('\n');
                    }
                    text.push_str(part["text"].as_str().unwrap_or_default());
                }
                text
            }
            _ => String::new(),
        };
        message["content"] = serde_json::json!([{
            "type": "text", "text": text, "source_lang_code": source, "target_lang_code": target,
        }]);
    }
}

/// Whether a DeepSeek template (V3.2 or later) is V4's, and whether it is V4.1's: V4 "names the tool call block
/// 'tool_calls' instead of 'function_calls'", and V4.1's tag names "carry a leading space".
fn deepseek_version(source: &str) -> (bool, bool) {
    let v4 = !source.contains("function_calls");
    (v4, v4 && source.contains("｜DSML｜ calls>"))
}

/// What a DeepSeek template (V3.2 or later) is given before it renders (V3.2: nothing):
///
/// - V4: tool results that follow one another are put in the order of the calls they answer, by call id, because
///   DeepSeek's own code for V4 writes such results as one user block in the order of the assistant's calls; and
///   a response format's schema is given to the template as `response_format`.
/// - V4.1: a `reasoning_effort` the template would refuse is mapped ("minimal -> low, xhigh -> max, medium ->
///   default").
///
/// Returns the tools the reply's calls are read with, where they are not the request's own: V4.1 "can declare
/// tools on a system message instead of top-level 'tools'".
///
/// UPSTREAM llama.cpp f6d944f6d5d3 common/parsers/deepseek.cpp 4-131.
pub(crate) fn deepseek_before_render(
    source: &str,
    messages: &mut Value,
    variables: &mut serde_json::Map<String, Value>,
    tools: &Value,
    json_schema: Option<&Value>,
) -> Option<Value> {
    let (v4, v41) = deepseek_version(source);
    let mut declared = None;
    if v41 && !tools.as_array().is_some_and(|tools| !tools.is_empty()) {
        let on_system = (messages.as_array().into_iter().flatten())
            .filter(|message| message["role"] == "system")
            .filter_map(|message| message["tools"].as_array())
            .flatten()
            .cloned();
        let all: Vec<Value> = tools.as_array().into_iter().flatten().cloned().chain(on_system).collect();
        if !all.is_empty()
            || messages.as_array().into_iter().flatten().any(|m| m["role"] == "system" && m["tools"].is_array())
        {
            declared = Some(Value::Array(all));
        }
    }
    if v4 {
        deepseek_v4_sort_tool_results(messages);
        if let Some(schema) = json_schema.filter(|schema| schema.is_object()) {
            variables.insert("response_format".into(), schema.clone());
        }
    }
    if v41 {
        let mapped = match variables.get("reasoning_effort").and_then(Value::as_str) {
            Some("minimal") => Some(Value::from("low")),
            Some("xhigh") => Some(Value::from("max")),
            Some("medium") => Some(Value::Null),
            _ => None,
        };
        if let Some(mapped) = mapped {
            variables.insert("reasoning_effort".into(), mapped);
        }
    }
    declared
}

/// Puts each run of tool results in the order of the calls of the assistant message before it, by call id; a
/// result whose id is no call's sorts first, and the order is otherwise kept.
fn deepseek_v4_sort_tool_results(messages: &mut Value) {
    let Some(list) = messages.as_array_mut() else { return };
    let mut call_order: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let mut at = 0;
    while at < list.len() {
        let role = list[at]["role"].as_str().unwrap_or_default().to_string();
        if role == "assistant"
            && let Some(calls) = list[at]["tool_calls"].as_array().filter(|calls| !calls.is_empty())
        {
            call_order.clear();
            for (place, call) in calls.iter().enumerate() {
                if let Some(id) = call["id"].as_str().filter(|id| !id.is_empty()) {
                    call_order.insert(id.to_string(), place);
                }
            }
            at += 1;
            continue;
        }
        if role != "user" && role != "tool" {
            at += 1;
            continue;
        }
        // "collect a maximal run of user/tool messages - they render into one user block"
        let mut tool_positions = Vec::new();
        let mut run_end = at;
        while run_end < list.len() {
            match list[run_end]["role"].as_str() {
                Some("tool") => tool_positions.push(run_end),
                Some("user") => {}
                _ => break,
            }
            run_end += 1;
        }
        if tool_positions.len() > 1 && !call_order.is_empty() {
            let mut results: Vec<Value> = tool_positions.iter().map(|&position| list[position].clone()).collect();
            let order = |message: &Value| {
                message["tool_call_id"].as_str().and_then(|id| call_order.get(id)).copied().unwrap_or(0)
            };
            results.sort_by_key(order);
            for (position, result) in tool_positions.into_iter().zip(results) {
                list[position] = result;
            }
        }
        at = run_end;
    }
}

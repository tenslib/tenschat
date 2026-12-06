//! # A reply's parts: reasoning, answer, tool calls
//!
//! What a reply is read into ([`super::format::Format::parse`]): its reasoning, its answer and its tool calls, each
//! call with a name, an id and arguments as JSON text whatever form the model wrote them in (JSON, an element per
//! argument, Python-style keyword arguments). While a reply is still being written its calls' arguments are a
//! beginning of the final text, so that a reply can be read again after each token and the difference sent on
//! ([`super::format::deltas`]).

use serde_json::Value;

/// A tool call read from a reply.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolCall {
    /// The function's name.
    pub name: String,
    /// The arguments, as JSON text; a beginning of it while the call is still being written.
    pub arguments: String,
    /// The call's id, when the model's form has one.
    pub id: String,
}

/// A reply read into its parts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Message {
    /// The answer.
    pub content: String,
    /// The reasoning.
    pub reasoning: String,
    /// The tool calls, in the reply's order.
    pub tool_calls: Vec<ToolCall>,
}

/// A function's parameters schema; one that is absent or empty is an object with no properties.
pub(crate) fn tool_parameters(function: &Value) -> Value {
    match function.get("parameters") {
        Some(Value::Null) | None => {}
        Some(Value::Object(members)) if members.is_empty() => {}
        Some(parameters) => return parameters.clone(),
    }
    serde_json::json!({"type": "object", "properties": {}})
}

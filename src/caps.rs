//! # What a chat template can take: its capabilities
//!
//! Templates differ in what they read of a conversation: some render tools and tool calls and some do not, some
//! expect a call's arguments as an object and some as JSON text, some have no system role. A server has to give
//! each template its messages in the form it reads. llama.cpp finds this out by rendering small test
//! conversations and looking at which of their values the template used; this does the same.
//!
//! ```text
//!   template + a test conversation whose values are watched --render--> which values were read?
//!        tools[0].function.name read               -> supports_tools
//!        messages[1].tool_calls read               -> supports_tool_calls
//!        ...tool_calls[0].function.arguments.arg   -> supports_object_arguments
//!        ...tool_calls[1].function                 -> supports_parallel_tool_calls
//!        messages[0].content of a system message   -> supports_system_role
//! ```
//!
//! What the answers are for: a call's arguments, JSON text in a request, are given as an object to a template that
//! reads them as one and as the text to one that does not; and a request that does not say whether several calls
//! may come at once gets what its template can render.
//!
//! In llama.cpp a value counts as used when the template looks it up, tests it, iterates it or writes it out, which
//! its own template engine records; here the test conversation's objects and arrays are given to minijinja as
//! objects that record every member looked up in them.

// UPSTREAM llama.cpp f6d944f6d5d3 common/jinja/caps.cpp (`caps_get`): the test conversations and what each tells.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use minijinja::value::{Enumerator, Object, ObjectRepr, Value};
use serde_json::json;

/// What a template can take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Caps {
    /// It renders the request's tools.
    pub supports_tools: bool,
    /// It renders an assistant message's tool calls.
    pub supports_tool_calls: bool,
    /// It renders a system message.
    pub supports_system_role: bool,
    /// It renders the second of two calls in one message.
    pub supports_parallel_tool_calls: bool,
    /// It reads a call's arguments as an object (its members, or through `tojson` or a loop), not as text.
    pub supports_object_arguments: bool,
}

/// The members looked up during a rendering, as paths such as `messages/1/tool_calls`.
type Used = Arc<Mutex<BTreeSet<String>>>;

/// A JSON object or array given to a template, which records the members the template looks up in it.
#[derive(Debug)]
struct Watched {
    value: serde_json::Value,
    path: String,
    used: Used,
}

/// `value` for a template: an object or an array watched, anything else as it is.
fn watched(value: &serde_json::Value, path: String, used: &Used) -> Value {
    if value.is_object() || value.is_array() {
        Value::from_object(Watched { value: value.clone(), path, used: Arc::clone(used) })
    } else {
        Value::from(minijinja::value::Serde(value))
    }
}

impl Object for Watched {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        if self.value.is_array() { ObjectRepr::Seq } else { ObjectRepr::Map }
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        let (child, name) = match &self.value {
            serde_json::Value::Array(items) => {
                let index = key.as_usize()?;
                (items.get(index)?, index.to_string())
            }
            other => {
                let name = key.as_str()?;
                (other.get(name)?, name.to_string())
            }
        };
        let path = format!("{}/{name}", self.path);
        self.used.lock().expect("no panic while it is held").insert(path.clone());
        Some(watched(child, path, &self.used))
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        match &self.value {
            serde_json::Value::Array(items) => Enumerator::Seq(items.len()),
            serde_json::Value::Object(members) => Enumerator::Values(members.keys().map(Value::from).collect()),
            _ => Enumerator::Empty,
        }
    }
}

/// One test rendering: whether it succeeded, and the members it looked up.
struct Probe {
    succeeded: bool,
    used: BTreeSet<String>,
}

impl Probe {
    fn used(&self, path: &str) -> bool {
        self.used.contains(path)
    }
}

/// Renders the test conversation `messages` (with `tools`) and records what the template read. A template that
/// fails is tried once more with an empty `reasoning_content` on every assistant message, which some require.
fn probe(template: &super::ChatTemplate, messages: serde_json::Value, tools: serde_json::Value) -> Probe {
    let mut messages = messages;
    for attempt in 0..2 {
        let used: Used = Arc::default();
        let context = [
            ("messages", watched(&messages, "messages".into(), &used)),
            ("tools", watched(&tools, "tools".into(), &used)),
            ("bos_token", Value::from("")),
            ("eos_token", Value::from("")),
            ("add_generation_prompt", Value::from(true)),
        ];
        let succeeded = template.render_values(context.into_iter().collect()).is_ok();
        if !succeeded && attempt == 0 {
            let mut added = false;
            for message in messages.as_array_mut().into_iter().flatten() {
                if message["role"] == "assistant" && message.get("reasoning_content").is_none() {
                    message["reasoning_content"] = json!("");
                    added = true;
                }
            }
            if added {
                continue;
            }
        }
        let used = std::mem::take(&mut *used.lock().expect("no panic while it is held"));
        return Probe { succeeded, used };
    }
    unreachable!("the second attempt returns")
}

/// A conversation with a tool call and its result; `arguments` is the call's arguments, and `second` adds a second
/// call to the same message. The values are llama.cpp's, on purpose: a template may test them (Mistral's wants an
/// id of nine characters), and the answers should be the same as llama.cpp's.
fn tool_conversation(arguments: &serde_json::Value, second: bool) -> serde_json::Value {
    let call = |id: &str| json!({"id": id, "type": "function", "function": {"name": "tool1", "arguments": arguments}});
    let mut calls = vec![call("call00001")];
    if second {
        calls.push(call("call00002"));
    }
    json!([
        {"role": "user", "content": "User message"},
        // Some templates expect empty content with tool calls.
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "content": "Tool response", "tool_call_id": "call00001"},
        {"role": "assistant", "content": "The tool response was 'tool response'"},
        {"role": "user", "content": "User message"},
    ])
}

fn test_tools() -> serde_json::Value {
    json!([{
        "name": "tool",
        "type": "function",
        "function": {
            "name": "tool1",
            "description": "Tool description",
            "parameters": {
                "type": "object",
                "properties": {"arg": {"type": "string", "description": "Arg description"}},
                "required": ["arg"],
            },
        },
    }])
}

impl Caps {
    /// The capabilities of `template`, found by rendering test conversations with it.
    pub fn detect(template: &super::ChatTemplate) -> Caps {
        let mut caps = Caps {
            supports_tools: true,
            supports_tool_calls: true,
            supports_system_role: true,
            supports_parallel_tool_calls: true,
            supports_object_arguments: false,
        };
        const TOOL_NAME: &str = "tools/0/function/name";
        const TOOL_CALLS: &str = "messages/1/tool_calls";
        let system =
            json!([{"role": "system", "content": "System message"}, {"role": "user", "content": "User message"}]);
        if !probe(template, system, json!([])).used("messages/0/content") {
            caps.supports_system_role = false;
        }
        // A call with its arguments as an object.
        let with_object = probe(template, tool_conversation(&json!({"arg": "value"}), false), test_tools());
        if with_object.succeeded {
            caps.supports_tools = with_object.used(TOOL_NAME);
            caps.supports_tool_calls = with_object.used(TOOL_CALLS);
            caps.supports_object_arguments =
                caps.supports_tool_calls && with_object.used("messages/1/tool_calls/0/function/arguments/arg");
        }
        if !caps.supports_object_arguments {
            // And as JSON text.
            let with_text = probe(template, tool_conversation(&json!(r#"{"arg": "value"}"#), false), test_tools());
            if !with_text.succeeded {
                (caps.supports_tools, caps.supports_tool_calls) = (false, false);
            } else {
                if !with_text.used(TOOL_NAME) {
                    caps.supports_tools = false;
                }
                if !with_text.used(TOOL_CALLS) {
                    caps.supports_tool_calls = false;
                }
            }
        }
        let arguments =
            if caps.supports_object_arguments { json!({"arg": "value"}) } else { json!(r#"{"arg": "value"}"#) };
        let two_calls = probe(template, tool_conversation(&arguments, true), test_tools());
        if !two_calls.succeeded || !two_calls.used("messages/1/tool_calls/1/function") {
            caps.supports_parallel_tool_calls = false;
        }
        caps
    }
}

/// Gives every tool call of `messages` its arguments as an object where they are JSON text: for a template that
/// reads them as an object ([`Caps::supports_object_arguments`]; llama.cpp's `func_args_not_string`).
///
/// # Errors
///
/// Arguments that are not JSON.
pub(crate) fn arguments_as_objects(messages: &mut serde_json::Value) -> Result<(), String> {
    for message in messages.as_array_mut().into_iter().flatten() {
        let calls = message.get_mut("tool_calls").and_then(serde_json::Value::as_array_mut);
        for call in calls.into_iter().flatten() {
            let Some(arguments) = call.get_mut("function").and_then(|function| function.get_mut("arguments")) else {
                continue;
            };
            if let Some(text) = arguments.as_str() {
                *arguments = serde_json::from_str(text)
                    .map_err(|e| format!("Failed to parse tool call arguments as JSON: {e}"))?;
            }
        }
    }
    Ok(())
}

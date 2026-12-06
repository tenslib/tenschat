//! # tenschat: chat templates and tool calling
//!
//! A chat model is trained on conversations written in one exact format: special markers around each
//! turn, a role name, sometimes a default system prompt. That format is shipped with the model as a
//! **Jinja2 template** (GGUF `tokenizer.chat_template`, or `chat_template` in `tokenizer_config.json`).
//! To talk to the model, the conversation is rendered through its template, and the resulting text is
//! tokenised.
//!
//! ```text
//!   [{role: system, ...}, {role: user, ...}] --template--> "<|im_start|>system\n...<|im_end|>\n..."
//!                                                       --tokenizer--> ids
//! ```
//!
//! The rendered text is tokenised without adding special tokens for a model directory, as transformers does it (the
//! template writes BOS itself); for a GGUF file the vocabulary adds its BOS, as in llama.cpp. That is the caller's
//! to do.
//!
//! ## What a template is given
//!
//! | name | what |
//! |---|---|
//! | `messages` | the conversation, a list of `{role, content}`, an assistant turn of gpt-oss with `thinking` |
//! | `add_generation_prompt` | true to end with the opening of the assistant's turn |
//! | `bos_token`, `eos_token`, ... | the special tokens, as strings |
//! | `tools`, `documents` | null for a conversation ([`ChatTemplate::render`]); a request's tools for [`ChatTemplate::render_json`] |
//! | `raise_exception(msg)` | stops rendering with an error |
//! | `strftime_now(fmt)` | the local time, formatted |
//! | `namespace(...)` | Jinja's, whose lists a template can add to (`ns.items.append(x)`, `pop`) |
//! | `tojson` filter | Python's `json.dumps`, with its default `", "` and `": "` separators |
//!
//! Templates are compiled with `trim_blocks` and `lstrip_blocks` on, and loop controls
//! (`break`, `continue`) enabled, as transformers does.
//!
//! ## Sandboxing
//!
//! Templates come from the model file and are untrusted. minijinja cannot reach files, processes or
//! the network, and objects passed in cannot be changed. On top of that, rendering is given a fixed
//! amount of "fuel" (see [`RENDER_FUEL`]), so a template that loops forever is stopped.

mod adjust;
pub mod caps;
pub mod format;
// The generic tool form and the learning of a template's call form are how `request` and `format` work, not part of
// what this crate offers: private, so that they can change without breaking anyone.
mod generic;
pub mod reply;
pub mod request;
mod wire;

/// The JSON schema of the generic tool form's reply (an envelope that is a call of `tools` or an answer), as
/// [`request::prepare`] uses it for a template with no place for tools. Not part of the API: the maintainers' tools
/// compare it with a reference.
#[doc(hidden)]
#[must_use]
pub fn generic_schema(tools: &serde_json::Value, parallel: bool, required: bool) -> serde_json::Value {
    generic::schema(tools, parallel, required)
}

use std::collections::BTreeMap;
use std::fmt::Write as _;

use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, Serde, Value, ValueKind};
use minijinja::{Environment, ErrorKind};

// The libraries this one builds on, as the code names them: tensformats' canonical model and error type,
// tenstok's tokenizer files.
use tensformats::{canonical, error};

use tenstok as tokenizer;

// The README's example is compiled and run with the documentation tests, so that it cannot go stale.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeExample;

use crate::canonical::Metadata;
use crate::error::{Error, Result};

/// The most instructions a template may execute in one rendering.
///
/// DECISION: real chat templates use a few thousand instructions per message. Ten million allows
/// conversations of thousands of turns while stopping a runaway template within about a second.
pub const RENDER_FUEL: u64 = 10_000_000;

/// One turn of a conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    /// `system`, `user` or `assistant`.
    pub role: String,
    /// The text of the turn.
    pub content: String,
    /// An assistant turn's reasoning, kept apart from its answer where the model's template asks for that
    /// ([`Message::assistant_reply_after`]); `None` otherwise, and then not given to the template.
    pub thinking: Option<String>,
    /// How many pictures the turn shows before its text (the pictures themselves are the session's). The
    /// template is then given the content as parts, an image part for each and the text, as an API's request
    /// has them; a template without a place for pictures cannot render such a turn.
    pub pictures: usize,
}

/// The fields a template sees. A message with reasoning gives it as `thinking` and as `reasoning_content`, as
/// transformers 5.22.2 does (its `_alias_reasoning_fields` takes the first of `reasoning_content`, `thinking` and
/// `reasoning` that is set, and writes it under `reasoning_content` and, unless the message has a `thinking`
/// already, under `thinking`). gpt-oss's template reads `thinking`, K2-Horizon's `reasoning_content`.
impl serde::Serialize for Message {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("role", &self.role)?;
        if self.pictures == 0 {
            map.serialize_entry("content", &self.content)?;
        } else {
            let mut parts = vec![serde_json::json!({"type": "image"}); self.pictures];
            parts.push(serde_json::json!({"type": "text", "text": self.content}));
            map.serialize_entry("content", &parts)?;
        }
        if let Some(thinking) = &self.thinking {
            map.serialize_entry("thinking", thinking)?;
            map.serialize_entry("reasoning_content", thinking)?;
        }
        map.end()
    }
}

/// Reasoning blocks a template opens at the end of its generation prompt, so that the reply starts inside one
/// and only its closing tag is generated: (opening, closing). K2-Horizon's (`<ifm|think>` for the default
/// reasoning_effort 'high', and the 'medium' and 'low' ones).
///
/// K2-Horizon's template ends its generation prompt with `<|ifm|im_start|>assistant`, a line break, `<ifm|think>`
/// and a line break for the reasoning effort 'high' (its default), so a reply starts inside the block; and it
/// raises for an earlier assistant turn without a thinking field. So the text before the closing tag is the
/// reasoning and the rest the content, as llama.cpp splits it. The tag is the one the rendered prompt opened, so
/// that of the requested effort, and only it is looked for. Other templates (Qwen3's splits `<think>` itself) keep
/// the whole reply as content.
pub const OPENED_REASONING: [(&str, &str); 3] = [
    ("<ifm|think>", "</ifm|think>"),
    ("<ifm|think_fast>", "</ifm|think_fast>"),
    ("<ifm|think_faster>", "</ifm|think_faster>"),
];

/// The closing tag of the reasoning block a rendered generation prompt leaves open ([`OPENED_REASONING`]).
pub fn opened_reasoning(prompt: &str) -> Option<&'static str> {
    let prompt = prompt.trim_end();
    OPENED_REASONING.iter().find(|(open, _)| prompt.ends_with(open)).map(|&(_, close)| close)
}

/// The reasoning blocks whose tags are a pair, opening and closing: Qwen3's and DeepSeek's `<think>`, and
/// K2-Horizon's three ([`OPENED_REASONING`]).
const REASONING_BLOCKS: [(&str, &str); 4] = [
    ("<think>", "</think>"),
    ("<ifm|think>", "</ifm|think>"),
    ("<ifm|think_fast>", "</ifm|think_fast>"),
    ("<ifm|think_faster>", "</ifm|think_faster>"),
];

/// A list a template can change: `x.append(y)`, `x.pop(0)`, `x.extend(z)`, `x.insert(i, y)`.
///
/// Jinja2's lists are Python's, and templates use that to gather things as they go (Kimi K2's keeps the ids of a
/// turn's tool calls in `namespace(ids=[])`, appends each, and pops them for the results that follow). minijinja's
/// lists cannot change, and a call of `append` on one is an unknown method. So a list given to `namespace(...)`,
/// the one place a template can keep a value across loop bodies, becomes one of these ([`growing_namespace`]). A
/// list held in a plain variable still cannot grow.
///
/// DECISION: where the template engines differ, templates have Jinja2's meaning, as transformers runs them: a
/// string added to none or to an undefined value is an error, `in` with an undefined operand is false, and `in`
/// between lists tests membership. `append` and `pop` on lists the template itself made are allowed, as plain
/// Jinja2 and llama.cpp allow them, since they cannot change the objects passed in; transformers refuses them.
#[derive(Debug, Default)]
struct GrowingList(std::sync::Mutex<Vec<Value>>);

impl minijinja::value::Object for GrowingList {
    fn repr(self: &std::sync::Arc<Self>) -> minijinja::value::ObjectRepr {
        minijinja::value::ObjectRepr::Seq
    }

    fn get_value(self: &std::sync::Arc<Self>, key: &Value) -> Option<Value> {
        let items = self.0.lock().ok()?;
        // An index from the end is negative, as in Python.
        let index = key.as_i64()?;
        let index = if index < 0 { index + items.len() as i64 } else { index };
        items.get(usize::try_from(index).ok()?).cloned()
    }

    fn enumerate(self: &std::sync::Arc<Self>) -> minijinja::value::Enumerator {
        minijinja::value::Enumerator::Seq(self.0.lock().map_or(0, |items| items.len()))
    }

    fn call_method(
        self: &std::sync::Arc<Self>,
        _state: &mut minijinja::State<'_, '_>,
        method: &str,
        args: &[Value],
    ) -> std::result::Result<Value, minijinja::Error> {
        let wrong = |what: &str| minijinja::Error::new(ErrorKind::InvalidOperation, format!("list.{method}: {what}"));
        // What is added is looked at before this list is locked: it may be this list (`a.extend(a)` reads it), and
        // a list that holds itself, or lists nested without end, cannot be written or dropped.
        let added: Vec<Value> = match (method, args) {
            ("append", [item]) | ("insert", [_, item]) => vec![item.clone()],
            ("extend", [more]) => more.try_iter()?.collect(),
            _ => Vec::new(),
        };
        for item in &added {
            let (depth, cycle) = nesting(item, self, MAX_LIST_DEPTH);
            if cycle {
                return Err(wrong("a list cannot hold itself"));
            }
            if depth > MAX_LIST_DEPTH {
                return Err(wrong(&format!("lists nested more than {MAX_LIST_DEPTH} levels deep")));
            }
        }
        let mut items = self.0.lock().map_err(|_| wrong("the list cannot be read"))?;
        // Where an index of Python's points to in a list of `len` items, kept within it.
        let place = |index: &Value, len: usize| -> std::result::Result<usize, minijinja::Error> {
            let index = index.as_i64().ok_or_else(|| wrong("the index is not a whole number"))?;
            let index = if index < 0 { index + len as i64 } else { index };
            Ok(index.clamp(0, len as i64) as usize)
        };
        match (method, args) {
            ("append", [item]) => items.push(item.clone()),
            ("extend", [_]) => items.extend(added),
            ("insert", [index, item]) => {
                let at = place(index, items.len())?;
                items.insert(at, item.clone());
            }
            ("pop", []) => return items.pop().ok_or_else(|| wrong("pop from an empty list")),
            ("pop", [index]) => {
                let at = place(index, items.len())?;
                if at >= items.len() {
                    return Err(wrong("pop index out of range"));
                }
                return Ok(items.remove(at));
            }
            ("append" | "extend" | "insert" | "pop", _) => return Err(wrong("wrong number of arguments")),
            _ => return Err(minijinja::Error::from(ErrorKind::UnknownMethod)),
        }
        Ok(Value::from(()))
    }
}

/// The widest indent `tojson` takes.
const MAX_JSON_INDENT: usize = 64;
/// The deepest nesting `tojson` writes.
const MAX_JSON_DEPTH: usize = 512;
/// The deepest nesting of lists a [`GrowingList`] may be given: beyond it a value cannot be written or even dropped
/// without running out of stack.
const MAX_LIST_DEPTH: usize = 256;

/// How deeply `value` nests lists and maps, up to `limit + 1`; and whether `list` is among the lists in it.
fn nesting(value: &Value, list: &GrowingList, limit: usize) -> (usize, bool) {
    if let Some(other) = value.downcast_object_ref::<GrowingList>() {
        if std::ptr::eq(other, list) {
            return (1, true);
        }
        // Copied out first: a list is locked only while it is read.
        let items: Vec<Value> = other.0.lock().map(|items| items.clone()).unwrap_or_default();
        return nested_in(&items, list, limit);
    }
    match value.kind() {
        ValueKind::Seq | ValueKind::Map if limit > 0 => match value.try_iter() {
            Ok(keys) => {
                let items: Vec<Value> = if value.kind() == ValueKind::Map {
                    keys.filter_map(|key| value.get_item(&key).ok()).collect()
                } else {
                    keys.collect()
                };
                nested_in(&items, list, limit)
            }
            Err(_) => (1, false),
        },
        ValueKind::Seq | ValueKind::Map => (1, false),
        _ => (0, false),
    }
}

/// [`nesting`] of a list's items, plus the list itself.
fn nested_in(items: &[Value], list: &GrowingList, limit: usize) -> (usize, bool) {
    let mut deepest = 0;
    for item in items {
        let (depth, found) = nesting(item, list, limit.saturating_sub(1));
        if found {
            return (depth + 1, true);
        }
        deepest = deepest.max(depth);
        if deepest > limit {
            break;
        }
    }
    (deepest + 1, false)
}

/// Jinja's `namespace(...)`, with every list among its values made a [`GrowingList`].
fn growing_namespace(defaults: Option<Value>, kwargs: Kwargs) -> std::result::Result<Value, minijinja::Error> {
    use minijinja::value::{ArgType, ValueOrKwargs};
    let growing = |value: Value| -> std::result::Result<Value, minijinja::Error> {
        let plain_list = value.kind() == ValueKind::Seq && value.downcast_object_ref::<GrowingList>().is_none();
        match plain_list {
            true => Ok(Value::from_object(GrowingList(std::sync::Mutex::new(value.try_iter()?.collect())))),
            false => Ok(value),
        }
    };
    let mut members: BTreeMap<String, Value> = BTreeMap::new();
    if let Some(defaults) = defaults.filter(|defaults| defaults.kind() == ValueKind::Map) {
        for key in defaults.try_iter()? {
            if let Some(name) = key.as_str() {
                members.insert(name.to_string(), growing(defaults.get_item(&key)?)?);
            }
        }
    }
    for name in kwargs.args() {
        members.insert(name.to_string(), growing(kwargs.get::<Value>(name)?)?);
    }
    kwargs.assert_all_used()?;
    let members = Value::from(members);
    minijinja::functions::namespace(Some(<ValueOrKwargs as ArgType>::from_value(Some(&members))?))
}

/// The closing tag of the reasoning block that a rendered generation prompt ends inside, of any family
/// ([`REASONING_BLOCKS`]): the reply to such a prompt starts with reasoning. (Qwen3's prompt with thinking off
/// ends after an empty block, so inside none.)
fn reasoning_left_open(prompt: &str) -> Option<&'static str> {
    let prompt = prompt.trim_end();
    REASONING_BLOCKS.iter().find(|(open, _)| prompt.ends_with(open)).map(|&(_, close)| close)
}

impl Message {
    /// A message with the given role and content.
    pub fn new(role: &str, content: &str) -> Self {
        Message { role: role.to_string(), content: content.to_string(), thinking: None, pictures: 0 }
    }

    /// The assistant turn for a reply as the model wrote it. A reply in gpt-oss's harmony form
    /// ([`harmony_parts`]) becomes its final channel's text, with the analysis channel's as `thinking`: the
    /// fields gpt-oss's template asks for ("you should pass analysis messages [...] in the 'thinking' field,
    /// and final messages [...] in the 'content' field"), and stops on otherwise. Any other reply is kept
    /// whole; Qwen3's template, for one, takes its `<think>` block out of the content itself.
    ///
    /// This is the publisher's template's reading (content is the final channel's text; `thinking` may be given
    /// and is not rendered for earlier turns) and llama.cpp's split into the same parts. The commentary preambles
    /// that come with tool calls are not kept.
    pub fn assistant_reply(reply: &str) -> Self {
        Message::assistant_reply_after("", reply)
    }

    /// [`Message::assistant_reply`] for a reply to the rendered `prompt`. When the prompt leaves a reasoning
    /// block open ([`opened_reasoning`]), the reply is that block's text up to its closing tag, as `thinking`
    /// (given even when empty: K2-Horizon's template requires the field), and the rest as content; a reply that
    /// stopped before the closing tag is all reasoning.
    pub fn assistant_reply_after(prompt: &str, reply: &str) -> Self {
        if let Some((thinking, answer)) = harmony_parts(reply) {
            return Message {
                role: "assistant".to_string(),
                content: answer.to_string(),
                thinking: (!thinking.is_empty()).then(|| thinking.to_string()),
                pictures: 0,
            };
        }
        if let Some(close) = opened_reasoning(prompt) {
            let (thinking, answer) = reply.split_once(close).unwrap_or((reply, ""));
            return Message {
                role: "assistant".to_string(),
                content: answer.to_string(),
                thinking: Some(thinking.to_string()),
                pictures: 0,
            };
        }
        Message::new("assistant", reply)
    }
}

/// A reply in gpt-oss's harmony form, `<|channel|>analysis<|message|>REASONING<|end|><|start|>assistant
/// <|channel|>final<|message|>ANSWER`: (REASONING, ANSWER), the answer without a closing `<|end|>` or
/// `<|return|>`. A reply that stopped inside its analysis (no final channel) is (REASONING, ""), as llama.cpp's
/// parser gives it, so that it can go back to the template. `None` for a reply in neither form.
pub fn harmony_parts(reply: &str) -> Option<(&str, &str)> {
    const FINAL: &str = "<|channel|>final<|message|>";
    const ANALYSIS: &str = "<|channel|>analysis<|message|>";
    let Some(at) = reply.find(FINAL) else {
        let body = reply.trim_start().strip_prefix(ANALYSIS)?;
        return Some((body.find("<|end|>").map_or(body, |cut| &body[..cut]), ""));
    };
    let mut answer = &reply[at + FINAL.len()..];
    for end in ["<|return|>", "<|end|>"] {
        if let Some(cut) = answer.find(end) {
            answer = &answer[..cut];
        }
    }
    let thinking = match reply[..at].find(ANALYSIS) {
        Some(from) => {
            let body = &reply[from + ANALYSIS.len()..at];
            body.find("<|end|>").map_or(body, |cut| &body[..cut])
        }
        None => "",
    };
    Some((thinking, answer))
}

/// Which part of a reply a piece of its text belongs to ([`ReplyParts`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Part {
    /// The model's reasoning before its answer.
    Reasoning,
    /// The answer.
    Answer,
}

/// What a marker in a reply does: starts the reasoning, starts the answer, or is only left out.
#[derive(Clone, Copy)]
enum Marker {
    Reasoning,
    Answer,
    Hidden,
}

/// The markers [`ReplyParts`] knows: the `<think>` block of Qwen3 and others, gpt-oss's harmony channels
/// ([`harmony_parts`]), and K2-Horizon's three reasoning blocks ([`OPENED_REASONING`]).
const MARKERS: [(&str, Marker); 13] = [
    ("<think>", Marker::Reasoning),
    ("</think>", Marker::Answer),
    ("<ifm|think>", Marker::Reasoning),
    ("</ifm|think>", Marker::Answer),
    ("<ifm|think_fast>", Marker::Reasoning),
    ("</ifm|think_fast>", Marker::Answer),
    ("<ifm|think_faster>", Marker::Reasoning),
    ("</ifm|think_faster>", Marker::Answer),
    ("<|channel|>analysis<|message|>", Marker::Reasoning),
    ("<|channel|>final<|message|>", Marker::Answer),
    ("<|start|>assistant", Marker::Hidden),
    ("<|end|>", Marker::Hidden),
    ("<|return|>", Marker::Hidden),
];

/// Splits a reply into its reasoning and its answer as it is generated, for a display that shows them apart and
/// for a server that sends them in separate fields: the text between a reasoning marker and the marker that ends
/// it is reasoning, the rest the answer, and the markers themselves are left out. Text that may be the start of a
/// marker is held back until it is known.
///
/// It reads the same markers in every model's reply. What goes back to a model's template as an earlier turn is
/// decided otherwise, by [`Message::assistant_reply_after`], for each family of models.
#[derive(Debug, Clone, Default)]
pub struct ReplyParts {
    /// Text that may be the start of a marker.
    pending: String,
    reasoning: bool,
}

impl ReplyParts {
    /// For a reply to the rendered `prompt`: it starts inside the reasoning when the prompt ends inside a reasoning
    /// block (K2-Horizon's [`OPENED_REASONING`], or a `<think>` a template opens for the model, as DeepSeek-R1's
    /// does), else with the answer.
    pub fn after(prompt: &str) -> Self {
        ReplyParts { pending: String::new(), reasoning: reasoning_left_open(prompt).is_some() }
    }

    /// Whether the text to come is reasoning.
    pub fn in_reasoning(&self) -> bool {
        self.reasoning
    }

    /// The next piece of the reply: the text it makes final, each run with its part, in order.
    pub fn push(&mut self, piece: &str) -> Vec<(Part, String)> {
        self.pending.push_str(piece);
        let mut out = Vec::new();
        loop {
            let found = MARKERS
                .iter()
                .filter_map(|&(text, marker)| self.pending.find(text).map(|at| (at, text, marker)))
                .min_by_key(|&(at, ..)| at);
            let Some((at, text, marker)) = found else { break };
            let before: String = self.pending.drain(..at).collect();
            self.emit(&mut out, before);
            self.pending.drain(..text.len());
            match marker {
                Marker::Reasoning => self.reasoning = true,
                Marker::Answer => self.reasoning = false,
                Marker::Hidden => {}
            }
        }
        // Keep back only a tail that could still become a marker.
        let keep = self
            .pending
            .char_indices()
            .map(|(i, _)| i)
            .find(|&i| MARKERS.iter().any(|(text, _)| text.starts_with(&self.pending[i..])))
            .unwrap_or(self.pending.len());
        let known: String = self.pending.drain(..keep).collect();
        self.emit(&mut out, known);
        out
    }

    /// The end of the reply: the text still held back, which was no marker after all.
    pub fn finish(&mut self) -> Vec<(Part, String)> {
        let mut out = Vec::new();
        let rest = std::mem::take(&mut self.pending);
        self.emit(&mut out, rest);
        out
    }

    /// `text` belongs to the part the reply is in; joined to the run before it when that is the same part.
    fn emit(&self, out: &mut Vec<(Part, String)>, text: String) {
        if text.is_empty() {
            return;
        }
        let part = if self.reasoning { Part::Reasoning } else { Part::Answer };
        match out.last_mut() {
            Some((last, run)) if *last == part => run.push_str(&text),
            _ => out.push((part, text)),
        }
    }
}

/// The special-token strings a template may refer to (`bos_token`, `eos_token`, ...): tenstok's, which reads them
/// from a directory's sidecar files.
pub use crate::tokenizer::hf_sidecars::SpecialTokens;

/// Sets the template variables for the tokens the model has (`bos_token`, `eos_token`, `unk_token`, `pad_token`).
/// The variables a template is given from the conversation and the model, which a request's own variables
/// (`chat_template_kwargs`) do not replace, whether set or left out.
const TEMPLATE_INPUTS: &[&str] =
    &["messages", "add_generation_prompt", "tools", "documents", "bos_token", "eos_token", "unk_token", "pad_token"];

fn insert_special<'a>(special: &'a SpecialTokens, context: &mut BTreeMap<&'a str, Value>) {
    for (name, value) in [
        ("bos_token", &special.bos),
        ("eos_token", &special.eos),
        ("unk_token", &special.unk),
        ("pad_token", &special.pad),
    ] {
        if let Some(text) = value {
            context.insert(name, Value::from(text.as_str()));
        }
    }
}

/// A compiled chat template.
#[derive(Debug)]
pub struct ChatTemplate {
    env: Environment<'static>,
    /// The template text, for display.
    source: String,
}

/// Name under which the template is stored in the environment.
const TEMPLATE_NAME: &str = "chat";

impl ChatTemplate {
    /// Compiles a template.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] if the template does not compile (for example it uses a Jinja feature
    /// minijinja lacks).
    ///
    /// # Panics
    ///
    /// Never in practice: the only `expect` is on building the default Jinja delimiters, which are
    /// always valid.
    pub fn new(source: &str) -> Result<Self> {
        let mut env = Environment::new();
        // trim_blocks and lstrip_blocks as transformers sets them. Like Python's Jinja2 (whose
        // keep_trailing_newline defaults to false), minijinja drops a single trailing newline.
        env.set_syntax(
            SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()
                .expect("default delimiters are valid"),
        );
        env.set_fuel(Some(RENDER_FUEL));
        // Python string and dict methods (.strip(), .items(), ...), as templates are written for Python.
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |message: String| -> std::result::Result<Value, minijinja::Error> {
            Err(minijinja::Error::new(ErrorKind::InvalidOperation, message))
        });
        // A format the C library does not know ("%Q", a lone "%") is an error of the template's, not a panic.
        env.add_function("strftime_now", |format: String| -> std::result::Result<String, minijinja::Error> {
            use std::fmt::Write as _;
            let mut out = String::new();
            write!(out, "{}", chrono::Local::now().format(&format)).map_err(|_| {
                minijinja::Error::new(
                    ErrorKind::InvalidOperation,
                    format!("strftime_now: the format {format:?} is not valid"),
                )
            })?;
            Ok(out)
        });
        // Lists a template can add to, where it keeps them in a namespace ([`GrowingList`]).
        env.add_function("namespace", growing_namespace);
        env.add_filter("tojson", tojson);
        // DECISION: Jinja2's `iterable` test, as transformers renders templates: true where Python's
        // `iter(value)` succeeds, so false for none, booleans and numbers, and true for an undefined value (which
        // iterates as empty). minijinja's own says true for none, and then a guard written for Jinja2, `tools is
        // iterable and tools | length > 0` (Granite 4's template, with tools none as here), went on to
        // `length` of none and failed the render.
        env.add_test("iterable", |value: Value| match value.kind() {
            ValueKind::None | ValueKind::Bool | ValueKind::Number => false,
            ValueKind::Undefined => true,
            _ => value.try_iter().is_ok(),
        });
        env.add_template_owned(TEMPLATE_NAME, generation_tags_as_blocks(source))
            .map_err(|e| unsupported(format!("the chat template does not compile: {e}")))?;
        Ok(ChatTemplate { env, source: source.to_string() })
    }

    /// The template text as given.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Renders a conversation.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] if rendering fails: the template called `raise_exception` (for example,
    /// because roles do not alternate), ran out of fuel, or used something unsupported.
    ///
    /// # Panics
    ///
    /// Never in practice: the template looked up was added by [`ChatTemplate::new`].
    pub fn render(&self, messages: &[Message], add_generation_prompt: bool, special: &SpecialTokens) -> Result<String> {
        self.render_with(messages, add_generation_prompt, special, &serde_json::Map::new())
    }

    /// [`ChatTemplate::render`] with more variables for the template to read, such as `enable_thinking` (Qwen3's
    /// template writes an empty reasoning block when it is false, so the model answers at once).
    ///
    /// llama.cpp's server takes them in a chat request as `chat_template_kwargs` (`{"enable_thinking": false}`).
    /// DECISION: a variable named as one of the
    /// template's own inputs (`messages`, `add_generation_prompt`, `tools`, the special tokens) does not replace
    /// it: those are the request's, given in their own fields.
    ///
    /// # Errors
    ///
    /// As [`ChatTemplate::render`].
    ///
    /// # Panics
    ///
    /// Never in practice: the template looked up was added by [`ChatTemplate::new`].
    pub fn render_with(
        &self,
        messages: &[Message],
        add_generation_prompt: bool,
        special: &SpecialTokens,
        variables: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<String> {
        self.render_context(Value::from(Serde(messages)), add_generation_prompt, special, variables)
    }

    /// Renders messages given as JSON (an API's `messages`: tool calls, tool results and other members as they
    /// are) with the request's `tools`, as [`ChatTemplate::render_with`] does a conversation's.
    ///
    /// The request's tools (OpenAI function objects) are given to the template as the variable `tools`, unchanged.
    ///
    /// The variables are set as llama.cpp's chat layer sets them, which is not quite as transformers does:
    /// `tools` is defined only when there are tools, `add_generation_prompt` only when it is true, and there is
    /// no `documents`. A template that says "true unless it is defined" therefore writes its generation prompt
    /// either way, and llama.cpp reads an empty generation prompt from it.
    ///
    /// # Errors
    ///
    /// As [`ChatTemplate::render`].
    pub fn render_json(
        &self,
        messages: &serde_json::Value,
        tools: Option<&serde_json::Value>,
        add_generation_prompt: bool,
        special: &SpecialTokens,
        variables: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<String> {
        let mut context: BTreeMap<&str, Value> = BTreeMap::new();
        for (name, value) in variables.iter().filter(|(name, _)| !TEMPLATE_INPUTS.contains(&name.as_str())) {
            context.insert(name.as_str(), Value::from(Serde(value)));
        }
        context.insert("messages", Value::from(Serde(messages)));
        if add_generation_prompt {
            context.insert("add_generation_prompt", Value::from(true));
        }
        if let Some(tools) = tools.filter(|tools| !tools.is_null()) {
            context.insert("tools", Value::from(Serde(tools)));
        }
        insert_special(special, &mut context);
        self.render_values(context)
    }

    fn render_context(
        &self,
        messages: Value,
        add_generation_prompt: bool,
        special: &SpecialTokens,
        variables: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<String> {
        let mut context: BTreeMap<&str, Value> = BTreeMap::new();
        for (name, value) in variables.iter().filter(|(name, _)| !TEMPLATE_INPUTS.contains(&name.as_str())) {
            context.insert(name.as_str(), Value::from(Serde(value)));
        }
        context.insert("messages", messages);
        context.insert("add_generation_prompt", Value::from(add_generation_prompt));
        context.insert("tools", Value::from(()));
        context.insert("documents", Value::from(()));
        insert_special(special, &mut context);
        self.render_values(context)
    }

    /// Renders with `context` as the template's variables, whatever they are.
    fn render_values(&self, context: BTreeMap<&str, Value>) -> Result<String> {
        let template = self.env.get_template(TEMPLATE_NAME).expect("added in new()");
        template.render(context).map_err(|e| unsupported(format!("the chat template failed: {e:#}")))
    }

    /// Picks the template from GGUF metadata: `tokenizer.chat_template` is the default, and where a file has none,
    /// its `tokenizer.chat_template.tool_use` is, as in llama.cpp.
    ///
    /// Returns `None` if the file has no template.
    ///
    /// # Errors
    ///
    /// As for [`ChatTemplate::new`].
    // UPSTREAM llama.cpp 7bcbc04fb common/chat.cpp 938-944.
    pub fn from_gguf_metadata(metadata: &Metadata) -> Result<Option<Self>> {
        let named = |key: &str| metadata.get(key).and_then(|v| v.as_str()).filter(|source| !source.is_empty());
        match named("tokenizer.chat_template").or_else(|| named("tokenizer.chat_template.tool_use")) {
            Some(source) => Ok(Some(ChatTemplate::new(source)?)),
            None => Ok(None),
        }
    }

    /// The template a GGUF file names for requests with tools, `tokenizer.chat_template.tool_use`, where it has
    /// one (Hermes and Command R files do): llama.cpp renders a request that has tools with it, and passes over
    /// one that does not parse ("failed to parse tool use chat template (ignoring it)"), as this does.
    // UPSTREAM llama.cpp 7bcbc04fb common/chat.cpp 1501-1503.
    pub fn tool_use_from_gguf_metadata(metadata: &Metadata) -> Option<Self> {
        let source = metadata.get("tokenizer.chat_template.tool_use").and_then(|v| v.as_str())?;
        ChatTemplate::new(source).ok().filter(|_| !source.is_empty())
    }
}

fn unsupported(detail: String) -> Error {
    Error::Unsupported { path: Default::default(), detail }
}

/// Turns `{% generation %}` and `{% endgeneration %}` into `{% if true %}` and `{% endif %}`, with the same
/// whitespace control.
///
/// transformers' AssistantTracker extension defines these tags to mark the assistant's text for training masks;
/// when rendering for inference a block outputs its contents unchanged. minijinja does not know the tags, so
/// without this such templates would not compile. They stay block tags rather than being removed, so that
/// `trim_blocks` and `lstrip_blocks` and a neighbour's `{%-` see the same tags as in Jinja2: K2-Horizon's
/// `'<|ifm|im_start|>' + message.role }}`, a line break, `{% generation %}`, a line break, `{%- if` keeps the
/// first line break in transformers (its prompt ends `<|ifm|im_start|>assistant`, a line break, `<ifm|think>`), and
/// lost it when the tag was removed, since `{%-` then trimmed back to the role.
fn generation_tags_as_blocks(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(start) = rest.find("{%") {
        let Some(end) = rest[start..].find("%}").map(|e| start + e + 2) else { break };
        let tag = &rest[start..end];
        let word =
            tag.trim_start_matches("{%").trim_end_matches("%}").trim_matches(|c: char| c == '-' || c.is_whitespace());
        out.push_str(&rest[..start]);
        let block = match word {
            "generation" => Some("if true"),
            "endgeneration" => Some("endif"),
            _ => None,
        };
        match block {
            Some(block) => {
                let open = if tag.starts_with("{%-") { "{%-" } else { "{%" };
                let close = if tag.ends_with("-%}") { "-%}" } else { "%}" };
                out.push_str(&format!("{open} {block} {close}"));
            }
            None => out.push_str(tag),
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}

/// The `tojson` filter: Python's `json.dumps(x, ensure_ascii=False, indent=None, separators=None,
/// sort_keys=False)`, as transformers gives templates. With no indent the separators are `", "` and `": "`; with
/// an indent they are `","` and `": "`, and nested values go on their own indented lines.
fn tojson(value: Value, kwargs: Kwargs) -> std::result::Result<Value, minijinja::Error> {
    let ensure_ascii: bool = kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
    let indent: Option<usize> = kwargs.get::<Option<usize>>("indent")?;
    // A template's indent is a few spaces; a huge one would make the text take all memory.
    if indent.is_some_and(|width| width > MAX_JSON_INDENT) {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("tojson: an indent above {MAX_JSON_INDENT}"),
        ));
    }
    let sort_keys: bool = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let separators: Option<Vec<String>> = kwargs.get("separators")?;
    kwargs.assert_all_used()?;
    let (item_sep, key_sep) = match separators.as_deref() {
        Some([item, key]) => (item.clone(), key.clone()),
        Some(_) => return Err(minijinja::Error::new(ErrorKind::InvalidOperation, "separators must be a pair")),
        None if indent.is_some() => (",".to_string(), ": ".to_string()),
        None => (", ".to_string(), ": ".to_string()),
    };
    let style = JsonStyle { ensure_ascii, indent, sort_keys, item_sep, key_sep };
    let mut out = String::new();
    write_json(&mut out, &value, &style, 0)?;
    // The result is already JSON text; mark it safe so it is not HTML-escaped (there is no
    // auto-escaping here anyway, but this matches transformers' "no HTML escaping").
    Ok(Value::from_safe_string(out))
}

/// A float as Python's `json.dumps` writes it (`float.__repr__`): the shortest digits that read back as
/// the same value, in positional form when the decimal exponent is from -4 to 15 (`2.0`, `0.0001`) and
/// in exponent form otherwise (`1e+16`, `1.5e-05`); `Infinity`, `-Infinity` and `NaN` for the rest.
fn python_float(f: f64) -> String {
    if f.is_nan() {
        return "NaN".to_string();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    // Rust's `{:e}` gives the same shortest digits: "-1.5e-7" is sign, digits "15", exponent -7.
    let scientific = format!("{f:e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let (sign, mantissa) = mantissa.strip_prefix('-').map_or(("", mantissa), |m| ("-", m));
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    if (-4..16).contains(&exponent) {
        let point = exponent + 1;
        let body = if point <= 0 {
            format!("0.{}{digits}", "0".repeat(point.unsigned_abs() as usize))
        } else if point as usize >= digits.len() {
            format!("{digits}{}.0", "0".repeat(point as usize - digits.len()))
        } else {
            format!("{}.{}", &digits[..point as usize], &digits[point as usize..])
        };
        format!("{sign}{body}")
    } else {
        let rest = if digits.len() > 1 { format!(".{}", &digits[1..]) } else { String::new() };
        let e_sign = if exponent < 0 { '-' } else { '+' };
        format!("{sign}{}{rest}e{e_sign}{:02}", &digits[..1], exponent.unsigned_abs())
    }
}

struct JsonStyle {
    ensure_ascii: bool,
    indent: Option<usize>,
    sort_keys: bool,
    item_sep: String,
    key_sep: String,
}

fn write_json(
    out: &mut String,
    value: &Value,
    style: &JsonStyle,
    depth: usize,
) -> std::result::Result<(), minijinja::Error> {
    // A value a template built can nest without end (a list that holds itself); Python's json.dumps stops such a
    // value with an error too.
    if depth > MAX_JSON_DEPTH {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("tojson: the value is nested more than {MAX_JSON_DEPTH} levels deep"),
        ));
    }
    let newline = |out: &mut String, depth: usize| {
        if let Some(width) = style.indent {
            out.push('\n');
            out.push_str(&" ".repeat(width * depth));
        }
    };
    match value.kind() {
        ValueKind::Undefined | ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if value.is_true() { "true" } else { "false" }),
        ValueKind::Number => {
            // An int as its digits; a float as Python's repr, so a whole float keeps its point (2.0).
            // `as_i64` would also accept 2.0, so the kind of number is asked first.
            if value.is_integer() {
                let _ = write!(out, "{value}");
            } else {
                out.push_str(&python_float(f64::try_from(value.clone())?));
            }
        }
        ValueKind::String => write_json_string(out, value.as_str().unwrap_or_default(), style.ensure_ascii),
        ValueKind::Seq | ValueKind::Iterable => {
            let items: Vec<Value> = value.try_iter()?.collect();
            if items.is_empty() {
                out.push_str("[]");
                return Ok(());
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(&style.item_sep);
                }
                newline(out, depth + 1);
                write_json(out, item, style, depth + 1)?;
            }
            newline(out, depth);
            out.push(']');
        }
        ValueKind::Map => {
            let mut keys: Vec<Value> = value.try_iter()?.collect();
            if style.sort_keys {
                keys.sort_by_key(|k| k.to_string());
            }
            if keys.is_empty() {
                out.push_str("{}");
                return Ok(());
            }
            out.push('{');
            for (i, key) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(&style.item_sep);
                }
                newline(out, depth + 1);
                write_json_string(out, &key.to_string(), style.ensure_ascii);
                out.push_str(&style.key_sep);
                write_json(out, &value.get_item(key)?, style, depth + 1)?;
            }
            newline(out, depth);
            out.push('}');
        }
        _ => write_json_string(out, &value.to_string(), style.ensure_ascii),
    }
    Ok(())
}

/// A JSON string literal, escaped as Python's json module does.
fn write_json_string(out: &mut String, text: &str, ensure_ascii: bool) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if ensure_ascii && !c.is_ascii() => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A request's variables reach the template; the template's own inputs are not replaced by them.
    #[test]
    fn more_variables_reach_the_template() {
        let template = ChatTemplate::new(
            "{% if enable_thinking is defined and not enable_thinking %}<no-think>{% endif %}{{ messages | length }}{% if level is defined %}{{ level.n }}{% endif %}",
        )
        .unwrap();
        let messages = [Message::new("user", "hi")];
        let special = SpecialTokens::default();
        let variables = |json: &str| serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(json).unwrap();
        assert_eq!(template.render(&messages, true, &special).unwrap(), "1");
        let off = template.render_with(
            &messages,
            true,
            &special,
            &variables(r#"{"enable_thinking": false, "level": {"n": 7}}"#),
        );
        assert_eq!(off.unwrap(), "<no-think>17");
        let on =
            template.render_with(&messages, true, &special, &variables(r#"{"enable_thinking": true, "messages": []}"#));
        assert_eq!(on.unwrap(), "1");
    }

    /// A reply's reasoning and answer come apart wherever its pieces are cut, the markers left out; text that
    /// only looks like the start of a marker is kept.
    #[test]
    fn a_reply_is_split_into_reasoning_and_answer_as_it_comes() {
        let harmony = "<|channel|>analysis<|message|>Think.<|end|><|start|>assistant<|channel|>final<|message|>Paris.";
        for (prompt, reply, reasoning, answer) in [
            ("", harmony, "Think.", "Paris."),
            ("", "<think>\nhm\n</think>\n\nRome.", "\nhm\n", "\n\nRome."),
            ("", "<ifm|think>a</ifm|think>b", "a", "b"),
            ("", "a < b <thin x", "", "a < b <thin x"),
            ("", "<think>cut short", "cut short", ""),
            // K2-Horizon: the prompt opened the block, so the reply starts inside it.
            ("<|ifm|im_start|>assistant\n<ifm|think>\n", "Hm.</ifm|think>Paris.", "Hm.", "Paris."),
        ] {
            for cut in 0..=reply.len() {
                if !reply.is_char_boundary(cut) {
                    continue;
                }
                let mut parts = ReplyParts::after(prompt);
                let mut runs = parts.push(&reply[..cut]);
                runs.extend(parts.push(&reply[cut..]));
                runs.extend(parts.finish());
                let text =
                    |part: Part| runs.iter().filter(|(p, _)| *p == part).map(|(_, t)| t.as_str()).collect::<String>();
                assert_eq!(
                    (text(Part::Reasoning).as_str(), text(Part::Answer).as_str()),
                    (reasoning, answer),
                    "{reply:?} cut at {cut}"
                );
            }
        }
        // Runs of one part are joined within a push.
        assert_eq!(
            ReplyParts::default().push("<think>a<|end|>b</think>c"),
            [(Part::Reasoning, "ab".to_string()), (Part::Answer, "c".to_string())]
        );
    }

    /// A harmony reply is split into its final answer and its analysis; others are kept whole.
    #[test]
    fn a_harmony_reply_is_split() {
        let reply = "<|channel|>analysis<|message|>Think.<|end|><|start|>assistant<|channel|>final<|message|>Paris.";
        let m = Message::assistant_reply(reply);
        assert_eq!((m.content.as_str(), m.thinking.as_deref()), ("Paris.", Some("Think.")));
        let m = Message::assistant_reply("<think>\nhm\n</think>\n\nRome.");
        assert_eq!((m.content.as_str(), m.thinking), ("<think>\nhm\n</think>\n\nRome.", None));
        assert_eq!(harmony_parts("<|channel|>final<|message|>Yes.<|return|>"), Some(("", "Yes.")));
        // Stopped inside the analysis (the token limit): reasoning only, no answer.
        assert_eq!(harmony_parts("<|channel|>analysis<|message|>The user asks"), Some(("The user asks", "")));
        assert_eq!(harmony_parts("Plain text."), None);
        // K2-Horizon: the prompt opened the block, the reply closes it.
        let prompt = "<|ifm|im_start|>assistant\n<ifm|think>\n";
        let m = Message::assistant_reply_after(prompt, "Hm.\n</ifm|think>Paris.");
        assert_eq!((m.thinking.as_deref(), m.content.as_str()), (Some("Hm.\n"), "Paris."));
        let m = Message::assistant_reply_after(prompt, "Still thinking");
        assert_eq!((m.thinking.as_deref(), m.content.as_str()), (Some("Still thinking"), ""));
        let json = serde_json::to_value(&m).unwrap();
        assert_eq!(json["reasoning_content"], "Still thinking");
        assert_eq!(Message::assistant_reply_after("<think>\n", "a</think>b").content, "a</think>b");
    }

    const CHATML: &str = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";

    #[test]
    fn renders_chatml() {
        let template = ChatTemplate::new(CHATML).unwrap();
        let text = template
            .render(&[Message::new("system", "Be brief."), Message::new("user", "Hi")], true, &SpecialTokens::default())
            .unwrap();
        assert_eq!(
            text,
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    /// `iterable` as Jinja2's: none is not iterable, so a guard on it stops before `length`.
    #[test]
    fn iterable_is_jinja2s() {
        let template = ChatTemplate::new(
            "{{ tools is iterable }} {{ 3 is iterable }} {{ 'ab' is iterable }} {{ [1] is iterable }} \
             {{ nothing is iterable }}{% if tools is iterable and tools | length > 0 %}!{% endif %}",
        )
        .unwrap();
        let text = template.render(&[Message::new("user", "hi")], false, &SpecialTokens::default()).unwrap();
        assert_eq!(text, "False False True True True");
    }

    #[test]
    fn python_methods_bos_and_raise() {
        let template = ChatTemplate::new(
            "{{ bos_token }}{% for m in messages %}{% if m.role not in ['user','assistant'] %}{{ raise_exception('bad role') }}{% endif %}{{ m.content.strip() }}{% endfor %}",
        )
        .unwrap();
        let special = SpecialTokens { bos: Some("<s>".into()), ..SpecialTokens::default() };
        assert_eq!(template.render(&[Message::new("user", "  hi  ")], false, &special).unwrap(), "<s>hi");
        assert!(template.render(&[Message::new("tool", "x")], false, &special).is_err());
    }

    #[test]
    fn tojson_matches_python() {
        let template = ChatTemplate::new("{{ x | tojson }}|{{ x | tojson(indent=2) }}").unwrap();
        let mut env_ctx = BTreeMap::new();
        env_ctx.insert("x", Value::from(Serde(serde_json::json!({"a": [1, 2.5, "é"], "b": null}))));
        let out = template.env.get_template(TEMPLATE_NAME).unwrap().render(env_ctx).unwrap();
        assert_eq!(
            out,
            "{\"a\": [1, 2.5, \"é\"], \"b\": null}|{\n  \"a\": [\n    1,\n    2.5,\n    \"é\"\n  ],\n  \"b\": null\n}"
        );
    }

    /// Numbers as Python writes them (the expected text is Python 3's `json.dumps` of the same values): a
    /// whole float keeps its point, a large or small one takes the exponent form, and an int stays an int.
    #[test]
    fn tojson_writes_numbers_as_python_does() {
        let floats = [
            2.0,
            -2.0,
            0.0,
            -0.0,
            2.5,
            0.1,
            1e-4,
            1.5e-5,
            123_456_789_012_345.0,
            1e16,
            1.5e16,
            1e22,
            -3.25e-10,
            5e-324,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let mut items: Vec<Value> = floats.iter().map(|&f| Value::from(f)).collect();
        items.push(Value::from(12_345_678_901_234_567_890u64));
        let template = ChatTemplate::new("{{ x | tojson }}").unwrap();
        let render = |x: Value| {
            let mut ctx = BTreeMap::new();
            ctx.insert("x", x);
            template.env.get_template(TEMPLATE_NAME).unwrap().render(ctx).unwrap()
        };
        assert_eq!(
            render(Value::from(items)),
            "[2.0, -2.0, 0.0, -0.0, 2.5, 0.1, 0.0001, 1.5e-05, 123456789012345.0, 1e+16, 1.5e+16, 1e+22, \
             -3.25e-10, 5e-324, 1.7976931348623157e+308, Infinity, -Infinity, NaN, 12345678901234567890]"
        );
        // A literal in the template, as a user's report found it.
        let literal = ChatTemplate::new("{{ {'role': 'user', 'n': [1, 2.0]} | tojson }}").unwrap();
        let out = literal.env.get_template(TEMPLATE_NAME).unwrap().render(BTreeMap::<&str, Value>::new()).unwrap();
        assert_eq!(out, "{\"role\": \"user\", \"n\": [1, 2.0]}");
    }

    #[test]
    fn generation_tags_are_blocks() {
        assert_eq!(generation_tags_as_blocks("a{% generation %}b{% endgeneration %}c"), "a{% if true %}b{% endif %}c");
        assert_eq!(generation_tags_as_blocks("a {%- generation -%} b"), "a {%- if true -%} b");
        // K2-Horizon's layout: the line break before the tag survives a `{%-` after it, as in Jinja2.
        let template = ChatTemplate::new(
            "{%- for m in messages -%}{{ '<s>' + m.role }}\n        {% generation %}\n        {%- if true -%}{{ '<t>' + m.content }}{%- endif -%}{%- endgeneration -%}{%- endfor -%}",
        )
        .unwrap();
        let out = template.render(&[Message::new("assistant", "x")], false, &SpecialTokens::default()).unwrap();
        assert_eq!(out, "<s>assistant\n<t>x");
    }

    #[test]
    fn runaway_templates_run_out_of_fuel() {
        let template = ChatTemplate::new("{% for i in range(100000000) %}{% endfor %}").unwrap();
        assert!(template.render(&[], false, &SpecialTokens::default()).is_err());
    }
    /// A list kept in a namespace can be added to and taken from, as Jinja2's lists can: what Kimi K2's template
    /// does with the ids of a turn's tool calls.
    #[test]
    fn a_list_in_a_namespace_can_grow() {
        let source = "{%- set queue = namespace(ids=[], n=0) -%}\
            {%- for m in messages -%}{%- set _ = queue.ids.append(m.content) -%}{%- set queue.n = queue.n + 1 -%}{%- endfor -%}\
            {{ queue.ids | length }}:{{ queue.n }}:{{ queue.ids[-1] }}:{{ queue.ids.pop(0) }}:{{ queue.ids | join(',') }}\
            {%- set _ = queue.ids.extend(['x', 'y']) -%}{%- set _ = queue.ids.insert(0, 'w') -%}\
            :{{ queue.ids | join(',') }}:{% if queue.ids %}some{% endif %}";
        let template = ChatTemplate::new(source).unwrap();
        let messages = [Message::new("user", "a"), Message::new("assistant", "b"), Message::new("user", "c")];
        let rendered = template.render(&messages, false, &SpecialTokens::default()).unwrap();
        assert_eq!(rendered, "3:3:c:a:b,c:w,b,c,x,y:some");
        // A list in a plain variable is minijinja's own, which cannot change.
        let plain = ChatTemplate::new("{% set ids = [] %}{% set _ = ids.append(1) %}").unwrap();
        assert!(plain.render(&messages, false, &SpecialTokens::default()).is_err());
    }

    /// A turn that shows pictures gives the template its content as parts, an image part for each picture and
    /// then the text, which a template with a place for pictures (Qwen3.5's here, cut to the lines that matter)
    /// writes as each picture's place; a turn without pictures gives its text as before.
    #[test]
    fn a_turn_with_pictures_is_given_as_parts() {
        let source = "{%- for m in messages -%}<{{ m.role }}>\
            {%- if m.content is string -%}{{ m.content }}\
            {%- else -%}{%- for item in m.content -%}\
            {%- if item.type == 'image' -%}[picture]{%- elif 'text' in item -%}{{ item.text }}{%- endif -%}\
            {%- endfor -%}{%- endif -%}{%- endfor -%}";
        let template = ChatTemplate::new(source).unwrap();
        let mut shown = Message::new("user", "What is this?");
        shown.pictures = 2;
        let messages = [Message::new("system", "Be brief."), shown, Message::new("assistant", "A cat.")];
        let rendered = template.render(&messages, false, &SpecialTokens::default()).unwrap();
        assert_eq!(rendered, "<system>Be brief.<user>[picture][picture]What is this?<assistant>A cat.");
    }

    /// Where llama.cpp's template engine and Jinja2 differ, templates are rendered as Jinja2 renders them: `in`
    /// with an undefined operand is false, `in` between lists looks for the list as a member, and
    /// a string added to nothing is an error (llama.cpp reads the nothing as '').
    #[test]
    fn templates_have_jinja2s_meaning_where_llama_cpp_differs() {
        let render = |source: &str| {
            ChatTemplate::new(source).unwrap().render(&[Message::new("user", "a")], false, &SpecialTokens::default())
        };
        let membership = "{{ 'x' in messages[0].missing }}:{{ ['a'] in [['a'], 'b'] }}:{{ ['a'] in ['a', 'b'] }}";
        assert_eq!(render(membership).unwrap(), "False:True:False");
        assert!(render("{{ 'x' + messages[0].missing }}").is_err());
        assert!(render("{{ 'x' + none }}").is_err());
    }
}

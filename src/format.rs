//! # Reply formats: what a request asks of a model's reply
//!
//! For one request (its tools, its tool choice, its response format) and one chat template, a [`Format`]: the
//! grammar that holds the generation to the reply's form (when one is needed), the words that wake a lazy grammar,
//! the tokens to keep whole, the reasoning tags, and the reading of the reply that comes back. The form is the one
//! learned from the model's own template (the crate's private `wire` module).
//!
//! ```text
//!   the template --wire_of--> Wire { calls, layout }  -+
//!   request: tools, tool_choice, json_schema, reasoning -+-> Format { grammar, triggers, tokens, reading }
//!
//!   generated text --Format::parse--> reply::Message { reasoning, content, tool_calls }
//! ```
//!
//! Whether a reply's reasoning is taken out of its text is the request's choice ([`crate::request::ChatInputs::extract_reasoning`], a
//! server's `reasoning_format`): taken out, the reasoning block's text is the message's reasoning; left in, the
//! whole reply stays its content, tags included. A limit on how much a model may reason acts while tokens are
//! drawn, and is not this module's.

use serde_json::Value;

use super::reply::Message;

/// What a request says of using its tools.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ToolChoice {
    /// The model may call a tool or answer.
    #[default]
    Auto,
    /// The tools are shown to the model, and its reply is read as an answer alone.
    None,
    /// The model must call a tool.
    Required,
}

/// What of a request decides its reply format.
#[derive(Debug, Clone)]
pub(crate) struct Inputs<'a> {
    /// The request's `tools` (OpenAI function objects): an array, or null.
    pub tools: &'a Value,
    /// The request's tool choice.
    pub tool_choice: ToolChoice,
    /// Whether the model may make several calls in one reply; `None` for what the template can do.
    pub parallel_tool_calls: Option<bool>,
    /// The JSON schema the answer must fit (`response_format`), if any.
    pub json_schema: Option<&'a Value>,
    /// Whether the reasoning is given apart from the answer (`reasoning_format` other than `none`).
    pub extract_reasoning: bool,
    /// Whether the model may reason (the template's `enable_thinking`): some families' reply forms follow it.
    pub enable_thinking: bool,
}

impl Inputs<'_> {
    pub(crate) fn has_tools(&self) -> bool {
        self.tools.as_array().is_some_and(|tools| !tools.is_empty())
    }

    /// Whether the reply may hold tool calls: there are tools, and the choice is not `none`.
    pub(crate) fn calls_tools(&self) -> bool {
        self.has_tools() && self.tool_choice != ToolChoice::None
    }
}

/// What wakes a lazy grammar: one that holds the reply only from the text or token that starts a tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Trigger {
    /// This text, generated.
    Word(String),
    /// A match of this regular expression in the generated text.
    Pattern(String),
}

/// A reply format for one request.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Format {
    /// A name for the format, as errors give it.
    pub name: &'static str,
    /// The text the template adds after the last message for the model to continue: the start of what the
    /// parser reads, and of a grammar that is not lazy.
    pub generation_prompt: String,
    /// The grammar (GBNF) that holds the generation to the format; `None` where the reply is free.
    pub grammar: Option<String>,
    /// Whether the grammar waits for a trigger.
    pub grammar_lazy: bool,
    /// What wakes a lazy grammar.
    pub grammar_triggers: Vec<Trigger>,
    /// Tokens to give whole, never in pieces: the format's markers.
    pub preserved_tokens: Vec<String>,
    /// Whether the template has a reasoning block.
    pub supports_thinking: bool,
    /// The tag that opens the reasoning.
    pub thinking_start_tag: String,
    /// The tags that close it.
    pub thinking_end_tags: Vec<String>,
    /// Texts that end the generation, beside the model's own end tokens.
    pub additional_stops: Vec<String>,
    /// Whether the answer is an envelope of the generic tool form (the crate's private `generic` module), which is then
    /// taken apart into the answer or the calls it holds.
    pub generic_tools: bool,
    /// The reply's form as it was learned from the template (the crate's private `wire` module), with what the request
    /// asked for: the reply is read by it, and the grammar and the triggers were made from it.
    pub(crate) own: Own,
}

/// A learned form and what a request asked of the reply.
#[derive(Debug, Clone)]
pub(crate) struct Own {
    /// How the model writes a reply.
    pub wire: std::sync::Arc<crate::wire::Wire>,
    /// Whether the reply may hold calls.
    pub tools: bool,
    /// The names of the tools it may call, when the request restricted them.
    pub allowed: Option<Vec<String>>,
    /// Whether the reasoning is given apart from the answer.
    pub apart: bool,
    /// Whether the answer must be JSON.
    pub json: bool,
    /// The request's tools, by whose schemas a value written as plain text is a string or something else.
    pub schemas: Option<Value>,
}

impl Format {
    /// The format of a reply to `inputs` from a model that writes as `wire` says: the grammar and the triggers
    /// made from the learned steps, and the reply read by them. A request with tools to a model whose form of a
    /// call is not known gets an answer: no call could be read.
    ///
    /// # Errors
    ///
    /// As [`crate::wire::grammar::constraint`].
    pub(crate) fn of_wire(
        wire: std::sync::Arc<crate::wire::Wire>,
        generation_prompt: &str,
        inputs: &Inputs<'_>,
        allowed: Option<Vec<String>>,
        envelope: bool,
    ) -> Result<Format, String> {
        use crate::wire::grammar::{self, Choice, Wanted};
        let tools = inputs.calls_tools() && wire.calls.is_some();
        let no_tools = Value::Null;
        let inputs = &Inputs { tools: if tools { inputs.tools } else { &no_tools }, ..inputs.clone() };
        let choice = match inputs.tool_choice {
            ToolChoice::Auto => Choice::Auto,
            ToolChoice::Required => Choice::Required,
            ToolChoice::None => Choice::None,
        };
        let wanted = Wanted {
            tools: inputs.tools,
            choice,
            allowed: None,
            // A request that names the one function to call gets that call, and no second.
            parallel: inputs.parallel_tool_calls.unwrap_or(false)
                && !(inputs.tool_choice == ToolChoice::Required
                    && allowed.as_ref().is_some_and(|allowed| allowed.len() == 1)),
            json_schema: inputs.json_schema,
            thinking: inputs.enable_thinking,
        };
        let held = grammar::constraint(&wire, &wanted, generation_prompt)?;
        // The generic form's envelope is read by its own reader, which takes it as it comes: here it is an answer
        // like any other.
        let json = inputs.json_schema.is_some() && !envelope;
        let schemas = tools.then(|| inputs.tools.clone());
        // A reply is read with the tools the request offered: a call of a function not among them is refused, as one
        // outside an allowed list is, rather than passed on as if it had been offered.
        let offered = || -> Vec<String> {
            let tools = inputs.tools.as_array().map_or(&[][..], Vec::as_slice);
            tools.iter().filter_map(|tool| tool.pointer("/function/name")?.as_str().map(str::to_string)).collect()
        };
        let allowed = allowed.or_else(|| tools.then(offered));
        let own =
            Own { wire: std::sync::Arc::clone(&wire), tools, allowed, apart: inputs.extract_reasoning, json, schemas };
        let mut format = Format {
            name: "learned",
            generation_prompt: generation_prompt.to_string(),
            grammar: None,
            grammar_lazy: false,
            grammar_triggers: Vec::new(),
            preserved_tokens: Vec::new(),
            supports_thinking: false,
            thinking_start_tag: String::new(),
            thinking_end_tags: Vec::new(),
            additional_stops: Vec::new(),
            generic_tools: false,
            own,
        };
        if let Some(held) = held {
            format.grammar = Some(held.grammar);
            format.grammar_lazy = held.lazy;
            format.grammar_triggers = (held.triggers.into_iter())
                .map(|trigger| match trigger {
                    grammar::Trigger::Word(word) => Trigger::Word(word),
                    grammar::Trigger::Pattern(pattern) => Trigger::Pattern(pattern),
                })
                .collect();
        }
        // The reply is read by the form's marks whether a grammar holds it or not.
        format.preserved_tokens = grammar::preserved(&wire);
        if let Some(reasoning) = &wire.layout.reasoning {
            format.supports_thinking = true;
            format.thinking_start_tag.clone_from(&reasoning.open);
            format.thinking_end_tags = vec![reasoning.close.clone()];
        }
        Ok(format)
    }

    /// The reply read by the learned form.
    fn parse_own(&self, output: &[u8], partial: bool) -> Result<Message, String> {
        let own = &self.own;
        use crate::wire::{self, Asked};
        // A reply that may go on can stop inside a character: what is whole of it is read.
        let text = match std::str::from_utf8(output) {
            Ok(text) => text,
            Err(error) if partial => std::str::from_utf8(&output[..error.valid_up_to()]).unwrap_or_default(),
            Err(error) => return Err(format!("the reply is not text: {error}")),
        };
        let asked = Asked {
            tools: own.tools,
            allowed: own.allowed.as_deref(),
            apart: own.apart,
            json: own.json,
            schemas: own.schemas.as_ref(),
        };
        let reply = if partial {
            wire::read_reply_so_far(&own.wire, &asked, &self.generation_prompt, text)
        } else {
            wire::read_reply(&own.wire, &asked, &self.generation_prompt, text)
        }?;
        let named = reply.calls.into_iter().take_while(|call| call.named);
        let mut message = Message {
            content: reply.content,
            reasoning: reply.reasoning,
            tool_calls: named
                .map(|call| super::reply::ToolCall {
                    name: call.name,
                    arguments: call.text,
                    id: call.id.unwrap_or_default(),
                })
                .collect(),
        };
        if self.generic_tools {
            let envelope = super::generic::read(&message.content, partial)?;
            (message.content, message.tool_calls) = (envelope.content, envelope.tool_calls);
        }
        Ok(message)
    }

    /// Reads the generated text `output` into a message: the whole reply, or (`partial`) as far as it has got.
    ///
    /// # Errors
    ///
    /// A whole reply that is not in the form, or a call in it whose arguments are not JSON.
    pub fn parse(&self, output: &str, partial: bool) -> Result<Message, String> {
        self.parse_bytes(output.as_bytes(), partial)
    }

    /// [`Format::parse`] for generated text as bytes, which may end inside a character while it is generated.
    ///
    /// # Errors
    ///
    /// As [`Format::parse`].
    pub fn parse_bytes(&self, output: &[u8], partial: bool) -> Result<Message, String> {
        self.parse_own(output, partial)
    }
}

/// What a reply gained since it was last read: more reasoning, more answer, or more of a tool call.
// As llama.cpp's `common_chat_msg_diff`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Delta {
    /// More reasoning.
    pub reasoning: String,
    /// More of the answer.
    pub content: String,
    /// More of a tool call.
    pub tool_call: Option<ToolCallDelta>,
}

/// More of one tool call.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolCallDelta {
    /// The call's place among the reply's calls.
    pub index: usize,
    /// The call's id: given when the call first appears, and again if its name or id changes.
    pub id: String,
    /// The function's name, given with the id.
    pub name: String,
    /// More of the arguments' JSON text.
    pub arguments: String,
}

/// What `current` has after `last`; nothing when `current` is a beginning of `last` (a reply that ended on a stop
/// text, whose start had been given).
fn string_diff(last: &str, current: &str) -> Result<String, String> {
    match current.strip_prefix(last) {
        Some(more) => Ok(more.to_string()),
        None if last.starts_with(current) => Ok(String::new()),
        None => Err(format!("Invalid diff: '{last}' not found at start of '{current}'")),
    }
}

/// What `new` has that `previous` had not, as deltas to send on.
///
/// A delta is new content, new reasoning, or part of a tool call: its index, with its id and name when the call
/// first appears, then the pieces of its arguments as they come. This is how the OpenAI chat API streams a reply.
///
/// # Errors
///
/// A reply read anew that is no continuation of what was read before: fewer calls, another name, other text.
// As llama.cpp's `compute_diffs`.
pub fn deltas(previous: &Message, new: &Message) -> Result<Vec<Delta>, String> {
    let mut deltas = Vec::new();
    if previous.reasoning != new.reasoning {
        deltas.push(Delta { reasoning: string_diff(&previous.reasoning, &new.reasoning)?, ..Delta::default() });
    }
    if previous.content != new.content {
        deltas.push(Delta { content: string_diff(&previous.content, &new.content)?, ..Delta::default() });
    }
    if new.tool_calls.len() < previous.tool_calls.len() {
        return Err("Invalid diff: now finding less tool calls!".into());
    }
    // The call that was being written, then the calls that are new.
    if let Some(index) = previous.tool_calls.len().checked_sub(1) {
        let (was, now) = (&previous.tool_calls[index], &new.tool_calls[index]);
        // A name may grow while it is read; it may not become another.
        if was.name != now.name && !was.name.is_empty() && !now.name.is_empty() && !now.name.starts_with(&was.name) {
            return Err("Invalid diff: tool call mismatch!".into());
        }
        let arguments = string_diff(&was.arguments, &now.arguments)?;
        let renamed = was.id != now.id || was.name != now.name;
        if !arguments.is_empty() || renamed {
            let (id, name) = if renamed { (now.id.clone(), now.name.clone()) } else { Default::default() };
            deltas.push(Delta { tool_call: Some(ToolCallDelta { index, id, name, arguments }), ..Delta::default() });
        }
    }
    for (index, call) in new.tool_calls.iter().enumerate().skip(previous.tool_calls.len()) {
        let call =
            ToolCallDelta { index, id: call.id.clone(), name: call.name.clone(), arguments: call.arguments.clone() };
        deltas.push(Delta { tool_call: Some(call), ..Delta::default() });
    }
    Ok(deltas)
}

/// A reply being generated, read again with each piece.
// As llama.cpp's `common_chat_session`.
#[derive(Debug)]
pub struct ReplyStream<'f> {
    format: &'f Format,
    /// The generated text so far.
    text: Vec<u8>,
    /// The message as last read.
    message: Message,
}

impl<'f> ReplyStream<'f> {
    /// A reply in `format`, nothing generated yet.
    pub fn new(format: &'f Format) -> Self {
        ReplyStream { format, text: Vec::new(), message: Message::default() }
    }

    /// The message as last read.
    pub fn message(&self) -> &Message {
        &self.message
    }

    fn read(&mut self, chunk: &[u8], partial: bool) -> Result<Vec<Delta>, String> {
        self.text.extend_from_slice(chunk);
        let message = self.format.parse_bytes(&self.text, partial)?;
        // A reading that finds nothing yet leaves what was read before.
        if message == Message::default() {
            return Ok(Vec::new());
        }
        let found = deltas(&self.message, &message)?;
        self.message = message;
        Ok(found)
    }

    /// More generated text: what the reply gained.
    ///
    /// # Errors
    ///
    /// As [`Format::parse`] and [`deltas`].
    pub fn feed(&mut self, chunk: &[u8]) -> Result<Vec<Delta>, String> {
        self.read(chunk, true)
    }

    /// The last of the generated text: what the reply gained, now read as whole.
    ///
    /// A reply cut off inside a call (at the token limit) does not read as whole, where the stream has already
    /// passed the call on: it is then read as it was while streaming, the call's arguments the beginning they are.
    ///
    /// # Errors
    ///
    /// As [`Format::parse`] (a whole reply that is not in the format) and [`deltas`].
    pub fn finish(&mut self, chunk: &[u8]) -> Result<Vec<Delta>, String> {
        self.text.extend_from_slice(chunk);
        match self.read(&[], false) {
            Ok(found) => Ok(found),
            Err(_) if !self.message.tool_calls.is_empty() => self.read(&[], true),
            Err(why) => Err(why),
        }
    }
}

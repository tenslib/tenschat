//! # A chat request made ready: its prompt and its reply format
//!
//! What stands between an API's chat request and the generation: the messages put in the form the model's template
//! reads, the template rendered with what a server gives every template, and the reply format the request asks
//! of the model ([`super::format::Format`]).
//!
//! ```text
//!   messages, tools, tool_choice, response format --+
//!   the template, what it can take (Caps)          -+-> Prepared { prompt, format }
//!   the reply's form learned from it (Wire)        -+        |               |
//!                                                     tokens to run    reading, grammar, triggers, tokens to keep
//! ```
//!
//! What reaches the template, and how, follows the code that NOTICE.md credits.

// UPSTREAM llama.cpp f6d944f6d5d3 common/chat.cpp `common_chat_templates_apply_jinja`.

use serde_json::{Map, Value, json};

use super::adjust;
use super::caps::{self, Caps};
use super::format::{Format, Inputs, ToolChoice};
use super::{ChatTemplate, SpecialTokens};

/// The most forms a [`Reader`] keeps, one for each set of the template's variables that requests have given.
const MAX_FORMS: usize = 64;

/// What is read of a model's template once, for every request to it.
#[derive(Debug, Clone)]
pub struct Reader {
    /// What the template can take.
    pub caps: Caps,
    /// The forms learned from the template (the crate's private `wire` module), one for each set of the template's
    /// variables that requests have given: a template may write another form when asked to.
    wires: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<String, std::sync::Arc<crate::wire::Wire>>>>,
}

impl Reader {
    /// Reads `template`.
    pub fn of(template: &ChatTemplate, special: &SpecialTokens) -> Self {
        let _ = special;
        Reader { caps: Caps::detect(template), wires: std::sync::Arc::default() }
    }

    /// The form learned from `template` for a request with these template variables; learned once.
    ///
    /// Only the variables whose names the template's source holds can change what it writes, so only they tell
    /// two requests apart: a request's other variables do not make the form be learned again. At most
    /// [`MAX_FORMS`] forms are kept, and the lock is not held while one is learned, which renders the template
    /// many times.
    fn wire(
        &self,
        template: &ChatTemplate,
        special: &SpecialTokens,
        variables: &Map<String, Value>,
    ) -> std::sync::Arc<crate::wire::Wire> {
        let source = template.source();
        let read: Map<String, Value> = variables
            .iter()
            .filter(|(name, _)| source.contains(name.as_str()))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let key = Value::Object(read).to_string();
        let lock = || self.wires.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(wire) = lock().get(&key) {
            return std::sync::Arc::clone(wire);
        }
        let wire = std::sync::Arc::new(crate::wire::wire_of(template, special, variables));
        let mut wires = lock();
        if wires.len() >= MAX_FORMS {
            wires.clear();
        }
        std::sync::Arc::clone(wires.entry(key).or_insert(wire))
    }
}

/// A chat request, as far as its prompt and its reply format go.
#[derive(Debug, Clone)]
pub struct ChatInputs<'a> {
    /// The API's messages: an array of objects with `role` and `content`, and for an assistant `tool_calls`.
    pub messages: &'a Value,
    /// The API's `tools`: an array of function objects, or null.
    pub tools: &'a Value,
    /// The tool choice.
    pub tool_choice: ToolChoice,
    /// The names of the tools the model may call (the API's `tool_choice` naming a function, or its
    /// `allowed_tools`), every tool when `None`: the template shows every tool, and the grammar and the parser take
    /// calls of these only. A named function comes with [`ToolChoice::Required`].
    ///
    /// A named function is a required call restricted to that function; `allowed_tools` is its mode restricted to
    /// the names listed. Each name must match exactly one of the request's tools. The restriction is the
    /// grammar's and the parser's: every tool is still rendered into the prompt.
    pub allowed_tools: Option<&'a [String]>,
    /// Whether several calls may come in one reply; `None` for what the template can render.
    pub parallel_tool_calls: Option<bool>,
    /// The JSON schema the answer must fit, if any.
    pub json_schema: Option<&'a Value>,
    /// Whether the reasoning is given apart from the answer.
    pub extract_reasoning: bool,
    /// Whether the model may reason: the template's `enable_thinking`. `None` leaves the variable undefined, so
    /// that the template's own default holds, as with transformers (so a model whose template reasons only when
    /// asked, a small Qwen3.5 say, does not reason unless asked).
    ///
    /// DECISION: left undefined unless the request (`chat_template_kwargs.enable_thinking`, or a reasoning effort)
    /// or the program sets it, so that the template's default, which its publisher chose, applies, and a model
    /// answers the same in a program and behind a server.
    // llama.cpp's programs give `true` unless told otherwise, so such a model reasons there by default.
    pub enable_thinking: Option<bool>,
    /// More variables for the template (an API's `chat_template_kwargs`); they come after the others, so one of
    /// them can replace `enable_thinking` or the date.
    pub variables: &'a Map<String, Value>,
}

/// A chat request ready to generate from.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Prepared {
    /// The rendered prompt.
    pub prompt: String,
    /// The reply's format: its parser, and the grammar, triggers and tokens for the generation.
    pub format: Format,
}

/// Whether a model reasons before it answers when a request does not say, as far as its chat template shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Thinking {
    /// The template shows no reasoning: the model has none, or writes it unasked in a form of its own.
    NotShown,
    /// The model reasons, and the template has no switch for it.
    Always,
    /// The template has a switch (its variable `enable_thinking`), which is on or off when a request leaves it
    /// alone: the publisher's choice for this model.
    Switch {
        /// Whether the model reasons when the switch is left alone.
        on: bool,
    },
}

/// What `template` does about reasoning when a request does not say ([`Thinking`]): read from the prompts it
/// renders for one user message with `enable_thinking` left out, true and false.
pub fn thinking(template: &ChatTemplate, special: &SpecialTokens, reader: &Reader) -> Thinking {
    let messages = json!([{"role": "user", "content": "Hi"}]);
    let variables = Map::new();
    let rendered = |enable_thinking: Option<bool>| {
        let inputs = ChatInputs {
            messages: &messages,
            tools: &Value::Null,
            tool_choice: ToolChoice::Auto,
            allowed_tools: None,
            parallel_tool_calls: None,
            json_schema: None,
            extract_reasoning: true,
            enable_thinking,
            variables: &variables,
        };
        prepare(template, special, reader, &inputs).ok()
    };
    let (Some(left_alone), Some(on), Some(off)) = (rendered(None), rendered(Some(true)), rendered(Some(false))) else {
        return Thinking::NotShown;
    };
    if on.prompt != off.prompt {
        return Thinking::Switch { on: left_alone.prompt != off.prompt };
    }
    // No switch: the model reasons where the prompt itself opens the reasoning, or where its replies come in
    // gpt-oss's channels, the first of which is its analysis.
    let format = &left_alone.format;
    let opens =
        !format.thinking_start_tag.is_empty() && left_alone.prompt.trim_end().ends_with(&format.thinking_start_tag);
    if opens || template.source().contains("<|channel|>") { Thinking::Always } else { Thinking::NotShown }
}

/// The messages as the template reads them: a call's arguments as an object or as text, as it reads them.
fn messages_for(template: &ChatTemplate, caps: &Caps, messages: &Value) -> Result<Value, String> {
    let mut messages = messages.clone();
    let list = messages.as_array_mut().ok_or("messages is not an array")?;
    // "developer becomes system (except for templates with gpt-oss channels)"
    if !template.source().contains("<|channel|>") {
        for message in list.iter_mut() {
            if message["role"] == "developer" {
                message["role"] = json!("system");
            }
        }
    }
    // "for templates without a system role a leading system message is joined to the next message's content with
    // a newline, or dropped when it is the only message"
    if !caps.supports_system_role && list.first().is_some_and(|first| first["role"] == "system") {
        let system = list.remove(0);
        if let Some(next) = list.first_mut() {
            let text = |message: &Value| message["content"].as_str().unwrap_or_default().to_string();
            next["content"] = json!(format!("{}\n{}", text(&system), text(next)));
        }
    }
    // "an assistant message with tool_calls and no content gets content '' for templates that render tool calls"
    if caps.supports_tool_calls {
        for message in list.iter_mut() {
            if message.get("tool_calls").is_some() && message.get("content").is_none() {
                message["content"] = json!("");
            }
        }
    }
    if caps.supports_object_arguments {
        caps::arguments_as_objects(&mut messages)?;
    }
    // The families whose templates read an earlier turn's reasoning as `thinking`.
    let source = template.source();
    let harmony = source.contains("<|channel|>");
    if harmony || adjust::is_lfm2_family(source) {
        for message in messages.as_array_mut().into_iter().flatten() {
            if let Some(reasoning) = message.get("reasoning_content").filter(|r| r.is_string()).cloned() {
                message["thinking"] = reasoning;
                let calls = message.get("tool_calls").and_then(Value::as_array).is_some_and(|calls| !calls.is_empty());
                if harmony
                    && calls
                    && let Some(members) = message.as_object_mut()
                {
                    members.remove("content");
                }
            }
        }
    }
    Ok(messages)
}

/// Makes a chat request ready: its prompt, and the format of the reply it asks for.
///
/// - The template gets `enable_thinking` and the date (`date_string`, `datetime`), then the request's variables.
/// - The generation prompt is what the rendering with `add_generation_prompt` has after what the two renderings
///   share.
/// - `parallel_tool_calls` left open is what the template can render.
/// - A template with no form for tools gets the generic one (the crate's private `generic` module).
/// - The reply's form is the one learned from the template (the crate's private `wire` module).
/// - With a forced tool, the format is the one of a required call with that tool alone.
///
/// # Errors
///
/// Messages that are not an array of objects, a template that fails on the messages, tool-call arguments that are
/// not JSON, a forced tool that is not among the tools, a tool's parameters or a response format that is no usable
/// JSON schema, and a call that is required where the template has no call form a reply can be held to (or no
/// tool may be called).
pub fn prepare(
    template: &ChatTemplate,
    special: &SpecialTokens,
    reader: &Reader,
    inputs: &ChatInputs,
) -> Result<Prepared, String> {
    let caps = &reader.caps;
    // Every step below writes members of the messages, which a message that is not an object cannot take.
    let all_objects = inputs.messages.as_array().is_some_and(|list| list.iter().all(Value::is_object));
    if !all_objects {
        return Err("messages must be an array of objects".to_string());
    }
    // A template with no form for tools gets the generic one (the crate's private `generic` module): the tools as text in the
    // system message and the reply as an envelope, for a request that may call them; and whatever the request,
    // the calls and results of earlier turns as text, which is all such a template can render.
    let parallel = inputs.parallel_tool_calls.unwrap_or(caps.supports_parallel_tool_calls);
    let has_tools = inputs.tools.as_array().is_some_and(|tools| !tools.is_empty());
    // (TranslateGemma's own handler has no tools on purpose: the model only translates.)
    let generic = !caps.supports_tools && !caps.supports_tool_calls && !adjust::is_translate_gemma(template.source());
    let generic_tools = generic && has_tools && inputs.tool_choice != ToolChoice::None && inputs.json_schema.is_none();
    let mut given = std::borrow::Cow::Borrowed(inputs.messages);
    if generic {
        super::generic::calls_and_results_as_text(given.to_mut(), parallel);
    }
    if generic_tools {
        super::generic::add_instructions(given.to_mut(), inputs.tools);
    }
    // A template that renders calls in its own form but never shows the tools: the model is told of them in the
    // system message, and the form and its grammar stay the template's; also beside a response format, as llama.cpp
    // does.
    let unseen = !caps.supports_tools && caps.supports_tool_calls;
    if unseen && has_tools && inputs.tool_choice != ToolChoice::None {
        super::generic::add_tool_list(given.to_mut(), inputs.tools);
    }
    let mut messages = messages_for(template, caps, &given)?;
    // Gemma 4's templates are rendered with the messages as they are: llama.cpp stopped rewriting their tool
    // results in 93cf736a8 ("remove old gemma4 workarounds").
    if adjust::is_ministral3(template.source()) {
        adjust::ministral3_messages(&mut messages);
    }
    // TranslateGemma's model translates, and nothing else: it gets no tools, and its reply is the answer.
    let translates = adjust::is_translate_gemma(template.source());
    if translates {
        adjust::translate_gemma_messages(&mut messages, inputs.variables);
    }
    // K2 Horizon's template requires a thinking field on every assistant message.
    // UPSTREAM llama.cpp 7bcbc04fb common/parsers/k2-horizon.cpp 12-18.
    if adjust::is_k2_horizon(template.source()) {
        for message in messages.as_array_mut().into_iter().flatten() {
            if message["role"] == "assistant" && message.get("reasoning_content").is_none() {
                message["reasoning_content"] = json!("");
            }
        }
    }
    let now = chrono::Local::now();
    let mut variables = Map::new();
    if let Some(enable_thinking) = inputs.enable_thinking {
        variables.insert("enable_thinking".into(), enable_thinking.into());
    }
    variables.insert("datetime".into(), now.format("%b %d %Y").to_string().into());
    variables.insert("date_string".into(), now.format("%d %b %Y").to_string().into());
    for (name, value) in inputs.variables {
        variables.insert(name.clone(), value.clone());
    }
    // DeepSeek V3.2 and later: its handler changes what the template gets, and may find the tools elsewhere.
    let family_tools = if adjust::is_deepseek_v3_2(template.source()) {
        let source = template.source();
        adjust::deepseek_before_render(source, &mut messages, &mut variables, inputs.tools, inputs.json_schema)
    } else {
        None
    };
    // llama.cpp gives a `reasoning_effort` to the template under the name `reasoning_strength` too.
    // UPSTREAM llama.cpp 7bcbc04fb common/chat.cpp 1113-1116, common/jinja/caps.cpp `caps_apply_reasoning_effort`.
    if let Some(effort) =
        variables.get("reasoning_effort").filter(|effort| effort.as_str().is_some_and(|e| !e.is_empty()))
    {
        variables.insert("reasoning_strength".into(), effort.clone());
    }
    // The generic form has told the model of the tools already: the template, which has no place for them, gets
    // none.
    let tools = (has_tools && !generic_tools).then_some(inputs.tools);
    let render = |add_generation_prompt: bool| {
        // The failure's own words: the caller says what kind of failure it is (an unsupported template, here), so
        // a message already saying so would say it twice.
        template.render_json(&messages, tools, add_generation_prompt, special, &variables).map_err(|e| match e {
            crate::error::Error::Unsupported { detail, .. } => detail,
            other => other.to_string(),
        })
    };
    let (mut prompt, without) = (render(true)?, render(false)?);
    let shared = prompt.bytes().zip(without.bytes()).take_while(|(a, b)| a == b).count();
    let shared = (0..=shared).rev().find(|&at| prompt.is_char_boundary(at)).unwrap_or(0);
    let mut generation_prompt = prompt[shared..].to_string();
    let source = template.source();
    // Gemma 4's template may leave the model's turn unopened.
    if adjust::is_gemma4(source) && prompt.ends_with("<turn|>\n") {
        generation_prompt = "<|turn>model\n".into();
        prompt.push_str(&generation_prompt);
    }
    let restricted = match inputs.allowed_tools {
        Some(allowed) => Some(allowed_only(inputs.tools, allowed)?),
        None => None,
    };
    let tools = restricted.as_ref().or(family_tools.as_ref()).unwrap_or(inputs.tools);
    let tool_choice = inputs.tool_choice;
    // A required call needs a tool that may be called: an empty list of allowed tools, or tools without a name,
    // would leave nothing to hold the reply to.
    let callable = tools.as_array().into_iter().flatten().any(|tool| tool["function"]["name"].is_string());
    if has_tools && tool_choice == ToolChoice::Required && !callable {
        return Err("tool_choice required: no tool may be called".to_string());
    }
    // The generic form's reply is its envelope, as a response format: a call of one of the tools, or an answer.
    let envelope = generic_tools.then(|| super::generic::schema(tools, parallel, tool_choice == ToolChoice::Required));
    let format_inputs = Inputs {
        tools: if generic_tools || translates { &Value::Null } else { tools },
        tool_choice: if generic_tools { ToolChoice::Auto } else { tool_choice },
        parallel_tool_calls: Some(parallel),
        json_schema: envelope.as_ref().or(inputs.json_schema),
        extract_reasoning: inputs.extract_reasoning,
        // The request's word first (a server may have it from elsewhere than the variable: llama.cpp's turns
        // thinking off for a reasoning_effort of none and leaves the variable as it was written), then the
        // variable's; left to the template, a family's form is the one of thinking on.
        enable_thinking: (inputs.enable_thinking)
            .or_else(|| inputs.variables.get("enable_thinking").and_then(Value::as_bool))
            .unwrap_or(true),
    };
    // The form learned from the template.
    let wire = reader.wire(template, special, inputs.variables);
    let allowed = inputs.allowed_tools.map(<[String]>::to_vec);
    let mut format = Format::of_wire(wire, &generation_prompt, &format_inputs, allowed, generic_tools)?;
    format.generic_tools = generic_tools;
    // A required call that cannot be held to is refused, not left to the model: a template whose call form is not
    // known (or a model that only translates) cannot be made to call.
    if has_tools && tool_choice == ToolChoice::Required && !generic_tools && !format.own.tools {
        return Err("tool_choice required: this model's chat template has no tool-call form that a reply can be \
                    held to"
            .to_string());
    }
    Ok(Prepared { prompt, format })
}

/// `tools` with every function that is not in `allowed` taken out of the grammar and the parser but kept in its
/// place, so that the others keep their numbers (the `tool-N` rules).
///
/// DECISION: an entry that is taken out becomes one without a `function`, which every handler steps over. Every
/// family's handler is restricted, as a named tool asks.
///
/// # Errors
///
/// "tool_choice function name must match exactly one supplied tool".
// llama.cpp's `common_chat_foreach_tool` keeps the indices too ("Keep the original tool indices when restricting
// the parser's tool set") and steps over an entry without a `function` as its `foreach_function` does; it restricts
// only in the builders that call `common_chat_foreach_tool` (the generic JSON and tagged forms).
fn allowed_only(tools: &Value, allowed: &[String]) -> Result<Value, String> {
    let all = tools.as_array().map(Vec::as_slice).unwrap_or_default();
    let name = |tool: &Value| tool["function"]["name"].as_str().map(str::to_string);
    for wanted in allowed {
        let matching = all.iter().filter(|tool| name(tool).as_deref() == Some(wanted.as_str())).count();
        if wanted.is_empty() || matching != 1 {
            return Err(format!("tool_choice function name must match exactly one supplied tool: {wanted}"));
        }
    }
    Ok(Value::Array(
        all.iter()
            .map(|tool| match name(tool) {
                Some(n) if allowed.contains(&n) => tool.clone(),
                _ => json!({"type": "not-allowed"}),
            })
            .collect(),
    ))
}

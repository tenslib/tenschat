//! # The generic tool form: tool calls for a model whose chat template has none
//!
//! A chat template that neither shows a request's tools to its model nor renders tool calls leaves a server two
//! ways: to answer as if no tools were given (what llama.cpp's server does today, and what transformers does), or
//! to refuse. Neither helps a program that needs the call. Until early 2026 llama.cpp had a third, its "generic"
//! format, which this module follows:
//!
//! ```text
//!   the tools        --> text added to the system message: an instruction, and the tools as JSON
//!   the reply        --> held to a JSON envelope:  {"tool_call": {"name": N, "arguments": {...}}}
//!                                              or  {"response": "the answer"}
//!   earlier calls    --> the assistant's message, with the envelope it wrote after its content
//!   a tool's result  --> a user message: {"tool_response": {"tool": N, "content": ..., "tool_call_id": ...}}
//! ```
//!
//! The choices this module makes:
//!
//! 1. It applies when the template neither shows tools nor renders calls, the request has tools that may be
//!    called, and there is no response format (one given with tools wins, and no calls are read). The template is
//!    then given no tools.
//! 2. The system message gets the instruction ([`INSTRUCTION`]), a blank line, and "You can call any of the
//!    following tools to satisfy the user's requests: " with the request's tools as JSON indented by 2: after a
//!    blank line when there is a system message, as a new first message when there is none.
//! 3. The reply is held to the envelope's schema as a response format is, so the grammar and the reading are those
//!    every template has: reasoning may come first, and a code fence around the JSON is dropped. `response` gives
//!    the content, `tool_call` or `tool_calls` the calls.
//! 4. Earlier calls are written as the request asks for one now: `{"tool_calls": [{"name", "arguments", "id"}]}`
//!    when several may come at once or the message has several, `{"tool_call": {"name", "arguments"}}` otherwise,
//!    after the message's content. A tool's result becomes a user message, with the called function's name found
//!    by the call's id. This is done whenever the template cannot render them, with or without tools in the
//!    request.
//! 5. For a template that renders calls but never shows the tools, only the second sentence and the tools are
//!    added to the system message, and the template's own call form and grammar stay.
//!
//! [`read`] takes the envelope apart, also while it is still being written.

// UPSTREAM llama.cpp 34df42f7b (2026-03-06, the last commit with it) common/chat.cpp 856-947
// (`common_chat_params_init_generic`: the envelope's schema and the instruction) and 2967-3020
// (`move_tool_calls_to_content`, `use_generic_schema`); and llama.cpp c15395f73^ (2026-01-16)
// vendor/minja/chat-template.hpp 404-478 (the "polyfills" that wrote the tools into the system message and
// tool calls and results into the messages of a template that could not take them).

use serde_json::{Map, Value, json};

use super::reply::{ToolCall, tool_parameters};

/// What the system message says of the envelope (llama.cpp's own words).
pub const INSTRUCTION: &str = "Respond in JSON format, either with `tool_call` (a request to call tools) or with `response` reply to the user's request";

/// What the system message says of the tools: minja's words, and the tools as indented JSON.
fn tools_text(tools: &Value) -> String {
    let listed = serde_json::to_string_pretty(tools).unwrap_or_default();
    format!("You can call any of the following tools to satisfy the user's requests: {listed}")
}

/// A function's call as the envelope has it: its name, and arguments that fit its parameters.
fn call_schema(function: &Value, with_id: bool) -> Value {
    let mut schema = json!({
        "type": "object",
        "properties": {
            "name": {"type": "string", "const": function["name"]},
            "arguments": tool_parameters(function),
        },
        "required": ["name", "arguments"],
    });
    if let Some(description) = function.get("description") {
        schema["description"] = description.clone();
    }
    if with_id {
        schema["properties"]["id"] = json!({"type": "string", "minLength": 4});
        schema["required"] = json!(["name", "arguments", "id"]);
    }
    schema
}

/// The schema of the envelope for `tools`: a call (several, each with an id of its own, where `parallel`), or
/// unless a call is `required` the answer as a string.
pub fn schema(tools: &Value, parallel: bool, required: bool) -> Value {
    let functions = tools.as_array().into_iter().flatten().filter_map(|tool| tool.get("function"));
    let mut calls: Vec<Value> = functions.map(|function| call_schema(function, parallel)).collect();
    let one_of_them = if calls.len() == 1 { calls.remove(0) } else { json!({"anyOf": calls}) };
    let tool_call = if parallel {
        json!({
            "type": "object",
            "properties": {"tool_calls": {"type": "array", "items": one_of_them, "minItems": 1}},
            "required": ["tool_calls"],
        })
    } else {
        json!({"type": "object", "properties": {"tool_call": one_of_them}, "required": ["tool_call"]})
    };
    if required {
        return tool_call;
    }
    let response = json!({"type": "object", "properties": {"response": {"type": "string"}}, "required": ["response"]});
    json!({"anyOf": [tool_call, response]})
}

/// Adds the instruction and the tools to the conversation's system message, after what it says already; a
/// conversation without one gets one.
pub fn add_instructions(messages: &mut Value, tools: &Value) {
    add_to_system(messages, &format!("{INSTRUCTION}\n\n{}", tools_text(tools)));
}

/// Adds the tools alone to the conversation's system message: for a template that renders tool calls in a form
/// of its own but never shows its model the tools (choice 5 of the module's header).
pub fn add_tool_list(messages: &mut Value, tools: &Value) {
    add_to_system(messages, &tools_text(tools));
}

/// Adds `text` to the system message that starts the conversation, after a blank line; a conversation without one
/// gets one (minja's `add_system`).
fn add_to_system(messages: &mut Value, text: &str) {
    let Some(list) = messages.as_array_mut() else { return };
    match list.first_mut().filter(|first| first["role"] == "system") {
        Some(system) => {
            let existing = system["content"].as_str().unwrap_or_default().to_string();
            system["content"] = json!(format!("{existing}\n\n{text}"));
        }
        None => list.insert(0, json!({"role": "system", "content": text})),
    }
}

/// Writes what a template without tool calls cannot render as text it can: an assistant's calls as the envelope
/// it wrote them in (several where `parallel` or where the message has several), after the message's content,
/// and a tool's result as a user message that names the function called.
pub fn calls_and_results_as_text(messages: &mut Value, parallel: bool) {
    // The function each call named, by the call's id.
    let mut called: Vec<(Value, Value)> = Vec::new();
    for message in messages.as_array_mut().into_iter().flatten() {
        if let Some(calls) = message.get("tool_calls").and_then(Value::as_array).filter(|calls| !calls.is_empty()) {
            let written: Vec<Value> = (calls.iter())
                .map(|call| {
                    let function = &call["function"];
                    if let Some(id) = call.get("id").filter(|id| !id.is_null()) {
                        called.push((id.clone(), function["name"].clone()));
                    }
                    // The arguments as JSON, where the client gave them as JSON text.
                    let arguments = match &function["arguments"] {
                        Value::String(text) => serde_json::from_str(text).unwrap_or_else(|_| json!(text)),
                        other => other.clone(),
                    };
                    let mut written = Map::new();
                    written.insert("name".into(), function["name"].clone());
                    written.insert("arguments".into(), arguments);
                    if let Some(id) = call.get("id").filter(|id| !id.is_null() && (parallel || calls.len() > 1)) {
                        written.insert("id".into(), id.clone());
                    }
                    Value::Object(written)
                })
                .collect();
            let envelope = match (parallel || written.len() > 1, written.first()) {
                (false, Some(one)) => json!({"tool_call": one}),
                _ => json!({"tool_calls": written}),
            };
            let said = message["content"].as_str().unwrap_or_default();
            message["content"] =
                json!(format!("{said}{}", serde_json::to_string_pretty(&envelope).unwrap_or_default()));
            if let Some(members) = message.as_object_mut() {
                members.remove("tool_calls");
            }
        }
        if message["role"] == "tool" {
            let mut response = Map::new();
            let id = message.get("tool_call_id").filter(|id| !id.is_null());
            let by_id = id.and_then(|id| called.iter().find(|(of, _)| of == id)).map(|(_, name)| name);
            if let Some(name) = by_id.or_else(|| message.get("name")).filter(|name| !name.is_null()) {
                response.insert("tool".into(), name.clone());
            }
            response.insert("content".into(), message["content"].clone());
            if let Some(id) = id {
                response.insert("tool_call_id".into(), id.clone());
            }
            let text = serde_json::to_string_pretty(&json!({"tool_response": response})).unwrap_or_default();
            // Marked, to be joined with the results that follow it (below).
            *message = json!({"role": "user", "content": text, "tool_response": true});
        }
    }
    // Results that follow each other become one user message, a blank line between them: a template that requires
    // alternating roles, such as Gemma 2's, refuses two user messages in a row.
    let Some(list) = messages.as_array_mut() else { return };
    let mut joined: Vec<Value> = Vec::with_capacity(list.len());
    for mut message in list.drain(..) {
        let result = message.as_object_mut().and_then(|members| members.remove("tool_response")).is_some();
        match joined.last_mut().filter(|before| result && before["joins"] == true) {
            Some(before) => {
                let text = format!(
                    "{}\n\n{}",
                    before["content"].as_str().unwrap_or_default(),
                    message["content"].as_str().unwrap_or_default()
                );
                before["content"] = json!(text);
            }
            None => {
                if result {
                    message["joins"] = json!(true);
                }
                joined.push(message);
            }
        }
    }
    for message in &mut joined {
        if let Some(members) = message.as_object_mut() {
            members.remove("joins");
        }
    }
    *list = joined;
}

/// What an envelope holds: the answer, or the calls.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Envelope {
    /// The answer (`response`).
    pub content: String,
    /// The calls (`tool_call`, `tool_calls`), in the order they are written. One being written is there once its
    /// name is whole, with its arguments as far as they have come.
    pub tool_calls: Vec<ToolCall>,
}

/// A reader of JSON text that may stop anywhere.
struct Scan<'a> {
    text: &'a str,
    at: usize,
}

impl Scan<'_> {
    fn rest(&self) -> &str {
        &self.text[self.at..]
    }

    fn ended(&self) -> bool {
        self.at >= self.text.len()
    }

    fn space(&mut self) {
        self.at += self.rest().len() - self.rest().trim_start().len();
    }

    /// Takes `c` after any white space, if it is next.
    fn eat(&mut self, c: char) -> bool {
        self.space();
        let found = self.rest().starts_with(c);
        if found {
            self.at += c.len_utf8();
        }
        found
    }

    /// A JSON string after any white space: what it says so far, and whether its closing quote has come. A
    /// string cut inside an escape says what came before the escape.
    fn string(&mut self) -> Option<(String, bool)> {
        if !self.eat('"') {
            return None;
        }
        let mut said = String::new();
        let mut chars = self.rest().char_indices();
        while let Some((i, c)) = chars.next() {
            match c {
                '"' => {
                    self.at += i + 1;
                    return Some((said, true));
                }
                '\\' => {
                    let Some((_, escaped)) = chars.next() else { break };
                    match escaped {
                        'n' => said.push('\n'),
                        't' => said.push('\t'),
                        'r' => said.push('\r'),
                        'b' => said.push('\u{8}'),
                        'f' => said.push('\u{c}'),
                        'u' => {
                            let from = i + 2;
                            let Some(hex) = self.rest().get(from..from + 4) else { break };
                            let Ok(unit) = u16::from_str_radix(hex, 16) else { break };
                            // A pair of surrogates is one character; a lone one is given up as U+FFFD.
                            let mut units = vec![unit];
                            let mut taken = 4;
                            if (0xD800..0xDC00).contains(&unit) {
                                match self.rest().get(from + 4..from + 10) {
                                    Some(next) if next.starts_with("\\u") => {
                                        if let Ok(low) = u16::from_str_radix(&next[2..], 16) {
                                            units.push(low);
                                            taken = 10;
                                        }
                                    }
                                    Some(_) => {}
                                    // The second half may still come.
                                    None => break,
                                }
                            }
                            said.push_str(&String::from_utf16_lossy(&units));
                            for _ in 0..taken {
                                chars.next();
                            }
                        }
                        other => said.push(other),
                    }
                }
                c => said.push(c),
            }
        }
        self.at = self.text.len();
        Some((said, false))
    }

    /// A JSON value after any white space, as its text: as far as it goes, and whether it is whole.
    fn value(&mut self) -> (String, bool) {
        self.space();
        let start = self.at;
        let (mut depth, mut in_string, mut escaped) = (0usize, false, false);
        for (i, c) in self.rest().char_indices() {
            if in_string {
                match c {
                    _ if escaped => escaped = false,
                    '\\' => escaped = true,
                    '"' => {
                        in_string = false;
                        if depth == 0 {
                            self.at = start + i + 1;
                            return (self.text[start..self.at].to_string(), true);
                        }
                    }
                    _ => {}
                }
                continue;
            }
            match c {
                '"' => in_string = true,
                '{' | '[' => depth += 1,
                '}' | ']' if depth > 0 => {
                    depth -= 1;
                    if depth == 0 {
                        self.at = start + i + 1;
                        return (self.text[start..self.at].to_string(), true);
                    }
                }
                // A number or a word ends where what holds it goes on.
                ',' | '}' | ']' if depth == 0 => {
                    self.at = start + i;
                    return (self.text[start..self.at].trim_end().to_string(), true);
                }
                _ => {}
            }
        }
        self.at = self.text.len();
        (self.text[start..].to_string(), false)
    }

    /// One call, `{"name": ..., "arguments": ..., "id": ...}`: `None` until its name is whole, and whether the
    /// object is closed.
    fn call(&mut self) -> (Option<ToolCall>, bool) {
        if !self.eat('{') {
            return (None, false);
        }
        let (mut name, mut call) = (None, ToolCall::default());
        while let Some((key, true)) = self.string() {
            if !self.eat(':') {
                break;
            }
            match key.as_str() {
                "name" => match self.string() {
                    Some((text, true)) => name = Some(text),
                    _ => break,
                },
                "arguments" => {
                    let (text, whole) = self.value();
                    call.arguments = text;
                    if !whole {
                        break;
                    }
                }
                "id" => match self.string() {
                    Some((text, true)) => call.id = text,
                    _ => break,
                },
                _ => {
                    if !self.value().1 {
                        break;
                    }
                }
            }
            if !self.eat(',') {
                let closed = self.eat('}');
                return (name.map(|name| ToolCall { name, ..call }), closed);
            }
        }
        (name.map(|name| ToolCall { name, ..call }), false)
    }
}

/// Reads an envelope: the whole of one, or (`partial`) as far as it has been written.
///
/// # Errors
///
/// A whole text that is no envelope: it does not open as an object, its first member is none of `response`,
/// `tool_call` and `tool_calls`, or it ends before it is closed.
pub fn read(text: &str, partial: bool) -> Result<Envelope, String> {
    let wrong = |what: &str| Err(format!("The model's reply is not in the generic tool form: {what}"));
    let mut scan = Scan { text, at: 0 };
    let mut envelope = Envelope::default();
    let unfinished = |envelope: Envelope| if partial { Ok(envelope) } else { wrong("it ends before it is whole") };
    if !scan.eat('{') {
        return if partial && scan.ended() { Ok(envelope) } else { wrong("it is no JSON object") };
    }
    let Some((key, true)) = scan.string() else { return unfinished(envelope) };
    if !scan.eat(':') {
        return unfinished(envelope);
    }
    let whole = match key.as_str() {
        "response" => {
            scan.space();
            if scan.rest().starts_with('"') {
                let (said, closed) = scan.string().unwrap_or_default();
                envelope.content = said;
                closed
            } else {
                // An answer that is no string (the schema asks for one) is given as its JSON.
                let (written, closed) = scan.value();
                envelope.content = written;
                closed
            }
        }
        "tool_call" => {
            let (call, closed) = scan.call();
            envelope.tool_calls.extend(call);
            closed
        }
        "tool_calls" => {
            let mut closed = false;
            if scan.eat('[') {
                loop {
                    let (call, whole) = scan.call();
                    envelope.tool_calls.extend(call);
                    if !whole {
                        break;
                    }
                    if !scan.eat(',') {
                        closed = scan.eat(']');
                        break;
                    }
                }
            }
            closed
        }
        _ => return wrong("its first member is none of response, tool_call and tool_calls"),
    };
    if whole && scan.eat('}') { Ok(envelope) } else { unfinished(envelope) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Value {
        json!([{"type": "function", "function": {"name": "get_weather", "description": "The weather in a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
            {"type": "function", "function": {"name": "add",
            "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}}}])
    }

    /// The envelope's schema: a call of one of the tools or an answer; a call alone when one is required; several
    /// calls with ids where they may come together. The grammar made from it takes what it should.
    #[test]
    fn the_envelope_is_a_call_or_an_answer() {
        let either = schema(&tools(), false, false);
        assert_eq!(
            either["anyOf"][0]["properties"]["tool_call"]["anyOf"][0]["properties"]["name"]["const"],
            "get_weather"
        );
        assert_eq!(either["anyOf"][1]["required"], json!(["response"]));
        let required = schema(&tools(), false, true);
        assert_eq!(required["required"], json!(["tool_call"]));
        let one = json!([tools()[0].clone()]);
        assert_eq!(schema(&one, false, true)["properties"]["tool_call"]["properties"]["name"]["const"], "get_weather");
        let several = schema(&tools(), true, true);
        assert_eq!(
            several["properties"]["tool_calls"]["items"]["anyOf"][1]["required"],
            json!(["name", "arguments", "id"])
        );

        let (grammar, _) = tensgrammar::Grammar::from_json_schema(&either).unwrap();
        let grammar = std::sync::Arc::new(grammar);
        for (text, fits) in [
            (r#"{"tool_call": {"name": "get_weather", "arguments": {"city": "Paris"}}}"#, true),
            (r#"{"tool_call": {"name": "add", "arguments": {"a": 3}}}"#, true),
            (r#"{"response": "It is \"sunny\"."}"#, true),
            (r#"{"tool_call": {"name": "subtract", "arguments": {}}}"#, false),
            (r#"{"tool_call": {"name": "add", "arguments": {"a": "three"}}}"#, false),
            (r#"It is sunny."#, false),
        ] {
            assert_eq!(grammar.check(text).is_ok(), fits, "{text}");
        }
    }

    /// The system message gets the instruction and the tools after what it says; calls and results become text.
    #[test]
    fn the_conversation_is_written_for_a_template_without_tools() {
        let mut messages = json!([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]);
        add_instructions(&mut messages, &tools());
        let system = messages[0]["content"].as_str().unwrap();
        assert!(system.starts_with("Be brief.\n\nRespond in JSON format, either with `tool_call`"), "{system}");
        assert!(system.contains("to satisfy the user's requests: [\n  {\n    \"type\": \"function\""), "{system}");
        let mut alone = json!([{"role": "user", "content": "Hi"}]);
        add_instructions(&mut alone, &tools());
        assert_eq!((alone[0]["role"].as_str(), alone.as_array().unwrap().len()), (Some("system"), 2));

        let mut history = json!([
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "18 C"}
        ]);
        calls_and_results_as_text(&mut history, false);
        let call: Value = serde_json::from_str(history[1]["content"].as_str().unwrap()).unwrap();
        assert_eq!(call, json!({"tool_call": {"name": "get_weather", "arguments": {"city": "Paris"}}}));
        assert!(history[1].get("tool_calls").is_none());
        assert_eq!(history[2]["role"], "user");
        let result: Value = serde_json::from_str(history[2]["content"].as_str().unwrap()).unwrap();
        let said = json!({"tool_response": {"tool": "get_weather", "content": "18 C", "tool_call_id": "c1"}});
        assert_eq!(result, said);
        // What the model wrote is read back as it was written.
        assert_eq!(read(history[1]["content"].as_str().unwrap(), false).unwrap().tool_calls[0].name, "get_weather");
    }

    /// An envelope is read whole and as it comes: an answer with its escapes undone, a call once its name is
    /// whole with its arguments as far as they go, several calls with their ids; and what is no envelope is
    /// refused when the reply is whole.
    #[test]
    fn an_envelope_is_read_whole_and_as_it_comes() {
        let answer = r#"{"response": "It is \"sunny\"\nand 18 °C 😀."}"#;
        assert_eq!(read(answer, false).unwrap().content, "It is \"sunny\"\nand 18 °C 😀.");
        let call = r#"{ "tool_call": {"name": "get_weather", "arguments": {"city": "Paris", "days": [1, 2]}} }"#;
        let whole = read(call, false).unwrap();
        assert_eq!(
            whole.tool_calls,
            [ToolCall {
                name: "get_weather".into(),
                arguments: r#"{"city": "Paris", "days": [1, 2]}"#.into(),
                id: String::new()
            }]
        );
        let several = r#"{"tool_calls": [{"name": "add", "arguments": {"a": 1}, "id": "ab12"}, {"name": "add", "arguments": {"a": 2}, "id": "cd34"}]}"#;
        let both = read(several, false).unwrap().tool_calls;
        assert_eq!((both.len(), both[1].id.as_str(), both[1].arguments.as_str()), (2, "cd34", r#"{"a": 2}"#));

        // Every beginning reads without an error, and what is read only grows.
        for text in [answer, call, several] {
            let (mut content, mut arguments) = (String::new(), String::new());
            for end in (0..=text.len()).filter(|&end| text.is_char_boundary(end)) {
                let part = read(&text[..end], true).unwrap_or_else(|e| panic!("{:?}: {e}", &text[..end]));
                assert!(part.content.starts_with(&content), "{:?} after {content:?}", part.content);
                let written = part.tool_calls.iter().map(|call| call.arguments.as_str()).collect::<String>();
                assert!(written.len() >= arguments.len(), "{written:?} after {arguments:?}");
                (content, arguments) = (part.content, written);
            }
        }
        // A call's name is not given until it is whole.
        assert!(read(r#"{"tool_call": {"name": "get_wea"#, true).unwrap().tool_calls.is_empty());
        assert_eq!(
            read(r#"{"tool_call": {"name": "get_weather", "arguments": {"ci"#, true).unwrap().tool_calls[0].arguments,
            r#"{"ci"#
        );
        for wrong in ["It is sunny.", r#"{"answer": "x"}"#, r#"{"response": "cut"#, ""] {
            assert!(read(wrong, false).is_err(), "{wrong:?}");
        }
    }
    /// A request with tools for a template that has none is made ready in the generic form: the system message
    /// tells of the envelope and the tools, the template is given no tools, the grammar holds the reply to the
    /// envelope from its first token, and the reply is read into a call or an answer. Without tools, with
    /// `tool_choice` none, or with a response format, nothing of it is used; a template with tools is not touched.
    #[test]
    fn a_template_without_tools_gets_the_generic_form() {
        use crate::format::ToolChoice;
        use crate::request::{ChatInputs, Reader, Thinking, prepare, thinking};
        use crate::{ChatTemplate, SpecialTokens};
        let source = "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n\
                      {% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
        let template = ChatTemplate::new(source).unwrap();
        let special = SpecialTokens::default();
        let reader = Reader::of(&template, &special);
        assert!(!reader.caps.supports_tools && !reader.caps.supports_tool_calls);
        let variables = Map::new();
        let ready = |messages: &Value, tools: &Value, tool_choice, json_schema: Option<&Value>| {
            let inputs = ChatInputs {
                messages,
                tools,
                tool_choice,
                allowed_tools: None,
                parallel_tool_calls: None,
                json_schema,
                extract_reasoning: true,
                enable_thinking: None,
                variables: &variables,
            };
            prepare(&template, &special, &reader, &inputs).unwrap()
        };
        let user =
            json!([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Paris?"}]);
        let generic = ready(&user, &tools(), ToolChoice::Auto, None);
        assert!(generic.format.generic_tools && !generic.format.grammar_lazy);
        let start = "<|im_start|>system\nBe brief.\n\nRespond in JSON format, either with `tool_call`";
        assert!(generic.prompt.starts_with(start), "{}", generic.prompt);
        assert!(generic.prompt.contains("\"name\": \"get_weather\""), "{}", generic.prompt);
        let grammar =
            std::sync::Arc::new(tensgrammar::Grammar::parse(generic.format.grammar.as_deref().unwrap(), None).unwrap());
        let call = r#"{"tool_call": {"name": "get_weather", "arguments": {"city": "Paris"}}}"#;
        let answer = r#"{"response": "I cannot know."}"#;
        let whole = |text: &str| format!("{}{text}", generic.format.generation_prompt);
        assert!(grammar.check(&whole(call)).is_ok() && grammar.check(&whole(answer)).is_ok());
        assert!(grammar.check(&whole("I cannot know.")).is_err());
        let called = generic.format.parse(call, false).unwrap();
        assert_eq!((called.content.as_str(), called.tool_calls[0].name.as_str()), ("", "get_weather"));
        assert_eq!(called.tool_calls[0].arguments, r#"{"city": "Paris"}"#);
        assert_eq!(generic.format.parse(answer, false).unwrap().content, "I cannot know.");
        // As it is written: the answer's text comes out of its JSON string piece by piece.
        assert_eq!(generic.format.parse(r#"{"response": "I can"#, true).unwrap().content, "I can");
        // A required call: the envelope has no answer.
        let required = ready(&user, &tools(), ToolChoice::Required, None);
        let grammar = std::sync::Arc::new(
            tensgrammar::Grammar::parse(required.format.grammar.as_deref().unwrap(), None).unwrap(),
        );
        let whole = |text: &str| format!("{}{text}", required.format.generation_prompt);
        assert!(grammar.check(&whole(call)).is_ok() && grammar.check(&whole(answer)).is_err());

        // An earlier call and its result reach the model as text, with or without tools in this request.
        let history = json!([
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "18 C"}
        ]);
        for tools in [tools(), Value::Null] {
            let after = ready(&history, &tools, ToolChoice::Auto, None);
            assert!(after.prompt.contains("<|im_start|>assistant\n{\n  \"tool_call\": {"), "{}", after.prompt);
            assert!(after.prompt.contains("<|im_start|>user\n{\n  \"tool_response\": {"), "{}", after.prompt);
        }
        // The result names the function that was called, found by the call's id.
        let after = ready(&history, &tools(), ToolChoice::Auto, None);
        let result = "<|im_start|>user\n{\n  \"tool_response\": {\n    \"tool\": \"get_weather\",\n    \"content\": \"18 C\",\n    \"tool_call_id\": \"c1\"\n  }\n}<|im_end|>";
        assert!(after.prompt.contains(result), "{}", after.prompt);
        // Not generic: no tools, tools that may not be called, a response format (which wins).
        let schema = json!({"type": "object", "properties": {"ok": {"type": "boolean"}}});
        for plain in [
            ready(&user, &Value::Null, ToolChoice::Auto, None),
            ready(&user, &tools(), ToolChoice::None, None),
            ready(&user, &tools(), ToolChoice::Auto, Some(&schema)),
        ] {
            assert!(
                !plain.format.generic_tools && !plain.prompt.contains("Respond in JSON format"),
                "{}",
                plain.prompt
            );
        }
        // This template has no switch for thinking and shows none.
        assert_eq!(thinking(&template, &special, &reader), Thinking::NotShown);
    }

    /// Earlier calls are written as the request asks for one now: several, each with its id, where
    /// several may come or did come, else one; after what the message said.
    #[test]
    fn earlier_calls_are_written_as_one_is_asked_for() {
        let call = |id: &str, city: &str| {
            json!({"id": id, "type": "function",
                "function": {"name": "get_weather", "arguments": format!("{{\"city\": \"{city}\"}}")}})
        };
        let written = |calls: Vec<Value>, parallel: bool| {
            let mut messages = json!([{"role": "assistant", "content": "A moment.", "tool_calls": calls}]);
            calls_and_results_as_text(&mut messages, parallel);
            assert!(messages[0].get("tool_calls").is_none());
            let content = messages[0]["content"].as_str().unwrap().to_string();
            serde_json::from_str::<Value>(content.strip_prefix("A moment.").unwrap()).unwrap()
        };
        let paris = json!({"name": "get_weather", "arguments": {"city": "Paris"}});
        assert_eq!(written(vec![call("c1", "Paris")], false), json!({"tool_call": paris}));
        let paris = json!({"name": "get_weather", "arguments": {"city": "Paris"}, "id": "c1"});
        assert_eq!(written(vec![call("c1", "Paris")], true), json!({"tool_calls": [paris]}));
        let rome = json!({"name": "get_weather", "arguments": {"city": "Rome"}, "id": "c2"});
        let both = written(vec![call("c1", "Paris"), call("c2", "Rome")], false);
        assert_eq!(both, json!({"tool_calls": [paris, rome]}));
    }

    /// A template that renders calls in its own form but never shows the tools (as DeepSeek-R1's distills do):
    /// the model is told of the tools in the system message, and nothing else changes.
    #[test]
    fn a_template_that_never_shows_the_tools_gets_them_listed() {
        use crate::format::ToolChoice;
        use crate::request::{ChatInputs, Reader, prepare};
        use crate::{ChatTemplate, SpecialTokens};
        // Written for this test: calls as one JSON object between two tags, and no place for the tools.
        let source = "{% for m in messages %}<<{{ m.role }}>>\
            {% if m.tool_calls %}{% for c in m.tool_calls %}[call]{{ {'name': c.function.name, 'arguments': c.function.arguments} | tojson }}[/call]{% endfor %}\
            {% else %}{{ m.content }}{% endif %}<<end>>\n{% endfor %}{% if add_generation_prompt %}<<assistant>>{% endif %}";
        let template = ChatTemplate::new(source).unwrap();
        let special = SpecialTokens::default();
        let reader = Reader::of(&template, &special);
        assert!(!reader.caps.supports_tools && reader.caps.supports_tool_calls);
        let variables = Map::new();
        let messages = json!([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather?"}]);
        let ready = |tools: &Value, tool_choice, json_schema: Option<&Value>| {
            let inputs = ChatInputs {
                messages: &messages,
                tools,
                tool_choice,
                allowed_tools: None,
                parallel_tool_calls: None,
                json_schema,
                extract_reasoning: true,
                enable_thinking: None,
                variables: &variables,
            };
            prepare(&template, &special, &reader, &inputs).unwrap()
        };
        let listed = "Be brief.\n\nYou can call any of the following tools to satisfy the user's requests: [\n  {";
        let told = ready(&tools(), ToolChoice::Auto, None);
        assert!(told.prompt.contains(listed) && !told.prompt.contains(INSTRUCTION), "{}", told.prompt);
        // The form is still the template's own: a grammar that waits for the call.
        assert!(!told.format.generic_tools && told.format.grammar_lazy);
        for untold in [ready(&Value::Null, ToolChoice::Auto, None), ready(&tools(), ToolChoice::None, None)] {
            assert!(!untold.prompt.contains("You can call any"), "{}", untold.prompt);
        }
    }

    /// What a template does about reasoning when a request does not say: one reasons unless told not to, one
    /// only when told to, one always (the prompt opens the reasoning), one shows none. The templates are written
    /// for this test.
    #[test]
    fn a_templates_thinking_default_is_read() {
        use crate::request::{Reader, Thinking, thinking};
        use crate::{ChatTemplate, SpecialTokens};
        let special = SpecialTokens::default();
        let of = |source: &str| {
            let template = ChatTemplate::new(source).unwrap();
            thinking(&template, &special, &Reader::of(&template, &special))
        };
        let turns = "{% for m in messages %}<<{{ m.role }}>>\
            {% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}{{ m.content }}<<end>>\n{% endfor %}";
        let unless_told = format!(
            "{turns}{{% if add_generation_prompt %}}<<assistant>>\
             {{% if enable_thinking is defined and not enable_thinking %}}<think></think>{{% endif %}}{{% endif %}}"
        );
        let when_told = format!(
            "{turns}{{% if add_generation_prompt %}}<<assistant>>\
             {{% if not (enable_thinking is defined and enable_thinking) %}}<think></think>{{% endif %}}{{% endif %}}"
        );
        let always = format!("{turns}{{% if add_generation_prompt %}}<<assistant>><think>{{% endif %}}");
        let never = "{% for m in messages %}<<{{ m.role }}>>{{ m.content }}<<end>>\n{% endfor %}\
            {% if add_generation_prompt %}<<assistant>>{% endif %}";
        assert_eq!(of(&unless_told), Thinking::Switch { on: true });
        assert_eq!(of(&when_told), Thinking::Switch { on: false });
        assert_eq!(of(&always), Thinking::Always);
        assert_eq!(of(never), Thinking::NotShown);
    }
}

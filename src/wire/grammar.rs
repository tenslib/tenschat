//! The grammar that holds a generation to a model's own form.
//!
//! It is made from the same steps a reply is read by ([`Calls`]), so the two cannot disagree: what the grammar lets
//! a model write is what [`read_reply`](super::read_reply) reads. Each tool's schema says which arguments a call
//! has and what their values are.
//!
//! ```text
//!   Calls + tools --constraint--> GBNF:  calls ::= START call          one rule for each (tool, hole, argument):
//!                                        call  ::= NAME t0-name | ...   the steps on from there, each followed by
//!                                        t0-name ::= "(" "city" ...     the rule of where it leads
//! ```
//!
//! With tools and a free choice the grammar is lazy: it begins to hold where the word that opens a call is
//! generated, and the text before is free. When a call is required, or the answer must be JSON, it holds from the
//! reply's first character, and its start rule begins with the text the reply continues (the generation prompt),
//! which the sampler is given first.
//!
//! The grammars are built with the learned steps: lazy with tools and a free choice, triggered by the word that
//! starts a call (for a call written as bare JSON too, as Llama 3.1's is); from the first token for a response
//! format, with the reasoning block optional before the JSON, and the JSON not let into a code fence (a fenced
//! answer is still read). `parallel_tool_calls` false lets one call through, whatever the form.

// llama.cpp builds the same grammars, with three differences: it builds none for Llama 3.1's bare JSON, it lets a
// response format's JSON into a code fence, and with `parallel_tool_calls` false it does not hold every form to one
// call.

use std::collections::BTreeSet;

use serde_json::{Map, Value, json};
use tensgrammar::json_schema::{Builder, Property, Types, format_literal, properties};

use super::{Calls, Hole, Piece, Step, Strings, Wire, written};

/// Whether a reply may, must or must not call a tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Choice {
    /// It may.
    #[default]
    Auto,
    /// It must.
    Required,
    /// It must not: the tools are only shown.
    None,
}

/// What a request wants of the reply, as far as its grammar goes.
#[derive(Debug, Clone, Copy)]
pub struct Wanted<'a> {
    /// The request's tools: an array of function objects, or null.
    pub tools: &'a Value,
    /// Whether a tool is called.
    pub choice: Choice,
    /// The names of the tools that may be called; any of them when `None`.
    pub allowed: Option<&'a [String]>,
    /// Whether a reply may hold several calls.
    pub parallel: bool,
    /// The schema the answer must fit, if the request gave a response format.
    pub json_schema: Option<&'a Value>,
    /// Whether the model may reason before it answers. When the request turned that off and the template has a
    /// switch for it, a grammar that holds from the first character offers no reasoning, unless the prompt itself
    /// has opened it.
    pub thinking: bool,
}

/// What holds a generation to a form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Constraint {
    /// The grammar (GBNF); its start rule is `root`.
    pub grammar: String,
    /// Whether it holds only from where one of `triggers` is generated. Otherwise it holds from the start, and its
    /// start rule begins with the prompt's end.
    pub lazy: bool,
    /// What begins a call.
    pub triggers: Vec<Trigger>,
    /// The marks of the form, which must come out of the tokenizer as text.
    pub preserved: Vec<String>,
}

/// What shows, in the text generated, that a call begins.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Trigger {
    /// This word.
    Word(String),
    /// A match of this regular expression: where the word that opens a call also opens other parts of a reply, or
    /// where nothing opens a call but the call itself, the pattern goes on to the function's name.
    Pattern(String),
}

/// A text as a regular expression that matches it.
fn pattern_of(text: &str) -> String {
    let mut pattern = String::with_capacity(text.len() + 8);
    for c in text.chars() {
        if c == '\n' {
            pattern.push_str("\\n");
            continue;
        }
        if "\\.+*?()|[]{}^$#&-~".contains(c) {
            pattern.push('\\');
        }
        pattern.push(c);
    }
    pattern
}

/// A tool, as far as the grammar needs it.
struct Tool<'a> {
    name: &'a str,
    parameters: Value,
    properties: Vec<Property>,
}

/// The rules of a reply's calls, as they are made.
struct Maker<'a> {
    builder: Builder,
    calls: &'a Calls,
    tools: Vec<Tool<'a>>,
    parallel: bool,
    /// The holes a call may begin with.
    firsts: Vec<Hole>,
    /// The rules made, or being made.
    made: BTreeSet<String>,
    /// The rules that came out empty: nothing may follow there, and they are not written.
    empty: BTreeSet<String>,
    /// The marks that open other parts of a reply: a word they begin with does not show that a call begins.
    others: Vec<String>,
}

fn hole_name(hole: Hole) -> &'static str {
    match hole {
        Hole::Start => "start",
        Hole::Name => "name",
        Hole::NameAgain => "named",
        Hole::Id => "id",
        Hole::Key => "key",
        Hole::KeyAgain => "keyed",
        Hole::Text => "text",
        Hole::Other => "value",
        Hole::Arguments => "arguments",
        Hole::Call => "call",
        Hole::End => "end",
    }
}

/// Expressions one after the other; those that are empty are left out.
fn sequence(parts: &[String]) -> String {
    parts.iter().filter(|part| !part.is_empty()).cloned().collect::<Vec<_>>().join(" ")
}

/// One of several expressions; an empty one makes the others optional.
fn choice(alternatives: &[String]) -> String {
    let mut given: Vec<&String> = alternatives.iter().filter(|alternative| !alternative.is_empty()).collect();
    given.dedup();
    let joined = given.iter().map(|alternative| alternative.as_str()).collect::<Vec<_>>().join(" | ");
    match (given.len(), alternatives.len() > given.len()) {
        (0, _) => String::new(),
        (1, false) => joined,
        (_, false) => format!("({joined})"),
        (_, true) => format!("({joined})?"),
    }
}

/// A text as an expression; nothing for no text. Where the text has white space the model may write a little of
/// its own, or none (the grammar library's `space`: a space, or a line break or two and an indent), as the reader
/// does not hold white space to the letter either.
fn literal(text: &str) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let blank = rest.len() - rest.trim_start().len();
        if blank > 0 {
            parts.push("space".to_string());
            rest = &rest[blank..];
            continue;
        }
        let word = rest.find(char::is_whitespace).unwrap_or(rest.len());
        parts.push(format_literal(&rest[..word]));
        rest = &rest[word..];
    }
    parts.join(" ")
}

/// A step's text as an expression: its fixed text, and digits where the call's number stands.
fn marker(pieces: &[Piece]) -> String {
    let parts: Vec<String> = pieces
        .iter()
        .map(|piece| match piece {
            Piece::Text(text) => literal(text),
            Piece::Index { .. } => "[0-9]+".to_string(),
        })
        .collect();
    sequence(&parts)
}

/// What stands after a call's last part, as an expression. A model does not always write all of it before it
/// stops (the rest may be the next turn's opening, or a token that ends the generation), so only its beginning
/// is asked for, up to the first `>`, and after arguments that are JSON, which end by themselves, none of it.
fn ending(pieces: &[Piece], from: Hole) -> String {
    let text = written(pieces, 0);
    let parts: Vec<&str> = text.split_inclusive('>').collect();
    let needed = usize::from(!matches!(from, Hole::Arguments | Hole::Call)).min(parts.len());
    let optional = parts[needed..]
        .iter()
        .rev()
        .fold(String::new(), |inner, part| format!("({})?", sequence(&[literal(part), inner])));
    sequence(&[parts[..needed].iter().map(|part| literal(part)).collect::<Vec<_>>().join(" "), optional])
}

/// What the texts have in common at their beginnings.
fn shared_beginning(texts: &[String]) -> String {
    let Some(first) = texts.first() else { return String::new() };
    let shared =
        texts.iter().fold(first.len(), |shared, text| shared.min(super::common_prefix(&first[..shared], text)));
    first[..shared].to_string()
}

impl Maker<'_> {
    fn steps_from(&self, hole: Hole) -> Vec<&Step> {
        self.calls.steps.iter().filter(|step| step.from == hole).collect()
    }

    /// Whether a step leads into the next call, as the reader takes it.
    fn begins_call(&self, step: &Step) -> bool {
        self.firsts.contains(&step.to)
            && step.from != Hole::Start
            && (matches!(step.to, Hole::Name | Hole::Call)
                || !matches!(step.from, Hole::Name | Hole::NameAgain | Hole::Id))
    }

    /// The text that ends a value written as text: what every step on from it begins with.
    fn stop_after(&self, hole: Hole) -> String {
        let texts: Vec<String> = self.steps_from(hole).iter().map(|step| written(&step.marker, 0)).collect();
        let shared = shared_beginning(&texts);
        if let Some(word) = shared.split_whitespace().next() {
            return word.to_string();
        }
        texts
            .iter()
            .map(|text| text.split_whitespace().next().unwrap_or(text).to_string())
            .find(|word| !word.is_empty())
            .unwrap_or_default()
    }

    /// The rule of a string value written as text.
    fn text_value(&mut self, name: &str) -> String {
        let stop = self.stop_after(Hole::Text);
        match self.calls.strings.clone() {
            Strings::Json => {
                self.builder.add_rule("json-char", r#"[^"\\\x7F\x00-\x1F] | [\\] (["\\/bfnrt] | "u" [0-9a-fA-F]{4})"#);
                "json-char*".to_string()
            }
            Strings::Plain => self.builder.add_until(name, &stop),
            Strings::Wrapped { open, close } => {
                let plain = self.builder.add_until(name, &stop);
                let inner = self.builder.add_until(&format!("{name}-wrapped"), &close);
                format!("({} {inner} {} | {plain})", literal(&open), literal(&close))
            }
        }
    }

    /// The rule of a value written as a literal of the form's own (keys without marks, strings between the marks `quotes`), of
    /// the kinds given: an object or a list to where it closes, whatever commas and braces it holds. What is in it is the
    /// model's to say; the reader takes every such literal apart ([`literal`](super::literal)).
    fn literal_value(&mut self, quotes: &(String, String), kinds: Types) -> String {
        if self.made.insert("literal-value".to_string()) {
            let inner = self.builder.add_until("literal-inner", &quotes.1);
            let string = format!("{} {inner} {}", format_literal(&quotes.0), format_literal(&quotes.1));
            self.builder.add_rule("literal-string", &string);
            // A number, or a word for true, false or nothing.
            self.builder.add_rule("literal-word", r"[a-zA-Z0-9.+-]+");
            self.builder.add_rule("literal-key", r"[^:,{}\x5B\x5D\n]+");
            self.builder.add_rule("literal-member", r#"literal-key ":" space literal-value"#);
            self.builder.add_rule(
                "literal-object",
                r#""{" space (literal-member (space "," space literal-member)*)? space "}""#,
            );
            self.builder
                .add_rule("literal-list", r#""[" space (literal-value (space "," space literal-value)*)? space "]""#);
            self.builder.add_rule("literal-value", "literal-object | literal-list | literal-string | literal-word");
        }
        let words = [Types::NULL, Types::BOOLEAN, Types::NUMBER, Types::INTEGER].iter().any(|&kind| kinds.has(kind));
        let fitting: Vec<String> =
            [(kinds.has(Types::OBJECT), "object"), (kinds.has(Types::ARRAY), "list"), (words, "word")]
                .iter()
                .filter(|(fits, _)| *fits)
                .map(|(_, kind)| format!("literal-{kind}"))
                .collect();
        if fitting.is_empty() { "literal-value".to_string() } else { choice(&fitting) }
    }

    /// The rule of a value that is not a string: JSON by the property's schema, or, where the form has literals
    /// of its own, one of those of the property's kind.
    fn other_value(&mut self, tool: usize, argument: usize) -> Result<String, String> {
        let name = format!("t{tool}-a{argument}");
        if let Some(quotes) = self.calls.quotes.clone() {
            let kinds = self.tools[tool].properties[argument].types;
            return Ok(self.literal_value(&quotes, kinds));
        }
        let path = ["properties".to_string(), self.tools[tool].properties[argument].name.clone()];
        let parameters = self.tools[tool].parameters.clone();
        self.builder.add_schema_at(&name, &parameters, &path).map_err(|e| e.to_string())
    }

    /// The rule of a call written as one JSON object: the object the template writes, with this tool's name, its
    /// parameters' schema, and any string where the made-up id stood.
    fn call_object(&mut self, tool: usize) -> Result<String, String> {
        let (name_key, arguments_key) = self.calls.keys.clone().ok_or("the form has no keys for a JSON call")?;
        let sample =
            self.calls.sample.clone().unwrap_or_else(|| json!({name_key.clone(): "", arguments_key.clone(): {}}));
        fn schema_of(sample: &Value, name_key: &str, arguments_key: &str, name: &str, parameters: &Value) -> Value {
            match sample {
                Value::Object(members) if members.contains_key(name_key) || members.values().any(Value::is_object) => {
                    let mut properties = Map::new();
                    for (key, value) in members {
                        let member = if key == name_key && value.is_string() {
                            json!({"const": name})
                        } else if key == arguments_key {
                            if value.is_string() { json!({"type": "string"}) } else { parameters.clone() }
                        } else if value.as_str() == Some("callid001") {
                            json!({"type": "string"})
                        } else {
                            schema_of(value, name_key, arguments_key, name, parameters)
                        };
                        properties.insert(key.clone(), member);
                    }
                    let required: Vec<&String> = members.keys().collect();
                    json!({"type": "object", "properties": properties, "required": required, "additionalProperties": false})
                }
                fixed => json!({"const": fixed}),
            }
        }
        let schema = schema_of(&sample, &name_key, &arguments_key, self.tools[tool].name, &self.tools[tool].parameters);
        self.builder.add_schema(&format!("t{tool}-object"), &schema).map_err(|e| e.to_string())
    }

    /// The expression of what a hole holds for `tool`, when its `argument` is the one being written.
    fn held_by(&mut self, tool: usize, hole: Hole, argument: Option<usize>) -> Result<String, String> {
        let property = |maker: &Self| argument.map(|argument| maker.tools[tool].properties[argument].name.clone());
        Ok(match hole {
            Hole::Name | Hole::NameAgain => literal(self.tools[tool].name),
            Hole::Id => {
                self.builder.add_rule("call-id", "[a-zA-Z0-9_-]+");
                "call-id".to_string()
            }
            Hole::Key | Hole::KeyAgain => literal(&property(self).ok_or("a key with no argument")?),
            Hole::Text => self.text_value(&format!("t{tool}-a{}-text", argument.ok_or("a value with no argument")?)),
            Hole::Other => self.other_value(tool, argument.ok_or("a value with no argument")?)?,
            Hole::Arguments => {
                let parameters = self.tools[tool].parameters.clone();
                self.builder.add_schema(&format!("t{tool}-arguments"), &parameters).map_err(|e| e.to_string())?
            }
            Hole::Call => self.call_object(tool)?,
            Hole::Start | Hole::End => String::new(),
        })
    }

    /// The rule of everything that may follow `hole` in a call of `tool`, up to the end of the reply's calls:
    /// each step on from it, with what the hole it leads to holds, and the rule of what follows that.
    fn after(&mut self, tool: usize, hole: Hole, argument: Option<usize>) -> Result<String, String> {
        let name = format!(
            "t{tool}-after-{}{}",
            hole_name(hole),
            argument.map_or(String::new(), |argument| format!("-{argument}"))
        );
        if !self.made.insert(name.clone()) {
            return Ok(if self.empty.contains(&name) { String::new() } else { name });
        }
        let properties = &self.tools[tool].properties;
        let next = argument.map_or(0, |argument| argument + 1);
        // The arguments that may come next: those that need not be given, up to the first that must be.
        let coming: Vec<usize> =
            (next..properties.len()).take_while(|&i| i == next || !properties[i - 1].required).collect();
        // A call may end when no argument that must be given is still to come; where the arguments are one JSON
        // value, its schema sees to that.
        let listed = self.calls.steps.iter().any(|step| step.to == Hole::Key);
        let done = !listed || properties[next.min(properties.len())..].iter().all(|property| !property.required);
        // A value's kind decides which steps lead to it; where the form writes every value alike, all do.
        let kinds = argument.filter(|_| hole == Hole::Key).map(|argument| properties[argument].types);
        let typed: Vec<Step> = {
            let all = self.steps_from(hole);
            let fitting: Vec<&Step> = all
                .iter()
                .copied()
                .filter(|step| match (step.to, kinds) {
                    (Hole::Text, Some(kinds)) => kinds.has(Types::STRING),
                    (Hole::Other, Some(kinds)) => !kinds.is_only(Types::STRING),
                    _ => true,
                })
                .collect();
            (if fitting.is_empty() { all } else { fitting }).into_iter().cloned().collect()
        };
        let mut alternatives: Vec<String> = Vec::new();
        for step in &typed {
            let text = marker(&step.marker);
            if step.to == Hole::End {
                if done {
                    alternatives.push(ending(&step.marker, hole));
                }
            } else if self.begins_call(step) {
                if done && self.parallel {
                    alternatives.push(sequence(&[text, format!("call-{}", hole_name(step.to))]));
                }
            } else if step.to == Hole::Key {
                for &argument in &coming {
                    let key = self.held_by(tool, Hole::Key, Some(argument))?;
                    let rest = self.after(tool, Hole::Key, Some(argument))?;
                    alternatives.push(sequence(&[text.clone(), key, rest]));
                }
            } else {
                let held = self.held_by(tool, step.to, argument)?;
                let rest = self.after(tool, step.to, argument)?;
                alternatives.push(sequence(&[text, held, rest]));
            }
        }
        if alternatives.is_empty() {
            return Err(format!(
                "the form has no way on from the {} of a call of {}",
                hole_name(hole),
                self.tools[tool].name
            ));
        }
        let rule = choice(&alternatives);
        if rule.is_empty() {
            self.empty.insert(name);
            return Ok(String::new());
        }
        let given = self.builder.add_rule(&name, &rule);
        if given != name {
            return Err(format!("two rules are named {name}"));
        }
        Ok(name)
    }

    /// The rule of a reply's calls, from what opens the first; and what shows that one begins: a trigger for each
    /// way a call may open, or none if one of them cannot be told.
    fn calls(&mut self) -> Result<(String, Vec<Trigger>), String> {
        let starts: Vec<Step> = self.steps_from(Hole::Start).into_iter().cloned().collect();
        let mut triggers = Vec::new();
        let mut openings = Vec::new();
        for first in self.firsts.clone() {
            let mut bodies = Vec::new();
            for tool in 0..self.tools.len() {
                let held = self.held_by(tool, first, None)?;
                let rest = self.after(tool, first, None)?;
                bodies.push(sequence(&[held, rest]));
            }
            self.builder.add_rule(&format!("call-{}", hole_name(first)), &choice(&bodies));
        }
        let names: Vec<String> = self.tools.iter().map(|tool| pattern_of(tool.name)).collect();
        for step in &starts {
            // The opening as the model writes it, from its first word on: white space before it belongs to the
            // text before the call.
            let mut pieces = step.marker.clone();
            if let Some(Piece::Text(text)) = pieces.first_mut() {
                *text = text.trim_start().to_string();
            }
            let opening = written(&pieces, 0);
            let word = opening.split_whitespace().next().unwrap_or("");
            let telling = !word.is_empty() && !self.others.iter().any(|other| other.starts_with(word));
            if telling {
                triggers.push(Trigger::Word(word.to_string()));
            } else {
                // The opening and the name after it; for a call that is one JSON object, the object's first key.
                let opened: String = pieces
                    .iter()
                    .map(|piece| match piece {
                        Piece::Text(text) => pattern_of(text),
                        Piece::Index { .. } => "[0-9]+".to_string(),
                    })
                    .collect();
                match (step.to, &self.calls.keys) {
                    (Hole::Name | Hole::NameAgain, _) => {
                        triggers.push(Trigger::Pattern(format!("{opened}(?:{})", names.join("|"))))
                    }
                    (Hole::Call, Some((name_key, _))) => {
                        let first_key =
                            self.calls.sample.as_ref().and_then(|sample| sample.as_object()?.keys().next().cloned());
                        let key = first_key.unwrap_or_else(|| name_key.clone());
                        triggers.push(Trigger::Pattern(format!("{opened}\\{{\\s*\"{}\"\\s*:", pattern_of(&key))));
                    }
                    _ => {}
                }
            }
            openings.push(sequence(&[marker(&pieces), format!("call-{}", hole_name(step.to))]));
        }
        triggers.dedup();
        let complete = triggers.len() == starts.len();
        self.builder.add_rule("calls", &choice(&openings));
        Ok(("calls".to_string(), if complete { triggers } else { Vec::new() }))
    }
}

/// What ends a part of the turn, which a model may write after its last call or its answer before it stops.
fn turn_end(wire: &Wire) -> String {
    let close = &wire.layout.answer_close;
    if close.is_empty() { String::new() } else { format!("({})?", literal(close)) }
}

/// The marks of a form: every `<...>` in its steps and its layout, and the reasoning's own, and every mark in square
/// brackets as Mistral's models write them (`[TOOL_CALLS]`, `[/THINK]`). A reply is read by them, so they must come out of
/// the tokenizer as text whether a grammar holds the generation or not. Which of them are tokens is the tokenizer's to say:
/// text that only looks like a mark is kept out there.
#[must_use]
pub fn preserved(wire: &Wire) -> Vec<String> {
    let mut texts: Vec<String> = Vec::new();
    if let Some(calls) = &wire.calls {
        texts.extend(calls.steps.iter().map(|step| written(&step.marker, 0)));
    }
    let layout = &wire.layout;
    texts.extend([layout.answer_open.clone(), layout.answer_close.clone(), layout.opener.clone()]);
    if let Some(reasoning) = &layout.reasoning {
        texts.extend([reasoning.open.clone(), reasoning.close.clone()]);
    }
    let mut marks: Vec<String> = Vec::new();
    for text in &texts {
        for mark in marks_in(text) {
            if !marks.iter().any(|known| known == mark) {
                marks.push(mark.to_string());
            }
        }
    }
    marks
}

/// The marks in `text`, in order: `<...>` without white space, and `[...]` of capital letters, digits and `_`, with or
/// without a `/` first.
fn marks_in(text: &str) -> Vec<&str> {
    let mut marks = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find(['<', '[']) {
        let angle = rest[open..].starts_with('<');
        let Some(close) = rest[open..].find(if angle { '>' } else { ']' }) else {
            rest = &rest[open + 1..];
            continue;
        };
        let mark = &rest[open..=open + close];
        let name = &mark[1..mark.len() - 1];
        let is_mark = if angle {
            !name.is_empty() && !name.contains(char::is_whitespace)
        } else {
            let name = name.strip_prefix('/').unwrap_or(name);
            name.starts_with(|c: char| c.is_ascii_uppercase())
                && name.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
        };
        if is_mark {
            marks.push(mark);
            rest = &rest[open + close + 1..];
        } else if angle {
            rest = &rest[open + close + 1..];
        } else {
            // A list or an array: a mark may begin inside it.
            rest = &rest[open + 1..];
        }
    }
    marks
}

/// The grammar for a reply to a request that wants `wanted`, from a model that writes as `wire` says; `prompt` is
/// the text the reply continues. `None` when nothing needs holding: no tools and no response format, tools that
/// are only shown, a form that is not known, or a free choice of a form with no word that opens a call.
///
/// # Errors
///
/// A schema that cannot be made into a grammar, or a form that has no way to write what a tool needs.
pub fn constraint(wire: &Wire, wanted: &Wanted<'_>, prompt: &str) -> Result<Option<Constraint>, String> {
    let mut builder = Builder::new();
    // The reasoning, which may stand before anything else: opened by the prompt, or by the model.
    let reasoning = |builder: &mut Builder| {
        let opened = |reasoning: &super::Reasoning| prompt.trim_end().ends_with(&reasoning.open);
        // Turned off, it is not offered: where the template has a switch for it. A model whose template has none
        // reasons as it was trained to, and a grammar that forbade it would only push it off its form.
        let offered = wanted.thinking || !wire.layout.switch;
        match wire.layout.reasoning.as_ref().filter(|reasoning| offered || opened(reasoning)) {
            Some(reasoning) => {
                let thought = builder.add_until("thought", &reasoning.close);
                let open = if opened(reasoning) { String::new() } else { literal(&reasoning.open) };
                format!("({})?", sequence(&[open, thought, literal(&reasoning.close)]))
            }
            None => String::new(),
        }
    };
    if let Some(schema) = wanted.json_schema {
        let answer = builder.add_schema("answer", schema).map_err(|e| e.to_string())?;
        let thought = reasoning(&mut builder);
        // An answer that is marked stands between its marks, after the turn's opener if the model writes it again;
        // a model that has only the JSON to say may leave the marks out, and the reader takes that too.
        let layout = &wire.layout;
        let opening = if layout.answer_open.is_empty() {
            String::new()
        } else {
            let opener =
                if layout.opener.is_empty() { String::new() } else { format!("({})?", literal(&layout.opener)) };
            format!("({})?", sequence(&[opener, literal(&layout.answer_open)]))
        };
        let parts = [literal(prompt), thought, opening, "space".into(), answer, "space".into(), turn_end(wire)];
        builder.add_rule("root", &sequence(&parts));
        return Ok(Some(Constraint {
            grammar: builder.finish().gbnf,
            lazy: false,
            triggers: Vec::new(),
            preserved: preserved(wire),
        }));
    }
    // The order the model writes a call's arguments in: a grammar in another would keep it from giving some of them.
    let sorted = wire.spoken.as_ref().or(wire.calls.as_ref()).is_some_and(|calls| calls.sorted);
    let tools: Vec<Tool<'_>> = wanted
        .tools
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|tool| {
            let function = tool.get("function").unwrap_or(tool);
            let name = function["name"].as_str()?;
            let parameters = function
                .get("parameters")
                .filter(|p| p.is_object())
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            let mut properties = properties(&parameters);
            if sorted {
                // As jinja sorts them, without regard to case.
                properties.sort_by_key(|property| property.name.to_lowercase());
            }
            wanted.allowed.is_none_or(|allowed| allowed.iter().any(|allowed| allowed == name)).then_some(Tool {
                name,
                parameters,
                properties,
            })
        })
        .collect();
    // The model's own way of writing a call, where that is known apart from its template's.
    let (Some(calls), false, false) =
        (wire.spoken.as_ref().or(wire.calls.as_ref()), tools.is_empty(), wanted.choice == Choice::None)
    else {
        return Ok(None);
    };
    let mut firsts: Vec<Hole> =
        calls.steps.iter().filter(|step| step.from == Hole::Start).map(|step| step.to).collect();
    firsts.sort_unstable();
    firsts.dedup();
    let layout = &wire.layout;
    let mut others = vec![layout.answer_open.clone()];
    others.extend(layout.reasoning.iter().map(|reasoning| reasoning.open.clone()));
    others.retain(|other| !other.is_empty());
    let mut maker = Maker {
        builder,
        calls,
        tools,
        parallel: wanted.parallel,
        firsts,
        made: BTreeSet::new(),
        empty: BTreeSet::new(),
        others,
    };
    let (rule, triggers) = maker.calls()?;
    let mut builder = maker.builder;
    let lazy = wanted.choice == Choice::Auto;
    if lazy {
        if triggers.is_empty() {
            return Ok(None);
        }
        // A form whose empty list says that nothing is called: that, too, once the word that opens a call is out.
        let rule = match wire.nothing {
            Some(nothing) => format!("({rule} | {})", literal(nothing)),
            None => rule,
        };
        builder.add_rule("root", &sequence(&[rule, turn_end(wire)]));
    } else {
        // From the first character: the reasoning, then any text that does not open a call, then the calls.
        let thought = reasoning(&mut builder);
        let free = match triggers.first() {
            Some(Trigger::Word(word)) => builder.add_until("free", word),
            _ => String::new(),
        };
        builder.add_rule("root", &sequence(&[literal(prompt), thought, free, rule, turn_end(wire)]));
    }
    Ok(Some(Constraint { grammar: builder.finish().gbnf, lazy, triggers, preserved: preserved(wire) }))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tensgrammar::Grammar;

    use super::super::samples::*;
    use super::super::{Asked, read_reply, wire_of};
    use super::*;
    use crate::{ChatTemplate, SpecialTokens};

    fn tools() -> Value {
        json!([
            {"type": "function", "function": {"name": "weather", "description": "the weather", "parameters": {"type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}},
            {"type": "function", "function": {"name": "lookup", "description": "looks up", "parameters": {"type": "object",
                "properties": {"q": {"type": "string"}}, "required": ["q"]}}},
        ])
    }

    fn wire(source: &str) -> Wire {
        wire_of(&ChatTemplate::new(source).unwrap(), &SpecialTokens::default(), &Map::new())
    }

    fn held(wire: &Wire, choice: Choice, parallel: bool, allowed: Option<&[String]>, prompt: &str) -> Constraint {
        let tools = tools();
        let wanted = Wanted { tools: &tools, choice, allowed, parallel, json_schema: None, thinking: true };
        constraint(wire, &wanted, prompt).unwrap().unwrap()
    }

    fn accepts(constraint: &Constraint, text: &str) -> bool {
        Arc::new(Grammar::parse(&constraint.grammar, None).unwrap()).check(text).is_ok()
    }

    /// What the grammar lets through, the reader reads: the calls of `text`, by name.
    fn read_names(wire: &Wire, text: &str) -> Vec<String> {
        let asked = Asked { tools: true, apart: true, ..Asked::default() };
        read_reply(wire, &asked, "", text).unwrap().calls.into_iter().map(|call| call.name).collect()
    }

    #[test]
    fn marks_in_angle_and_square_brackets_are_found() {
        assert_eq!(marks_in("<tool_call>\n{\"name\": "), ["<tool_call>"]);
        assert_eq!(marks_in("[TOOL_CALLS]get[ARGS]"), ["[TOOL_CALLS]", "[ARGS]"]);
        assert_eq!(marks_in("[/THINK] [[THINK]"), ["[/THINK]", "[THINK]"]);
        assert_eq!(marks_in("a < b [{\"x\": [1, 2]}] [a] [] <> [NOT ONE] <|end|>"), ["<|end|>"]);
    }

    #[test]
    fn a_free_choice_is_held_from_the_word_that_opens_a_call() {
        let wire = wire(TAGGED_JSON);
        let one = held(&wire, Choice::Auto, false, None, "");
        assert!(one.lazy);
        assert_eq!(one.triggers, [Trigger::Word("[call]".into())]);
        let call = "[call]{\"name\": \"weather\", \"arguments\": {\"city\": \"Oslo\", \"days\": 2}}[/call]";
        assert!(accepts(&one, call));
        assert_eq!(read_names(&wire, call), ["weather"]);
        // The tool's schema is kept: a tool that was not given, an argument that is missing, a number as a string.
        assert!(!accepts(&one, "[call]{\"name\": \"forecast\", \"arguments\": {\"city\": \"Oslo\"}}[/call]"));
        assert!(!accepts(&one, "[call]{\"name\": \"weather\", \"arguments\": {\"days\": 2}}[/call]"));
        assert!(!accepts(
            &one,
            "[call]{\"name\": \"weather\", \"arguments\": {\"city\": \"Oslo\", \"days\": \"2\"}}[/call]"
        ));
        // A second call only where several are allowed.
        let two = format!("{call}[call]{{\"name\": \"lookup\", \"arguments\": {{\"q\": \"rain\"}}}}[/call]");
        assert!(!accepts(&one, &two));
        assert!(accepts(&held(&wire, Choice::Auto, true, None, ""), &two));
        assert_eq!(read_names(&wire, &two), ["weather", "lookup"]);
        // Only the tools the request allowed.
        let only = ["lookup".to_string()];
        assert!(!accepts(&held(&wire, Choice::Auto, false, Some(&only), ""), call));
    }

    #[test]
    fn a_call_that_must_come_is_held_from_the_first_character() {
        let wire = wire(WITH_REASONING);
        let must = held(&wire, Choice::Required, false, None, "<<assistant>>");
        assert!(!must.lazy);
        let call = "[call]{\"name\": \"lookup\", \"arguments\": {\"q\": \"rain\"}}[/call]";
        // After the prompt: reasoning or none, any text, then the call. Not an answer alone.
        assert!(accepts(&must, &format!("<<assistant>>[why]It asks.[so]\nLet me look.\n{call}")));
        assert!(accepts(&must, &format!("<<assistant>>{call}")));
        assert!(!accepts(&must, "<<assistant>>It is sunny."));
        assert!(!accepts(&must, call), "the prompt comes first");
    }

    #[test]
    fn arguments_written_one_by_one_follow_the_schema() {
        let wire = wire(ELEMENTS);
        let must = held(&wire, Choice::Required, false, None, "");
        let call = "<do name=\"weather\">\n<arg key=\"city\" text=\"yes\">Oslo</arg>\n<arg key=\"days\" text=\"no\">2</arg>\n</do>\n";
        assert!(accepts(&must, call));
        assert_eq!(read_names(&wire, call), ["weather"]);
        // An argument that need not be given may be left out; one that must be given may not.
        assert!(accepts(&must, "<do name=\"weather\">\n<arg key=\"city\" text=\"yes\">Oslo</arg>\n</do>\n"));
        assert!(!accepts(&must, "<do name=\"weather\">\n<arg key=\"days\" text=\"no\">2</arg>\n</do>\n"));
        // The kind of a value is the schema's: a whole number is not written as text, nor as a word.
        assert!(!accepts(
            &must,
            "<do name=\"weather\">\n<arg key=\"city\" text=\"yes\">Oslo</arg>\n<arg key=\"days\" text=\"yes\">2</arg>\n</do>\n"
        ));
        assert!(!accepts(
            &must,
            "<do name=\"weather\">\n<arg key=\"city\" text=\"yes\">Oslo</arg>\n<arg key=\"days\" text=\"no\">two</arg>\n</do>\n"
        ));
    }

    #[test]
    fn literals_are_held_to_where_they_close_and_to_the_templates_order() {
        let wire = wire(LITERALS);
        assert!(wire.calls.as_ref().unwrap().sorted);
        let tools = json!([
            {"type": "function", "function": {"name": "add", "parameters": {"type": "object", "required": ["event"], "properties": {
                "place": {"type": "string"}, "event": {"type": "object", "properties": {"title": {"type": "string"}, "hour": {"type": "integer"}}},
                "guests": {"type": "array"}, "all": {"type": "boolean"}}}}},
            {"type": "function", "function": {"name": "items", "parameters": {"type": "object", "properties": {}}}},
        ]);
        let wanted = Wanted {
            tools: &tools,
            choice: Choice::Required,
            allowed: None,
            parallel: false,
            json_schema: None,
            thinking: true,
        };
        let must = constraint(&wire, &wanted, "").unwrap().unwrap();
        // Commas, braces and lists inside a value; and `place`, which the schema has first and the model writes last.
        let call = "[go]add{all:true,event:{at:{days:[1,2]},hour:13,title:<q>Lunch, {with} Ana</q>},guests:[<q>Ana</q>,<q>Bo</q>],place:<q>Luigi's</q>}[/go]";
        assert!(accepts(&must, call));
        let asked = Asked { tools: true, apart: true, ..Asked::default() };
        let read = read_reply(&wire, &asked, "", call).unwrap().calls;
        let wanted = json!({"all": true, "event": {"at": {"days": [1, 2]}, "hour": 13, "title": "Lunch, {with} Ana"},
            "guests": ["Ana", "Bo"], "place": "Luigi's"});
        assert_eq!(Value::Object(read[0].arguments.clone()), wanted);
        assert!(accepts(&must, "[go]add{event:{}}[/go]"));
        assert!(accepts(&must, "[go]items{}[/go]"));
        // An object that does not close, a value of another kind, and an argument that must be given and is not.
        assert!(!accepts(&must, "[go]add{event:{hour:13,place:<q>Luigi's</q>}[/go]"));
        assert!(!accepts(&must, "[go]add{event:13}[/go]"));
        assert!(!accepts(&must, "[go]add{place:<q>Luigi's</q>}[/go]"));
        // A template that keeps the order given is held to the schema's.
        assert!(!self::wire(ELEMENTS).calls.unwrap().sorted);
    }

    #[test]
    fn keyword_calls_and_numbered_calls_are_held_too() {
        let keywords = wire(KEYWORDS);
        let must = held(&keywords, Choice::Required, true, None, "");
        assert!(accepts(&must, "CALL[weather(city=\"Oslo\", days=2), lookup(q=\"rain\")]"));
        assert!(!accepts(&must, "CALL[weather(days=2)]"));
        let numbered = wire(NAME_THEN_JSON);
        let must = held(&numbered, Choice::Required, true, None, "");
        let calls =
            "[calls][call 0]fn.weather :: {\"city\": \"Oslo\"}[end][call 1]fn.lookup :: {\"q\": \"rain\"}[end][/calls]";
        assert!(accepts(&must, calls));
        assert_eq!(read_names(&numbered, calls), ["weather", "lookup"]);
    }

    #[test]
    fn an_answer_that_must_be_json_is_held_to_its_schema() {
        let wire = wire(WITH_REASONING);
        let schema = json!({"type": "object", "properties": {"age": {"type": "integer"}}, "required": ["age"]});
        let wanted = Wanted {
            tools: &Value::Null,
            choice: Choice::Auto,
            allowed: None,
            parallel: false,
            json_schema: Some(&schema),
            thinking: true,
        };
        let json = constraint(&wire, &wanted, "<<assistant>>").unwrap().unwrap();
        assert!(!json.lazy);
        assert!(accepts(&json, "<<assistant>>[why]Fill it.[so]\n{\"age\": 36}"));
        assert!(accepts(&json, "<<assistant>>{\"age\": 36}"));
        assert!(!accepts(&json, "<<assistant>>About 36."));
        assert!(!accepts(&json, "<<assistant>>{\"age\": \"36\"}"));
    }

    #[test]
    fn no_reasoning_is_offered_when_it_was_turned_off() {
        let schema = json!({"type": "object", "properties": {"age": {"type": "integer"}}, "required": ["age"]});
        let off = Wanted {
            tools: &Value::Null,
            choice: Choice::Auto,
            allowed: None,
            parallel: false,
            json_schema: Some(&schema),
            thinking: false,
        };
        // A template with a switch for the reasoning: turned off, its prompt has the block closed already.
        let switched = wire(PROMPT_OPENS);
        assert!(switched.layout.switch);
        let prompt = "<<assistant>>\n<ponder>\n\n</ponder>\n\n";
        let held = constraint(&switched, &off, prompt).unwrap().unwrap();
        assert!(accepts(&held, &format!("{prompt}{{\"age\": 36}}")));
        assert!(!accepts(&held, &format!("{prompt}<ponder>Fill it.</ponder>{{\"age\": 36}}")));
        // A prompt that has opened the reasoning itself leaves the model inside it: it may still close it.
        let opened = constraint(&switched, &off, "<<assistant>>\n<ponder>\n").unwrap().unwrap();
        assert!(accepts(&opened, "<<assistant>>\n<ponder>\nFill it.</ponder>{\"age\": 36}"));
        // A template with no switch: the model reasons as it was trained to, whatever the request says.
        let unswitched = wire(WITH_REASONING);
        assert!(!unswitched.layout.switch);
        let held = constraint(&unswitched, &off, "<<assistant>>").unwrap().unwrap();
        assert!(accepts(&held, "<<assistant>>[why]Fill it.[so]\n{\"age\": 36}"));
    }

    #[test]
    fn nothing_is_held_where_nothing_needs_it() {
        let wire = wire(TAGGED_JSON);
        let tools = tools();
        let none = Wanted {
            tools: &tools,
            choice: Choice::None,
            allowed: None,
            parallel: false,
            json_schema: None,
            thinking: true,
        };
        assert_eq!(constraint(&wire, &none, "").unwrap(), None);
        let no_tools = Wanted {
            tools: &Value::Null,
            choice: Choice::Auto,
            allowed: None,
            parallel: false,
            json_schema: None,
            thinking: true,
        };
        assert_eq!(constraint(&wire, &no_tools, "").unwrap(), None);
    }
}

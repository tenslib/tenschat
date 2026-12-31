//! A model's tool-call format, learned from its own chat template.
//!
//! A chat template writes an earlier tool call of the assistant into the conversation the way the model was
//! trained to write one. So the template itself says what the format is, if it is asked the right questions:
//! [`learn`] renders made-up calls (names, keys and values that occur nowhere else), finds them in the text, and
//! takes what stands between them as the format. Nothing here knows any model.
//!
//! ```text
//!   template --learn--> Calls: steps between holes        Start --"<call>"--> Name --"("--> Key --"="--> Text ...
//!   Calls + text --read--> the calls written in the text
//!   template + Calls --check--> calls not used for learning are rendered and read back
//! ```
//!
//! The description is a small automaton. Its nodes are the [`Hole`]s of a call (its name, an argument's key, a
//! value, the arguments as one JSON object, the whole call as one JSON object), and each [`Step`] is the fixed text
//! the model writes between one hole and the next. One JSON value holding the call, a name followed by a JSON
//! object, and a piece of text for each argument are all the same thing here: different holes, different steps.
//!
//! The forms are not written per family of models: each is learned from its template, and one reader takes a
//! reply written in any of them apart into its calls.

// llama.cpp writes a handler for each family of models, chosen by texts in the template's source, and analyses
// the other templates by rendering them; the maintainers check that the calls read here are the same, against
// replies recorded from llama.cpp.

use serde_json::{Map, Value, json};
use tensgrammar::json_schema::{Types, properties};

use crate::{ChatTemplate, SpecialTokens};

pub mod grammar;
pub mod known;
#[cfg(test)]
mod samples;

/// A place in a call where the model writes something of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Hole {
    /// Before the first call.
    Start,
    /// The function's name.
    Name,
    /// The function's name, written a second time.
    NameAgain,
    /// The call's id.
    Id,
    /// An argument's name.
    Key,
    /// An argument's name, written a second time (a closing tag named after it).
    KeyAgain,
    /// An argument's value that is a string, written as text.
    Text,
    /// An argument's value that is not a string: a number, a boolean, an object, a list.
    Other,
    /// All arguments as one JSON object.
    Arguments,
    /// The whole call as one JSON object, which holds the name and the arguments under two keys.
    Call,
    /// After the last call.
    End,
}

/// A part of the fixed text between two holes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    /// Text that is always the same.
    Text(String),
    /// The number of the call, counted from `first`.
    Index {
        /// What the first call is numbered.
        first: usize,
    },
}

/// The fixed text the model writes between one hole and the next.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    /// The hole before the text.
    pub from: Hole,
    /// The text.
    pub marker: Vec<Piece>,
    /// The hole after it.
    pub to: Hole,
}

/// How a string value is written where it stands as text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Strings {
    /// As it is.
    Plain,
    /// With JSON's escapes (`\"`, `\\`, `\n`).
    Json,
    /// As it is, between two marks when it holds characters the form gives a meaning to (XML's CDATA).
    Wrapped {
        /// What stands before such a string.
        open: String,
        /// What stands after it.
        close: String,
    },
}

/// How a model writes its tool calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Calls {
    /// The steps between the holes.
    pub steps: Vec<Step>,
    /// For a call that is one JSON object ([`Hole::Call`]): the keys of the name and of the arguments.
    pub keys: Option<(String, String)>,
    /// For such a call: the object as the template wrote it for the made-up call `FNAMEONE` with the id
    /// `callid001`, which shows the order of its members and what else it holds.
    pub sample: Option<Value>,
    /// How string values are written as text ([`Hole::Text`]).
    pub strings: Strings,
    /// The marks a string stands between where a value is written as a literal (JSON's are `"`), if they are known:
    /// a value that is an object or a list is read with them, and with keys that need no marks.
    pub quotes: Option<(String, String)>,
    /// Whether the template writes arguments listed one by one in the order of their names, whatever order they are given in
    /// (jinja's `dictsort`): the model was then trained to write them so.
    pub sorted: bool,
    /// Whether the template writes a second call when a turn has two.
    pub several: bool,
    /// Whether the template wants the arguments of an earlier call as JSON text, not as an object.
    pub arguments_as_text: bool,
}

/// A call read out of a text.
#[derive(Debug, Clone, PartialEq)]
pub struct ReadCall {
    /// The function's name.
    pub name: String,
    /// The id the model wrote, if the format has one.
    pub id: Option<String>,
    /// The arguments. Of a call that is not whole yet, those read so far.
    pub arguments: Map<String, Value>,
    /// The arguments as JSON text, as far as the model has written them: what a server sends on, piece by piece.
    /// It is the model's own text where the model writes JSON, and is built from the keys and values otherwise.
    pub text: String,
    /// Whether the name is whole (the text has gone on past it).
    pub named: bool,
    /// Whether the call is whole.
    pub whole: bool,
    /// Whether `text` is being built from keys and values.
    listed: bool,
}

impl ReadCall {
    fn begun() -> Self {
        ReadCall {
            name: String::new(),
            id: None,
            arguments: Map::new(),
            text: String::new(),
            named: false,
            whole: false,
            listed: false,
        }
    }

    /// The call is whole: its arguments' text is closed.
    fn close(&mut self) {
        if self.whole {
            return;
        }
        if self.listed {
            self.text.push('}');
        } else if self.text.is_empty() {
            self.text.push_str("{}");
        }
        self.whole = true;
    }

    /// A key begins an argument in the arguments' text.
    fn key(&mut self, key: &str) {
        self.text.push(if self.listed { ',' } else { '{' });
        self.listed = true;
        self.text.push_str(&Value::String(key.to_string()).to_string());
        self.text.push(':');
    }
}

/// Why a template's calls could not be learned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NotLearned {
    /// The template does not write an assistant's earlier calls into the conversation, so it shows nothing of
    /// their form (it may still list the tools).
    NoCallsWritten,
    /// The calls are written, in a form this module cannot describe; the text says what was found.
    NotUnderstood(String),
}

const USER: &str = "USERTEXT7731";
const ANSWER: &str = "ANSWERTEXT4402";
const RESULT: &str = "RESULTTEXT5512";

/// A made-up call.
#[derive(Debug, Clone)]
struct Probe {
    name: &'static str,
    id: &'static str,
    arguments: Value,
}

/// How a conversation is given to the template: templates differ in what they accept.
#[derive(Debug, Clone, Copy)]
struct Variant {
    system: bool,
    arguments_as_text: bool,
    null_content: bool,
    results: bool,
    /// The assistant's turns carry reasoning: some templates refuse a turn without.
    reasoned: bool,
}

fn tools() -> Value {
    let tool = |name: &str, properties: Value| {
        json!({"type": "function", "function": {"name": name, "description": format!("does {name}"),
            "parameters": {"type": "object", "properties": properties}}})
    };
    let text = json!({"type": "string"});
    json!([
        tool(
            "FNAMEONE",
            json!({"KEYAA": text, "KEYBB": text, "KEYCC": text, "KEYNN": {"type": "integer"},
            "KEYTT": {"type": "boolean"}, "KEYOO": {"type": "object"}, "KEYLL": {"type": "array"}})
        ),
        tool("FNAMETWO", json!({"KEYDD": text})),
        tool(
            "weather",
            json!({"city": text, "days": {"type": "integer"}, "metric": {"type": "boolean"}, "note": text})
        ),
        tool("lookup", json!({"q": text})),
    ])
}

fn conversation(variant: Variant, calls: Option<&[Probe]>) -> Value {
    let mut list = Vec::new();
    if variant.system {
        list.push(json!({"role": "system", "content": "SYSTEMTEXT"}));
    }
    list.push(json!({"role": "user", "content": USER}));
    let reasoned = |mut turn: Value| {
        if variant.reasoned {
            turn["reasoning_content"] = json!("EARLIERTHOUGHT61");
        }
        turn
    };
    let Some(calls) = calls else {
        list.push(reasoned(json!({"role": "assistant", "content": ANSWER})));
        return Value::Array(list);
    };
    let written: Vec<Value> = calls
        .iter()
        .map(|call| {
            let arguments = if variant.arguments_as_text {
                Value::String(call.arguments.to_string())
            } else {
                call.arguments.clone()
            };
            json!({"id": call.id, "type": "function", "function": {"name": call.name, "arguments": arguments}})
        })
        .collect();
    let content = if variant.null_content { Value::Null } else { Value::String(String::new()) };
    list.push(reasoned(json!({"role": "assistant", "content": content, "tool_calls": written})));
    if variant.results {
        for call in calls {
            list.push(json!({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": RESULT}));
        }
    }
    Value::Array(list)
}

/// What the template writes for the assistant's turn: the text after the user's, up to the first tool result.
fn turn(
    template: &ChatTemplate,
    special: &SpecialTokens,
    variables: &Map<String, Value>,
    variant: Variant,
    calls: Option<&[Probe]>,
) -> Option<String> {
    let rendered =
        template.render_json(&conversation(variant, calls), Some(&tools()), false, special, variables).ok()?;
    let rest = &rendered[rendered.rfind(USER)? + USER.len()..];
    Some(rest.find(RESULT).map_or(rest, |end| &rest[..end]).to_string())
}

fn common_prefix(a: &str, b: &str) -> usize {
    a.char_indices().zip(b.chars()).take_while(|((_, x), y)| x == y).last().map_or(0, |((i, x), _)| i + x.len_utf8())
}

fn common_suffix(a: &str, b: &str) -> usize {
    a.chars().rev().zip(b.chars().rev()).take_while(|(x, y)| x == y).map(|(x, _)| x.len_utf8()).sum()
}

/// The end (exclusive) of the bracketed value that starts at `open`, counting brackets outside strings; `quotes`
/// are the characters that start and end a string.
fn balanced(text: &str, open: usize, quotes: &[u8]) -> Option<usize> {
    let (mut depth, mut quote, mut escaped) = (0usize, None, false);
    for (at, &byte) in text.as_bytes().iter().enumerate().skip(open) {
        if let Some(mark) = quote {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == mark {
                quote = None;
            }
            continue;
        }
        match byte {
            b'{' | b'[' => depth += 1,
            b'}' | b']' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(at + 1);
                }
            }
            _ if quotes.contains(&byte) => quote = Some(byte),
            _ => {}
        }
    }
    None
}

/// Every JSON object and list in `text[from..to]` that parses, by where it starts.
fn json_values(text: &str, from: usize, to: usize) -> Vec<(usize, usize, Value)> {
    let slice = &text[..to];
    slice[from..]
        .char_indices()
        .filter(|(_, c)| matches!(c, '{' | '['))
        .filter_map(|(at, _)| {
            let end = balanced(slice, from + at, b"\"")?;
            Some((from + at, end, serde_json::from_str(&slice[from + at..end]).ok()?))
        })
        .collect()
}

/// Arguments as an object, whether they were written as one or as JSON text.
fn arguments_of(value: &Value) -> Option<Map<String, Value>> {
    match value {
        Value::Object(map) => Some(map.clone()),
        Value::String(text) => serde_json::from_str::<Value>(text).ok()?.as_object().cloned(),
        _ => None,
    }
}

/// The keys under which `value`, or an object inside it, holds this name and these arguments.
fn call_keys(value: &Value, name: &str, arguments: &Value) -> Option<(String, String)> {
    match value {
        Value::Object(map) => {
            let named = map.iter().find(|(_, v)| v.as_str() == Some(name)).map(|(k, _)| k.clone());
            let given = map
                .iter()
                .find(|(_, v)| arguments_of(v).map(Value::Object).as_ref() == Some(arguments))
                .map(|(k, _)| k.clone());
            named.zip(given).or_else(|| map.values().find_map(|v| call_keys(v, name, arguments)))
        }
        Value::Array(list) => list.iter().find_map(|v| call_keys(v, name, arguments)),
        _ => None,
    }
}

/// A hole found in a rendering.
#[derive(Debug, Clone, Copy)]
struct Found {
    hole: Hole,
    start: usize,
    end: usize,
    /// Which call of the turn it belongs to.
    call: usize,
}

/// The holes of one call, and the keys of the name and the arguments when the call is one JSON object.
type Located = (Vec<Found>, Option<(String, String)>);

/// The forms a value that is not a string may be written in: JSON's, then Python's.
fn written_forms(value: &Value) -> Vec<String> {
    match value {
        Value::Bool(true) => vec!["true".into(), "True".into()],
        Value::Bool(false) => vec!["false".into(), "False".into()],
        Value::Null => vec!["null".into(), "None".into()],
        other => vec![other.to_string()],
    }
}

/// Finds one probe call in `body[from..limit]`: its holes in the order they stand, and the keys of a JSON call.
fn locate(
    body: &str,
    from: usize,
    limit: usize,
    probe: &Probe,
    call: usize,
    others: &[&str],
    listed: bool,
) -> Result<Located, String> {
    let found = |hole, start, end| Found { hole, start, end, call };
    let find = |needle: &str, at: usize| body[at..limit].find(needle).map(|i| at + i);
    // One JSON object that holds the name and the arguments, and no other call.
    for (start, end, value) in json_values(body, from, limit) {
        if !value.is_object() || others.iter().any(|other| body[start..end].contains(other)) {
            continue;
        }
        if let Some(keys) = call_keys(&value, probe.name, &probe.arguments) {
            let mut holes = vec![found(Hole::Call, start, end)];
            if let Some(before) = body[from..start].find(probe.name) {
                holes.insert(0, found(Hole::NameAgain, from + before, from + before + probe.name.len()));
            }
            return Ok((holes, Some(keys)));
        }
    }
    let name = find(probe.name, from).ok_or_else(|| format!("the name {} is not written", probe.name))?;
    let mut holes = vec![found(Hole::Name, name, name + probe.name.len())];
    if let Some(id) = find(probe.id, from) {
        holes.push(found(Hole::Id, id, id + probe.id.len()));
    }
    let after_name = name + probe.name.len();
    let arguments = probe.arguments.as_object().expect("probe arguments are objects");
    // Once arguments were seen written one by one, an empty pair of braces is not a JSON object of arguments.
    let whole = (!listed)
        .then(|| json_values(body, after_name, limit).into_iter().find(|(_, _, value)| value == &probe.arguments))
        .flatten();
    if let Some((start, end, _)) = whole {
        holes.push(found(Hole::Arguments, start, end));
    } else {
        // In the order the template writes them: it may sort them.
        let mut ordered = Vec::new();
        for (key, value) in arguments {
            let key_at = find(key, after_name).ok_or_else(|| format!("the key {key} is not written"))?;
            ordered.push((key_at, key, value));
        }
        ordered.sort_by_key(|(key_at, _, _)| *key_at);
        let mut at = after_name;
        for (_, key, value) in ordered {
            let key_at = find(key, at).ok_or_else(|| format!("the key {key} is not written"))?;
            let key_end = key_at + key.len();
            holes.push(found(Hole::Key, key_at, key_end));
            let (hole, start, end) = match value {
                Value::String(text) => {
                    let start = find(text, key_end).ok_or_else(|| format!("the value {text} is not written"))?;
                    (Hole::Text, start, start + text.len())
                }
                Value::Object(_) | Value::Array(_) => {
                    let start = body[key_end..limit]
                        .find(['{', '['])
                        .map(|i| key_end + i)
                        .ok_or("an object value is not written")?;
                    let end = balanced(&body[..limit], start, b"\"'").ok_or("an object value does not close")?;
                    (Hole::Other, start, end)
                }
                other => {
                    let (start, form) = written_forms(other)
                        .into_iter()
                        .filter_map(|form| find(&form, key_end).map(|start| (start, form)))
                        .min_by_key(|(start, _)| *start)
                        .ok_or_else(|| format!("the value {other} is not written"))?;
                    (Hole::Other, start, start + form.len())
                }
            };
            holes.push(found(hole, start, end));
            at = end;
        }
        // A key written again after its value, before the next key.
        let keys: Vec<Found> = holes.iter().copied().filter(|h| h.hole == Hole::Key).collect();
        let values: Vec<Found> = holes.iter().copied().filter(|h| matches!(h.hole, Hole::Text | Hole::Other)).collect();
        for (index, (key, value)) in keys.iter().zip(&values).enumerate() {
            let until = keys.get(index + 1).map_or(limit, |next| next.start);
            if let Some(i) = body[value.end..until].find(&body[key.start..key.end]) {
                holes.push(found(Hole::KeyAgain, value.end + i, value.end + i + key.end - key.start));
            }
        }
    }
    // The name written again, after the first time.
    if let Some(again) = find(probe.name, after_name)
        && !holes.iter().any(|h| h.start <= again && again < h.end)
    {
        holes.push(found(Hole::NameAgain, again, again + probe.name.len()));
    }
    holes.sort_by_key(|h| h.start);
    Ok((holes, None))
}

/// What was seen between two holes in one rendering.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Seen {
    from: Hole,
    text: String,
    to: Hole,
    /// The number of the call the text leads into (of the last call, for the text before the end).
    call: usize,
}

/// One rendering's turn, read as holes and what stands between them.
fn observe(
    body: &str,
    end: usize,
    probes: &[Probe],
    seen: &mut Vec<Seen>,
    keys: &mut Option<(String, String)>,
) -> Result<(), String> {
    let mut holes: Vec<Found> = Vec::new();
    let mut from = 0;
    for (index, probe) in probes.iter().enumerate() {
        let others: Vec<&str> = probes.iter().enumerate().filter(|(i, _)| *i != index).map(|(_, p)| p.name).collect();
        // A call ends where the next one's name, or the object that holds it, begins.
        let limit = probes.get(index + 1).and_then(|next| body[from..end].find(next.name)).map_or(end, |i| from + i);
        let listed = seen.iter().any(|s| s.to == Hole::Key);
        let (found, call_keys) = locate(body, from, limit, probe, index, &others, listed)?;
        if call_keys.is_some() {
            *keys = call_keys;
        }
        from = found.iter().map(|h| h.end).max().unwrap_or(from);
        holes.extend(found);
    }
    let (mut hole, mut at) = (Hole::Start, 0);
    for found in &holes {
        if found.start < at {
            return Err("two holes overlap".into());
        }
        seen.push(Seen { from: hole, text: body[at..found.start].to_string(), to: found.hole, call: found.call });
        (hole, at) = (found.hole, found.end);
    }
    seen.push(Seen { from: hole, text: body[at..end].to_string(), to: Hole::End, call: probes.len() - 1 });
    Ok(())
}

/// The steps that say what was seen: one for texts that are the same, one with a call number in it for texts that
/// differ by that number alone, and otherwise each text as a step of its own.
fn steps_of(seen: &[Seen]) -> Vec<Step> {
    let mut steps: Vec<Step> = Vec::new();
    let mut pairs: Vec<(Hole, Hole)> = seen.iter().map(|s| (s.from, s.to)).collect();
    pairs.sort_unstable();
    pairs.dedup();
    for (from, to) in pairs {
        let group: Vec<&Seen> = seen.iter().filter(|s| s.from == from && s.to == to).collect();
        let mut texts: Vec<&str> = group.iter().map(|s| s.text.as_str()).collect();
        texts.sort_unstable();
        texts.dedup();
        if texts.len() > 1
            && let Some(marker) = numbered(&group)
        {
            steps.push(Step { from, marker, to });
            continue;
        }
        steps.extend(texts.into_iter().map(|text| Step { from, marker: vec![Piece::Text(text.to_string())], to }));
    }
    number_openers(seen, &mut steps);
    complete_values(&mut steps);
    steps
}

/// A text cut into its digit runs and the characters between them, from its end.
fn pieces_from_end(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut end = text.len();
    while end > 0 {
        let digits = text[..end].bytes().rev().take_while(u8::is_ascii_digit).count();
        let start =
            if digits > 0 { end - digits } else { text[..end].char_indices().next_back().map_or(0, |(i, _)| i) };
        pieces.push(&text[start..end]);
        end = start;
    }
    pieces
}

/// A call's number in what opens it. The first call is opened after the start and the later ones after another
/// call, so the two texts are different steps; where they end alike but for a number that counts the calls, that
/// number becomes an [`Piece::Index`] in both.
fn number_openers(seen: &[Seen], steps: &mut [Step]) {
    let is_number = |piece: &str| piece.bytes().all(|b| b.is_ascii_digit());
    for first in seen.iter().filter(|s| s.from == Hole::Start) {
        for later in seen.iter().filter(|s| s.from != Hole::Start && s.to == first.to && s.call > first.call) {
            let (a, b) = (pieces_from_end(&first.text), pieces_from_end(&later.text));
            // The pieces the two share at their ends, and the first number among them that counts the calls.
            let shared = a.iter().zip(&b).take_while(|(x, y)| x == y || (is_number(x) && is_number(y))).count();
            let counted = a.iter().zip(&b).take(shared).position(|(x, y)| {
                let (Ok(x), Ok(y)) = (x.parse::<usize>(), y.parse::<usize>()) else { return false };
                is_number(&x.to_string())
                    && x.checked_sub(first.call).is_some_and(|base| y.checked_sub(later.call) == Some(base))
            });
            let Some(at) = counted else { continue };
            let base = a[at].parse::<usize>().expect("a number") - first.call;
            for (text, pieces) in [(&first.text, &a), (&later.text, &b)] {
                let after: usize = pieces[..at].iter().map(|piece| piece.len()).sum();
                let before = text.len() - after - pieces[at].len();
                let marker = vec![
                    Piece::Text(text[..before].to_string()),
                    Piece::Index { first: base },
                    Piece::Text(text[text.len() - after..].to_string()),
                ];
                for step in
                    steps.iter_mut().filter(|step| step.to == first.to && step.marker == [Piece::Text(text.clone())])
                {
                    step.marker.clone_from(&marker);
                }
            }
        }
    }
}

/// What follows a value does not depend on what the value is, but for the quote that closes a string. The probes
/// do not put every kind of value in every place, so the steps seen after one kind are given to the other.
fn complete_values(steps: &mut Vec<Step>) {
    let text_of = |step: &Step| match step.marker.as_slice() {
        [Piece::Text(text)] => Some(text.clone()),
        _ => None,
    };
    let after =
        |steps: &[Step], from: Hole, to: Hole| steps.iter().find(|s| s.from == from && s.to == to).and_then(text_of);
    // The closing quote: what a string's ending has in front of any other value's.
    let (Some(text), Some(other)) = (after(steps, Hole::Text, Hole::Key), after(steps, Hole::Other, Hole::Key)) else {
        return;
    };
    let Some(quote) = text.strip_suffix(other.as_str()).map(str::to_string) else { return };
    for to in [Hole::Name, Hole::Id, Hole::KeyAgain, Hole::End] {
        let (as_text, as_other): (Vec<String>, Vec<String>) = (
            steps.iter().filter(|s| s.from == Hole::Text && s.to == to).filter_map(text_of).collect(),
            steps.iter().filter(|s| s.from == Hole::Other && s.to == to).filter_map(text_of).collect(),
        );
        for seen in &as_text {
            if let Some(rest) = seen.strip_prefix(quote.as_str()).filter(|rest| !as_other.iter().any(|o| o == rest)) {
                steps.push(Step { from: Hole::Other, marker: vec![Piece::Text(rest.to_string())], to });
            }
        }
        for seen in as_other.iter().filter(|seen| !as_text.iter().any(|t| t == &format!("{quote}{seen}"))) {
            steps.push(Step { from: Hole::Text, marker: vec![Piece::Text(format!("{quote}{seen}"))], to });
        }
    }
}

/// The marker with a call number that gives every text of the group, if there is one.
fn numbered(group: &[&Seen]) -> Option<Vec<Piece>> {
    let (a, b) = (group.first()?, group.iter().find(|s| s.call != group[0].call)?);
    let mut prefix = common_prefix(&a.text, &b.text);
    while prefix > 0 && a.text.as_bytes()[prefix - 1].is_ascii_digit() {
        prefix -= 1;
    }
    let digits = |text: &str| text[prefix..].bytes().take_while(u8::is_ascii_digit).count();
    let (da, db) = (digits(&a.text), digits(&b.text));
    let (na, nb) =
        (a.text[prefix..prefix + da].parse::<usize>().ok()?, b.text[prefix..prefix + db].parse::<usize>().ok()?);
    let first = na.checked_sub(a.call)?;
    if nb.checked_sub(b.call)? != first || a.text[prefix + da..] != b.text[prefix + db..] {
        return None;
    }
    let marker = vec![
        Piece::Text(a.text[..prefix].to_string()),
        Piece::Index { first },
        Piece::Text(a.text[prefix + da..].to_string()),
    ];
    group.iter().all(|s| written(&marker, s.call) == s.text).then_some(marker)
}

/// A marker as it is written for the call numbered `call`.
fn written(marker: &[Piece], call: usize) -> String {
    marker
        .iter()
        .map(|piece| match piece {
            Piece::Text(text) => text.clone(),
            Piece::Index { first } => (first + call).to_string(),
        })
        .collect()
}

/// How much of `text` a fixed text takes at its start. White space is not held to the letter: where the fixed
/// text has some, the reply may have any amount or none (a model does not always break its lines as its template
/// does); a fixed text that is white space alone needs some.
fn fixed_taken(fixed: &str, text: &str) -> Option<usize> {
    let blank = |from: &str| from.len() - from.trim_start().len();
    if fixed.trim().is_empty() {
        return if fixed.is_empty() { Some(0) } else { Some(blank(text)).filter(|&n| n > 0) };
    }
    let mut at = 0;
    for (index, word) in fixed.split_whitespace().enumerate() {
        if index > 0 || fixed.starts_with(char::is_whitespace) {
            at += blank(&text[at..]);
        }
        at += text[at..].starts_with(word).then_some(word.len())?;
    }
    if fixed.ends_with(char::is_whitespace) {
        at += blank(&text[at..]);
    }
    Some(at)
}

/// How much of `text` a marker takes at its start, whatever number stands where one belongs.
fn taken(marker: &[Piece], text: &str) -> Option<usize> {
    let mut at = 0;
    for piece in marker {
        match piece {
            Piece::Text(fixed) => at += fixed_taken(fixed, &text[at..])?,
            Piece::Index { .. } => {
                let digits = text[at..].bytes().take_while(u8::is_ascii_digit).count();
                at += (digits > 0).then_some(digits)?;
            }
        }
    }
    Some(at)
}

fn is_empty(marker: &[Piece]) -> bool {
    marker.iter().all(|piece| matches!(piece, Piece::Text(text) if text.is_empty()))
}

/// The ways a conversation is tried, the plainest first; with the arguments as text or not, if that is known.
fn variants(arguments_as_text: Option<bool>) -> Vec<Variant> {
    let mut all = Vec::new();
    for reasoned in [false, true] {
        for arguments_as_text in arguments_as_text.map_or(vec![false, true], |known| vec![known]) {
            for null_content in [false, true] {
                for results in [false, true] {
                    for system in [true, false] {
                        all.push(Variant { system, arguments_as_text, null_content, results, reasoned });
                    }
                }
            }
        }
    }
    all
}

/// Learns how `template` writes tool calls, by rendering made-up calls and reading where they land. `variables`
/// are the request's own for the template: some templates write another form when asked to.
///
/// # Errors
///
/// [`NotLearned`]: the template writes no calls into the conversation, or writes them in a form that is not
/// understood.
pub fn learn(
    template: &ChatTemplate,
    special: &SpecialTokens,
    variables: &Map<String, Value>,
) -> Result<Calls, NotLearned> {
    let mut reason = NotLearned::NoCallsWritten;
    for variant in variants(None) {
        match learn_as(template, special, variables, variant) {
            Ok(calls) => return Ok(calls),
            Err(why @ NotLearned::NotUnderstood(_)) => reason = why,
            Err(NotLearned::NoCallsWritten) => {}
        }
    }
    Err(reason)
}

fn learn_as(
    template: &ChatTemplate,
    special: &SpecialTokens,
    variables: &Map<String, Value>,
    variant: Variant,
) -> Result<Calls, NotLearned> {
    let text = json!({"KEYAA": "VALAA", "KEYBB": "VALBB", "KEYCC": "VALCC"});
    let one = [Probe { name: "FNAMEONE", id: "callid001", arguments: text.clone() }];
    let plain = turn(template, special, variables, variant, None).ok_or(NotLearned::NoCallsWritten)?;
    let first = turn(template, special, variables, variant, Some(&one)).ok_or(NotLearned::NoCallsWritten)?;
    if !first.contains("FNAMEONE") || !first.contains("VALBB") {
        return Err(NotLearned::NoCallsWritten);
    }
    // The assistant's turn begins the same way whatever it says, and ends the same way.
    let mut header = common_prefix(&first, &plain);
    if first[header..].starts_with("FNAMEONE") {
        // A call that begins as an answer does (both are blocks that open alike): what the two share is then part
        // of what opens the call, as far as the prompt for a reply does not write it.
        let user: Vec<Value> = conversation(variant, None)
            .as_array()
            .into_iter()
            .flatten()
            .filter(|m| m["role"] != "assistant")
            .cloned()
            .collect();
        let prompt = template.render_json(&Value::Array(user), Some(&tools()), true, special, variables).ok();
        let prompt = prompt.as_deref().and_then(|p| p.rfind(USER).map(|at| &p[at + USER.len()..])).unwrap_or("");
        header = header.min(common_prefix(&first, prompt));
    }
    let tail = |body: &str| if variant.results { 0 } else { common_suffix(body, &plain[header..]) };
    let mut seen = Vec::new();
    let mut keys = None;
    let mut learn_from = |probes: &[Probe], needed: bool| -> Result<bool, NotLearned> {
        let Some(rendered) = turn(template, special, variables, variant, Some(probes)) else {
            return if needed { Err(NotLearned::NotUnderstood("a probe does not render".into())) } else { Ok(false) };
        };
        if !rendered.is_char_boundary(header) || probes.iter().any(|p| !rendered.contains(p.name)) {
            return if needed {
                Err(NotLearned::NotUnderstood("a probe's call is not written".into()))
            } else {
                Ok(false)
            };
        }
        let body = &rendered[header..];
        let end = body.len() - tail(body);
        match observe(body, end, probes, &mut seen, &mut keys) {
            Ok(()) => Ok(true),
            Err(why) if needed => Err(NotLearned::NotUnderstood(why)),
            Err(_) => Ok(false),
        }
    };
    learn_from(&one, true)?;
    let two = [one[0].clone(), Probe { name: "FNAMETWO", id: "callid002", arguments: json!({"KEYDD": "VALDD"}) }];
    let several = learn_from(&two, false)?;
    // No arguments, and values that are not strings: a template may write these another way, or not at all.
    learn_from(&[Probe { name: "FNAMEONE", id: "callid001", arguments: json!({}) }], false)?;
    let typed = json!({"KEYAA": "VALAA", "KEYNN": 73519, "KEYTT": true, "KEYOO": {"KEYII": "VALII"}, "KEYLL": [73519, 86420], "KEYBB": "VALBB"});
    let typed = [Probe { name: "FNAMEONE", id: "callid001", arguments: typed }];
    learn_from(&typed, false)?;
    // The keys of that call are not given in the order of their names: a template that writes them so has sorted them.
    let sorted = turn(template, special, variables, variant, Some(&typed)).is_some_and(|rendered| {
        let from = rendered.rfind("FNAMEONE").unwrap_or(0);
        let places: Vec<Option<usize>> = ["KEYAA", "KEYBB", "KEYLL", "KEYNN", "KEYOO", "KEYTT"]
            .iter()
            .map(|key| rendered[from..].find(key))
            .collect();
        places.iter().all(Option::is_some) && places.is_sorted()
    });
    let steps = steps_of(&seen);
    for step in &steps {
        // An empty step is read by what follows it, which only a JSON value or the first name can be.
        let unreadable = is_empty(&step.marker)
            && !matches!(step.to, Hole::Arguments | Hole::Call | Hole::End)
            && !(step.from == Hole::Start && step.to == Hole::Name);
        if unreadable {
            return Err(NotLearned::NotUnderstood(format!("nothing stands between {:?} and {:?}", step.from, step.to)));
        }
    }
    // How a string that needs escaping is written where values are text.
    let fixed = |from: Hole, to: Option<Hole>| -> Vec<String> {
        let wanted = steps.iter().filter(|step| step.from == from && to.is_none_or(|to| step.to == to));
        wanted.map(|step| written(&step.marker, 0)).collect()
    };
    let mut strings = Strings::Plain;
    if steps.iter().any(|step| step.to == Hole::Text) {
        let awkward = "VAL\"QQ\\WW<&>";
        let probe = [Probe { name: "FNAMEONE", id: "callid001", arguments: json!({"KEYAA": awkward}) }];
        if let Some(rendered) = turn(template, special, variables, variant, Some(&probe)) {
            let escaped = serde_json::to_string(awkward).expect("a string");
            if let (Some(at), Some(key)) = (rendered.find(awkward), rendered.find("KEYAA")) {
                // Written as it is: between marks that a plain string does not have?
                let (before, after) = (&rendered[(key + 5).min(at)..at], &rendered[at + awkward.len()..]);
                let open = fixed(Hole::Key, Some(Hole::Text))
                    .iter()
                    .find_map(|mark| before.strip_prefix(mark.as_str()).map(str::to_string));
                let close = fixed(Hole::Text, None)
                    .iter()
                    .filter_map(|mark| after.find(mark.as_str()))
                    .min()
                    .map(|end| after[..end].to_string());
                if let (Some(open), Some(close)) = (open, close)
                    && !open.is_empty()
                    && !close.is_empty()
                {
                    strings = Strings::Wrapped { open, close };
                }
            } else if rendered.contains(&escaped[1..escaped.len() - 1]) {
                strings = Strings::Json;
            }
        }
    }
    // The marks around a string where values are literals: what a string has more than another value, on each side.
    let quotes = fixed(Hole::Key, Some(Hole::Text)).iter().find_map(|text| {
        let open = fixed(Hole::Key, Some(Hole::Other))
            .iter()
            .find_map(|other| text.strip_prefix(other.as_str()).map(str::to_string))?;
        let close = fixed(Hole::Text, Some(Hole::Key)).iter().find_map(|text| {
            fixed(Hole::Other, Some(Hole::Key))
                .iter()
                .find_map(|other| text.strip_suffix(other.as_str()).map(str::to_string))
        })?;
        (!open.is_empty() && !close.is_empty()).then_some((open, close))
    });
    // The call as one JSON object, as the template wrote it for the first probe.
    let sample = keys.as_ref().and_then(|_| {
        let body = &first[header..];
        let objects = json_values(body, 0, body.len()).into_iter().filter(|(_, _, value)| value.is_object());
        objects.map(|(_, _, value)| value).find(|value| call_keys(value, "FNAMEONE", &text).is_some())
    });
    Ok(Calls { steps, keys, sample, strings, quotes, sorted, several, arguments_as_text: variant.arguments_as_text })
}

/// Reads the calls written in `text`: a reply from where the model begins it, or a rendered turn after its header.
///
/// # Errors
///
/// A text that does not go on as any step of `calls` allows.
pub fn read(calls: &Calls, text: &str) -> Result<Vec<ReadCall>, String> {
    read_from(calls, text, false, None).map(|(read, _)| read)
}

/// A step found in a text: where it begins, how much of the text it takes, and whether it is there whole.
type Reached<'s> = (usize, usize, &'s Step, bool);

/// The first of `steps` in `text` from `at` on (at `at` itself with `here`): the one that begins earliest, and of
/// two at one place the longer. A mark is looked for by its first word, not by trying every place, so that a long
/// text costs little. A mark that has only begun where the text stops counts when no whole one begins before it;
/// in a reply that may go on (`partial`) also against a whole one at the same place, as the longer may yet come.
fn first_step<'s>(
    text: &str,
    at: usize,
    steps: &[&'s Step],
    partial: bool,
    here: bool,
    fits: &dyn Fn(&Step, usize) -> bool,
) -> Option<Reached<'s>> {
    let mut best: Option<Reached<'s>> = None;
    let better = |best: &Option<Reached<'s>>, start: usize, length: usize| {
        best.is_none_or(|(place, taken, _, _)| start < place || (start == place && length > taken))
    };
    for &step in steps {
        let limit = if here { at } else { best.map_or(text.len(), |(place, _, _, _)| place) };
        let first = match step.marker.first() {
            Some(Piece::Text(first)) => first.as_str(),
            _ => "",
        };
        if let Some(word) = first.split_whitespace().next() {
            // By its first word: each place the word stands is tried, until one fits or the limit is passed.
            let mut cursor = at;
            while let Some(found) = text[cursor..].find(word) {
                let place = cursor + found;
                let start =
                    if first.starts_with(char::is_whitespace) { at + text[at..place].trim_end().len() } else { place };
                if start > limit {
                    break;
                }
                if let Some(length) = taken(&step.marker, &text[start..]).filter(|&length| fits(step, start + length)) {
                    if better(&best, start, length) {
                        best = Some((start, length, step, true));
                    }
                    break;
                }
                cursor = place + word.chars().next().map_or(1, char::len_utf8);
            }
        } else if is_empty(&step.marker) {
            // Nothing to look for: what follows it says where it is.
            let place = if matches!(step.to, Hole::Arguments | Hole::Call) {
                let mut cursor = at;
                loop {
                    match text[cursor..].find(['{', '[']).map(|found| cursor + found) {
                        Some(place) if place <= limit && !fits(step, place) => cursor = place + 1,
                        other => break other,
                    }
                }
            } else {
                Some(at).filter(|&place| fits(step, place))
            };
            if let Some(place) = place.filter(|&place| place <= limit && better(&best, place, 0)) {
                best = Some((place, 0, step, true));
            }
        } else {
            // White space alone, or a number first: every place is tried.
            let found = (at..=limit).filter(|&place| text.is_char_boundary(place)).find_map(|place| {
                let length = taken(&step.marker, &text[place..]).filter(|&length| fits(step, place + length))?;
                Some((place, length))
            });
            if let Some((place, length)) = found.filter(|&(place, length)| better(&best, place, length)) {
                best = Some((place, length, step, true));
            }
        }
    }
    // A mark that has only begun, where the text stops: only the end of the text can hold one.
    let written: Vec<(&Step, Vec<String>)> =
        steps.iter().map(|&step| (step, (0..3).map(|call| self::written(&step.marker, call)).collect())).collect();
    let longest = written.iter().flat_map(|(_, texts)| texts.iter().map(String::len)).max().unwrap_or(0);
    let tail = if here { at } else { at.max(text.len().saturating_sub(longest)) };
    let begun = (tail..text.len())
        .take(if here { 1 } else { usize::MAX })
        .filter(|&place| text.is_char_boundary(place))
        .find_map(|place| {
            let rest = &text[place..];
            let (step, _) = written.iter().find(|(step, texts)| {
                taken(&step.marker, rest).is_none() && texts.iter().any(|text| text.starts_with(rest))
            })?;
            Some((place, rest.len(), *step, false))
        });
    match (best, begun) {
        (Some(whole), Some(begun)) => {
            // Where both begin at one place, the one that says more of the text: a whole reply may stop inside what its
            // template writes after a call (`{}[end]` of `{}[end][result]`), which is no `{` of a first argument.
            let further = begun.0 == whole.0 && (partial || begun.1 > whole.1);
            Some(if begun.0 < whole.0 || further { begun } else { whole })
        }
        (whole, begun) => whole.or(begun),
    }
}

/// The calls of `text`, and where the first one begins (the start of what opens it). With `partial` the text may
/// stop anywhere: what is there is read, and the last call may not be whole.
fn read_from(
    calls: &Calls,
    text: &str,
    partial: bool,
    tools: Option<&Value>,
) -> Result<(Vec<ReadCall>, Option<usize>), String> {
    let mut from = 0;
    loop {
        let (mut read, mut began) = (Vec::new(), None);
        match read_once(calls, text, from, partial, tools, &mut read, &mut began) {
            Ok(()) => return Ok((read, began)),
            // What opens a call may also open something else (a block of another kind): if not even a name was
            // read, the next place is tried.
            Err(why) => {
                match began.filter(|&began| began < text.len() && read.first().is_none_or(|call| !call.named)) {
                    Some(began) => {
                        from = (began + 1..=text.len()).find(|&i| text.is_char_boundary(i)).unwrap_or(text.len())
                    }
                    None => return Err(why),
                }
            }
        }
    }
}

/// Reads from `from` on, into `read`; `began` is where the first call's opening stands.
fn read_once(
    calls: &Calls,
    text: &str,
    from: usize,
    partial: bool,
    tools: Option<&Value>,
    read: &mut Vec<ReadCall>,
    began: &mut Option<usize>,
) -> Result<(), String> {
    let mut key = String::new();
    let (mut hole, mut at) = (Hole::Start, from);
    let ahead = |c: char| matches!(c, '{' | '[');
    loop {
        let steps: Vec<&Step> = calls.steps.iter().filter(|step| step.from == hole).collect();
        let fits = |step: &Step, after: usize| match step.to {
            // Text may hold a brace: a call begins only where a JSON value with a name stands, or, in a text that
            // may stop anywhere, where one may yet come to stand.
            Hole::Call if hole == Hole::Start => match (balanced(text, after, b"\""), &calls.keys) {
                (Some(end), Some((name, arguments))) => {
                    let mut found = Vec::new();
                    if let Ok(value) = serde_json::from_str::<Value>(&text[after..end]) {
                        collect(&value, name, arguments, &mut found);
                    }
                    !found.is_empty()
                }
                // Not there yet, or not closed yet: in a reply that may go on it may still be a call.
                (None, Some(_)) => partial && (after == text.len() || text[after..].starts_with('{')),
                _ => false,
            },
            Hole::Arguments | Hole::Call => text[after..].starts_with(ahead) || (partial && after == text.len()),
            _ => true,
        };
        // A hole's own text runs until a step from it begins; a JSON value has its step right where it stands.
        let here =
            matches!(hole, Hole::Arguments | Hole::Call) || (hole == Hole::Other && text[at..].starts_with(ahead));
        let found = first_step(text, at, &steps, partial, here, &fits);
        let Some((start, length, step, whole)) = found else {
            // A reply may stop after a whole call without what a template writes after it.
            let rest_is_blank = text[at..].trim().is_empty();
            return if hole == Hole::Start || partial {
                Ok(())
            } else if rest_is_blank && steps.iter().any(|s| s.to == Hole::End) {
                read.last_mut().into_iter().for_each(ReadCall::close);
                Ok(())
            } else {
                Err(format!("after {hole:?} at {at}: none of {} steps follows", steps.len()))
            };
        };
        if hole == Hole::Start {
            *began = Some(start);
        }
        if !whole {
            // The text stops inside a mark: there is nothing more to read. In a whole reply, the mark after a
            // call's last part closes the call all the same.
            if !partial
                && matches!(hole, Hole::Text | Hole::Other | Hole::KeyAgain | Hole::Arguments | Hole::Call | Hole::Name)
            {
                if hole == Hole::Name {
                    let call = read.last_mut().ok_or("a name without a call")?;
                    call.name = text[at..start].trim().to_string();
                    call.named = true;
                }
                if matches!(step.to, Hole::End | Hole::Name | Hole::NameAgain | Hole::Id | Hole::Call) {
                    read.last_mut().into_iter().for_each(ReadCall::close);
                }
            }
            return Ok(());
        }
        let own = &text[at..start];
        match hole {
            Hole::Name => {
                let call = read.last_mut().ok_or("a name without a call")?;
                call.name = own.trim().to_string();
                call.named = true;
            }
            Hole::Id => read.last_mut().ok_or("an id without a call")?.id = Some(own.to_string()),
            Hole::Key => {
                key = own.trim().to_string();
                read.last_mut().ok_or("a key without a call")?.key(&key);
            }
            _ => {}
        }
        at = start + length;
        let before = hole;
        hole = step.to;
        // Where a string and any other value are led into by the same text, the value is read as text and says
        // what it is by how it reads.
        let either = matches!(hole, Hole::Text | Hole::Other)
            && steps.iter().any(|other| {
                other.marker == step.marker && other.to != hole && matches!(other.to, Hole::Text | Hole::Other)
            });
        // Where the form does not tell, the tool's schema does: a string is text whatever it looks like, and what
        // cannot be a string is read as a value.
        let kinds = if either {
            tools.and_then(|tools| kinds_of(tools, read.last().map_or("", |call| call.name.as_str()), &key))
        } else {
            None
        };
        let (as_text, as_value) = (
            either && kinds.is_some_and(|kinds| kinds.is_only(Types::STRING)),
            kinds.is_some_and(|kinds| !kinds.has(Types::STRING)),
        );
        if either {
            hole = Hole::Text;
        }
        let either = either && !as_text;
        // A step out of a call's last part closes the call: to the end, or to what begins the next call.
        let begins = |call: &ReadCall| call.named || call.whole;
        let next_call = match hole {
            Hole::End => true,
            Hole::Name | Hole::Call => read.last().is_some_and(begins),
            Hole::NameAgain | Hole::Id => {
                read.last().is_some_and(begins)
                    && !matches!(before, Hole::Name | Hole::NameAgain | Hole::Id | Hole::Start)
            }
            _ => false,
        };
        if next_call {
            read.last_mut().into_iter().for_each(ReadCall::close);
        }
        match hole {
            Hole::End => return Ok(()),
            Hole::Name | Hole::Id if read.last().is_none_or(|call| call.whole) => read.push(ReadCall::begun()),
            Hole::Text | Hole::Other => {
                // The value is read here: it ends where the next step begins.
                let next: Vec<&Step> = calls.steps.iter().filter(|s| s.from == hole).collect();
                let bracketed = hole == Hole::Other && text[at..].starts_with(ahead);
                // Where a mark has only begun at the end of a reply that goes on, the value may still go on too
                // (`Os<` may become `Os<lo`): the value is not ended there, and what may be the mark is held back.
                let mut held_from = None;
                let end = if bracketed {
                    balanced(text, at, b"\"'")
                } else {
                    // Where the next step begins; a step with no text of its own lets the value run to the end.
                    let marked: Vec<&Step> = next.iter().copied().filter(|step| !is_empty(&step.marker)).collect();
                    match first_step(text, at, &marked, false, false, &|_, _| true) {
                        Some((place, _, _, false)) if partial => {
                            held_from = Some(place);
                            None
                        }
                        found => found
                            .map(|(place, _, _, _)| place)
                            .or_else(|| (marked.len() < next.len()).then_some(text.len())),
                    }
                };
                let Some(end) = end else {
                    if !partial {
                        return Err(if bracketed { "a value does not close" } else { "a value does not end" }.into());
                    }
                    // Not whole yet. A string's beginning is passed on; anything else waits until it is whole.
                    let call = read.last_mut().ok_or("a value without a call")?;
                    if hole == Hole::Text && !either {
                        let begun = match &calls.strings {
                            Strings::Wrapped { open, close } => {
                                let inner = text[at..].strip_prefix(open.as_str()).unwrap_or(&text[at..]);
                                let held = (1..=close.len().min(inner.len()))
                                    .rev()
                                    .find(|&n| {
                                        inner.is_char_boundary(inner.len() - n)
                                            && close.starts_with(&inner[inner.len() - n..])
                                    })
                                    .unwrap_or(0);
                                if open.starts_with(&text[at..]) { "" } else { &inner[..inner.len() - held] }
                            }
                            _ => &text[at..held_from.unwrap_or(text.len())],
                        };
                        let quoted = if calls.strings == Strings::Json {
                            format!("\"{begun}\"")
                        } else {
                            Value::String(begun.to_string()).to_string()
                        };
                        call.text.push_str(&quoted[..quoted.len() - 1]);
                    }
                    return Ok(());
                };
                let raw = &text[at..end];
                let wrapped = matches!(&calls.strings, Strings::Wrapped { open, .. } if raw.starts_with(open.as_str()));
                let call = read.last_mut().ok_or("a value without a call")?;
                let value = if hole == Hole::Text && either && !wrapped {
                    // Not marked as a string: a number, a boolean, an object or a list if it reads as one.
                    Some(value_with(raw, calls.quotes.as_ref()))
                        .filter(|value| as_value || !value.is_string())
                        .unwrap_or_else(|| Value::String(raw.to_string()))
                } else if hole == Hole::Text {
                    match &calls.strings {
                        Strings::Plain => Value::String(raw.to_string()),
                        Strings::Json => serde_json::from_str(&format!("\"{raw}\""))
                            .unwrap_or_else(|_| Value::String(raw.to_string())),
                        Strings::Wrapped { open, close } => {
                            let inner =
                                raw.strip_prefix(open.as_str()).and_then(|rest| rest.strip_suffix(close.as_str()));
                            Value::String(inner.unwrap_or(raw).to_string())
                        }
                    }
                } else {
                    value_with(raw, calls.quotes.as_ref())
                };
                // A string that kept JSON's escapes is passed on as the model wrote it.
                if hole == Hole::Text && !either && calls.strings == Strings::Json {
                    call.text.push_str(&format!("\"{raw}\""));
                } else {
                    call.text.push_str(&value.to_string());
                }
                call.arguments.insert(std::mem::take(&mut key), value);
                at = end;
            }
            Hole::Arguments => {
                if read.last().is_none_or(|call| call.whole) {
                    read.push(ReadCall::begun());
                }
                let call = read.last_mut().ok_or("arguments without a call")?;
                let Some(end) = balanced(text, at, b"\"") else {
                    if !partial {
                        return Err("the arguments do not close".into());
                    }
                    call.text = text[at..].to_string();
                    return Ok(());
                };
                let value: Value = serde_json::from_str(&text[at..end]).map_err(|e| format!("the arguments: {e}"))?;
                call.arguments = arguments_of(&value).ok_or("the arguments are not an object")?;
                call.text = match &value {
                    Value::String(inner) => inner.clone(),
                    _ => text[at..end].to_string(),
                };
                at = end;
            }
            Hole::Call => {
                let (name_key, arguments_key) = calls.keys.as_ref().ok_or("no keys for a JSON call")?;
                let end = balanced(text, at, b"\"");
                if end.is_none() && !partial {
                    return Err("the call does not close".into());
                }
                // As far as it is written: the name once whole, the arguments' own text.
                let json = &text[at..end.unwrap_or(text.len())];
                let (name, arguments) = call_so_far(json, name_key, arguments_key);
                let mut call = ReadCall::begun();
                if let Some(name) = name {
                    call.name = name;
                    call.named = true;
                }
                if let Some((start, stop, done)) = arguments {
                    let written = &json[start..stop];
                    call.text = match serde_json::from_str::<Value>(written) {
                        Ok(Value::String(inner)) if done => inner,
                        _ => written.to_string(),
                    };
                }
                let Some(end) = end else {
                    // The arguments are passed on only once the name is known.
                    if !call.named {
                        call.text.clear();
                    }
                    read.push(call);
                    return Ok(());
                };
                let value: Value = serde_json::from_str(json).map_err(|e| format!("the call: {e}"))?;
                let mut whole = Vec::new();
                collect(&value, name_key, arguments_key, &mut whole);
                if let [one] = whole.as_mut_slice() {
                    // The arguments' text is the model's own, if it was found; the call is whole.
                    if call.named && !call.text.is_empty() && serde_json::from_str::<Value>(&call.text).is_ok() {
                        one.text = call.text;
                    }
                }
                read.extend(whole);
                at = end;
            }
            _ => {}
        }
    }
}

/// Where a reply's reasoning stands: between these two texts, the model thinks before it answers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reasoning {
    /// What opens it. A template may write this itself at the end of the prompt, and the reply then begins inside.
    pub open: String,
    /// What closes it.
    pub close: String,
}

/// How a reply is laid out around its calls.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Layout {
    /// The reasoning, where the model writes any that can be told apart.
    pub reasoning: Option<Reasoning>,
    /// What opens the answer, where a model marks it (a channel, a kind of block); empty where it does not.
    pub answer_open: String,
    /// What closes the answer, or ends the turn.
    pub answer_close: String,
    /// What opens the assistant's turn, which some models write again before each part of a reply.
    pub opener: String,
    /// Whether the template has a switch for the reasoning: a prompt with thinking turned off is another prompt
    /// than one with it on. Without one the model reasons as it was trained to, whatever a request says.
    pub switch: bool,
}

/// A reply, read.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Reply {
    /// The reasoning, without what opens and closes it.
    pub reasoning: String,
    /// The answer.
    pub content: String,
    /// The tool calls.
    pub calls: Vec<ReadCall>,
}

/// A tag's name, if `text` ends with an opening tag written plainly (`<name>`).
fn opening_tag(text: &str) -> Option<&str> {
    let name = text.rfind('<').map(|at| &text[at + 1..])?.strip_suffix('>')?;
    let plain =
        !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | ':' | '-' | '|'));
    plain.then_some(name)
}

/// Learns how `template` lays out an assistant's turn: where its reasoning stands (from a turn rendered with
/// reasoning and without; or, when it renders none, from a prompt that ends by opening a tag), what marks the
/// answer, and what opens the turn.
#[must_use]
pub fn learn_layout(template: &ChatTemplate, special: &SpecialTokens, variables: &Map<String, Value>) -> Layout {
    const REASON: &str = "REASONTEXT9034";
    let render = |messages: &Value, prompt: bool, more: &Map<String, Value>| {
        // The request's own variables, then those of the question asked here.
        let all: Map<String, Value> =
            variables.iter().chain(more).map(|(key, value)| (key.clone(), value.clone())).collect();
        let rendered = template.render_json(messages, None, prompt, special, &all).ok()?;
        rendered.rfind(USER).map(|at| rendered[at + USER.len()..].to_string())
    };
    let user = json!({"role": "user", "content": USER});
    let thinking =
        |on: bool| -> Map<String, Value> { std::iter::once(("enable_thinking".to_string(), json!(on))).collect() };
    let none = Map::new();
    // The prompts for a reply: with thinking on, left alone, and off.
    let prompts: Vec<String> = [
        render(&json!([user]), true, &thinking(true)),
        render(&json!([user]), true, &none),
        render(&json!([user]), true, &thinking(false)),
    ]
    .into_iter()
    .flatten()
    .collect();
    // The fields a turn's reasoning may be given in: one named as the tag a prompt opens (a template with several
    // kinds of reasoning writes the kind its prompt opens for that field), then the usual ones.
    let mut fields: Vec<String> = Vec::new();
    for prompt in &prompts {
        if let Some(name) = opening_tag(prompt.trim_end()).and_then(|name| name.rsplit(['|', ':']).next()) {
            fields.push(name.to_string());
        }
    }
    fields.extend(["reasoning_content", "reasoning", "thinking"].map(String::from));
    let with = |field: Option<&str>, reasoning: &str| {
        let mut assistant = json!({"role": "assistant", "content": ANSWER});
        if let Some(field) = field {
            assistant[field] = json!(reasoning);
        }
        render(&json!([user, assistant]), false, &none)
    };
    // A template may refuse a turn without reasoning: an empty one is then given.
    let Some(plain) = with(None, "").or_else(|| fields.iter().find_map(|field| with(Some(field), ""))) else {
        return Layout::default();
    };
    let Some(answer_at) = plain.find(ANSWER) else { return Layout::default() };
    // The assistant's header: what the prompts and a turn all begin with, not cut inside a tag.
    let mut header =
        prompts.iter().fold(answer_at, |length, prompt| length.min(common_prefix(&plain[..length], prompt)));
    if let Some(tag) = plain[..header].rfind('<').filter(|&tag| !plain[tag..header].contains('>')) {
        header = tag;
    }
    let user_end = render(&json!([user]), false, &none).unwrap_or_default();
    let opener = plain[common_prefix(&plain[..header], &user_end)..header].trim().to_string();
    let mut answer_open = plain[header..answer_at].trim();
    // What follows the answer may go on (the next turn's opening): its first mark is what closes the answer.
    let after = plain[answer_at + ANSWER.len()..].trim();
    let mark = after
        .find('>')
        .filter(|_| after.starts_with('<'))
        .map_or(after.len(), |at| at + after[at..].bytes().take_while(|&b| b == b'>').count());
    let answer_close = after[..mark].to_string();

    let mut reasoning = None;
    for field in &fields {
        let Some(turn) = with(Some(field), REASON) else { continue };
        let (Some(reason), Some(answer)) = (turn.find(REASON), turn.find(ANSWER)) else { continue };
        if reason > answer {
            continue;
        }
        let before = turn[..reason].trim_end();
        let between = turn[reason + REASON.len()..answer].trim();
        // What opens the answer, and the turn's opener written again, stand after the close and are not of it;
        // unless nothing would be left, as when a turn without reasoning still writes the closing tag.
        let without = |text: &'_ str, suffix: &str| -> String {
            let rest = text.strip_suffix(suffix).map(str::trim).filter(|rest| !rest.is_empty() && !suffix.is_empty());
            rest.unwrap_or(text).to_string()
        };
        let close = without(&without(between, answer_open), &opener);
        // A closing tag names its opening tag; otherwise the opening is what follows the header.
        let mirrored =
            close.strip_prefix("</").map(|name| format!("<{name}")).filter(|open| before.ends_with(open.as_str()));
        let open = mirrored.unwrap_or_else(|| before[common_prefix(before, &plain[..header])..].trim().to_string());
        if !open.is_empty() && !close.is_empty() {
            reasoning = Some(Reasoning { open, close });
            break;
        }
    }
    if reasoning.is_none() {
        // Not rendered. A prompt that ends by opening a tag shows it, if its closing tag stands in a turn or in
        // another prompt, or if the tag is all the prompt adds to the header.
        for prompt in &prompts {
            let Some(name) = opening_tag(prompt.trim_end()) else { continue };
            let close = format!("</{name}>");
            let closed = plain.contains(&close) || prompts.iter().any(|other| other.contains(&close));
            let always = prompt.get(header..).is_some_and(|rest| rest.trim() == format!("<{name}>"));
            if closed || always {
                reasoning = Some(Reasoning { open: format!("<{name}>"), close });
                break;
            }
        }
    }
    // A turn without reasoning may still write the reasoning's marks before its answer: they are not the answer's.
    if let Some(reasoning) = &reasoning {
        answer_open = answer_open.strip_prefix(reasoning.open.as_str()).unwrap_or(answer_open).trim();
        answer_open = answer_open.strip_prefix(reasoning.close.as_str()).unwrap_or(answer_open).trim();
    }
    let switch = match (render(&json!([user]), true, &thinking(true)), render(&json!([user]), true, &thinking(false))) {
        (Some(on), Some(off)) => on != off,
        _ => false,
    };
    Layout { reasoning, answer_open: answer_open.to_string(), answer_close, opener, switch }
}

/// What a request asked for, as far as reading its reply goes.
#[derive(Debug, Clone, Copy, Default)]
pub struct Asked<'a> {
    /// Whether the request gave tools, so that the reply may hold calls.
    pub tools: bool,
    /// The names of the tools the reply may call (a tool that the request named, or a list it allowed); any of
    /// them when `None`. A call of another is refused, whatever the model's format.
    pub allowed: Option<&'a [String]>,
    /// Whether the reasoning is given apart from the answer. When it is not, the whole reply is the answer, with
    /// the reasoning in it, and nothing else is read.
    pub apart: bool,
    /// Whether the answer must be a JSON value (the request gave a response format).
    pub json: bool,
    /// The request's tools, if the reply is to be read with them: where a model writes an argument's value as
    /// plain text, the tool's schema says whether it is a string or something else.
    pub schemas: Option<&'a Value>,
}

/// Reads a reply: its reasoning, its answer and its tool calls. `prompt` is the text the reply continues (a
/// prompt that ends by opening the reasoning puts the reply's beginning inside it).
///
/// # Errors
///
/// As [`read`]; a call of a tool the request did not allow; an answer that is not JSON when it must be.
pub fn read_reply(wire: &Wire, asked: &Asked<'_>, prompt: &str, text: &str) -> Result<Reply, String> {
    read_reply_as(wire, asked, prompt, text, false)
}

/// [`read_reply`] for a reply that may go on: what is there so far, with nothing that may still change. A name that
/// is not whole, and an answer that must be JSON, are not there yet. ([`Stream`] gives the same as pieces of news.)
///
/// # Errors
///
/// As [`read_reply`], as soon as the text shows it.
pub fn read_reply_so_far(wire: &Wire, asked: &Asked<'_>, prompt: &str, text: &str) -> Result<Reply, String> {
    read_reply_as(wire, asked, prompt, text, true)
}

/// As [`read_reply`]; with `partial`, of a reply that may go on: what is there is read, nothing is said of what
/// may still change, and an answer that must be JSON is kept back until the reply is whole.
fn read_reply_as(wire: &Wire, asked: &Asked<'_>, prompt: &str, text: &str, partial: bool) -> Result<Reply, String> {
    let calls = if asked.tools { wire.calls.as_ref() } else { None };
    // A reply that ends by saying it calls nothing says nothing more than the rest of it.
    let text = match wire.nothing.filter(|_| calls.is_some()) {
        Some(nothing) => text.trim_end().strip_suffix(nothing).map_or(text, str::trim_end),
        None => text,
    };
    let mut reply = read_parts(calls, &wire.layout, asked.apart, prompt, text, partial, asked.schemas)?;
    if let Some(allowed) = asked.allowed
        && let Some(call) = reply.calls.iter().find(|call| call.named && !allowed.contains(&call.name))
    {
        return Err(format!("the reply calls {}, which the request did not allow", call.name));
    }
    if asked.json && asked.apart && partial {
        // Reasoning that has not closed may turn out to be the answer: both wait.
        if wire.layout.reasoning.as_ref().is_none_or(|reasoning| !text.contains(&reasoning.close)) {
            reply.reasoning.clear();
            reply.content.clear();
        } else {
            reply.content = json_so_far(&reply.content).to_string();
        }
    } else if asked.json && asked.apart {
        // A model may put its JSON in a fenced block; the answer is the value alone.
        let unfenced = |text: &'_ str| -> String {
            let text = text.trim();
            let fenced = text.strip_prefix("```").and_then(|rest| rest.strip_suffix("```"));
            fenced.map_or(text, |fenced| fenced.split_once('\n').map_or(fenced, |(_, body)| body).trim()).to_string()
        };
        let mut answer = unfenced(&reply.content);
        // A prompt may open the reasoning although the request turned it off, and the model then answers at once
        // without closing it: a reply that is the JSON asked for, and nothing else, is the answer.
        if answer.is_empty()
            && reply.calls.is_empty()
            && serde_json::from_str::<Value>(&unfenced(&reply.reasoning)).is_ok()
        {
            answer = unfenced(&std::mem::take(&mut reply.reasoning));
        }
        serde_json::from_str::<Value>(&answer).map_err(|why| format!("the answer is not JSON: {why}"))?;
        reply.content = answer;
    }
    Ok(reply)
}

/// As much of an answer that must be JSON as is sure to begin the answer once the reply is whole, which is the
/// value alone: white space at either end is not yet known to be inside it, nor is what may still become a code
/// fence (its opening line, and a closing one that may have begun).
fn json_so_far(content: &str) -> &str {
    const FENCE: &str = "```";
    let content = content.trim_start();
    let body = if content.starts_with(FENCE) {
        match content.split_once('\n') {
            Some((_, body)) => body.trim_start(),
            None => return "",
        }
    } else if FENCE.starts_with(content) {
        return "";
    } else {
        content
    };
    let body = body.trim_end();
    let body = body.strip_suffix(FENCE).unwrap_or(body);
    let body = &body[..body.len() - held(body, &[FENCE])];
    body.trim_end()
}

/// How much of the end of `text` may be the beginning of one of `marks`: in a reply that may go on, that much is
/// not yet known to be text.
fn held(text: &str, marks: &[&str]) -> usize {
    let longest = marks.iter().map(|mark| mark.len()).max().unwrap_or(0).min(text.len());
    (1..=longest)
        .rev()
        .filter(|&n| text.is_char_boundary(text.len() - n))
        .find(|&n| marks.iter().any(|mark| mark.len() > n && mark.starts_with(&text[text.len() - n..])))
        .unwrap_or(0)
}

/// The parts of a reply: [`read_reply`] without what the request asked for beyond them.
fn read_parts(
    calls: Option<&Calls>,
    layout: &Layout,
    apart: bool,
    prompt: &str,
    text: &str,
    partial: bool,
    tools: Option<&Value>,
) -> Result<Reply, String> {
    let mut reply = Reply::default();
    let mut rest = text;
    if !apart {
        // The reasoning stays in the answer, with the opening the prompt wrote, so that the answer shows it whole.
        let opened = layout.reasoning.as_ref().and_then(|reasoning| {
            prompt.rfind(&reasoning.open).filter(|at| prompt[*at..].trim_end() == reasoning.open)
        });
        reply.content = format!("{}{text}", opened.map_or("", |at| &prompt[at..]));
        return Ok(reply);
    }
    // What may begin at the end of a part while the reply goes on: a call, and the marks of the layout.
    let opening: Vec<String> = calls
        .map(|calls| {
            calls.steps.iter().filter(|step| step.from == Hole::Start).map(|step| written(&step.marker, 0)).collect()
        })
        .unwrap_or_default();
    let close = layout.reasoning.as_ref().map_or("", |reasoning| reasoning.close.as_str());
    let mut marks: Vec<&str> = opening.iter().map(String::as_str).collect();
    marks.extend([close, layout.answer_open.as_str(), layout.answer_close.as_str(), layout.opener.as_str()]);
    let trimmed = |part: &'_ str, open_ended: bool| -> String {
        let keep = if partial && open_ended { part.len() - held(part, &marks) } else { part.len() };
        part[..keep].trim().to_string()
    };
    // A part of the reply may begin with the turn's opener again.
    let part = |text: &'_ str| -> usize {
        let blank = text.len() - text.trim_start().len();
        if !layout.opener.is_empty() && text[blank..].starts_with(&layout.opener) {
            blank + layout.opener.len()
        } else {
            0
        }
    };
    let may_become = |text: &'_ str, mark: &str| {
        partial && !mark.is_empty() && mark.len() > text.trim_start().len() && mark.starts_with(text.trim_start())
    };
    if let Some(reasoning) = &layout.reasoning {
        let inside = prompt.trim_end().ends_with(&reasoning.open);
        if !inside && may_become(rest, &reasoning.open) {
            return Ok(reply);
        }
        let body = if inside { Some(rest) } else { rest.trim_start().strip_prefix(reasoning.open.as_str()) };
        if let Some(body) = body {
            // A model may go straight on to a call without closing its reasoning.
            let call = calls.and_then(|calls| read_from(calls, body, partial, tools).ok()).and_then(|(_, began)| began);
            let (end, after) = match (body.find(&reasoning.close), call) {
                (Some(close), Some(call)) if call < close => (call, call),
                (Some(close), _) => (close, close + reasoning.close.len()),
                (None, Some(call)) => (call, call),
                (None, None) => (body.len(), body.len()),
            };
            reply.reasoning = trimmed(&body[..end], end == body.len());
            rest = &body[after..];
        }
    }
    rest = &rest[part(rest)..];
    if may_become(rest, &layout.opener) || may_become(rest, &layout.answer_open) {
        return Ok(reply);
    }
    // An answer that is marked stands before any call, between its marks.
    let lead = rest.trim_start();
    let marked = (!layout.answer_open.is_empty()).then(|| lead.strip_prefix(layout.answer_open.as_str())).flatten();
    let (answer, open_ended, after) = match marked {
        Some(body) => match body.find(&layout.answer_close).filter(|_| !layout.answer_close.is_empty()) {
            Some(end) => (&body[..end], false, Some(&body[end + layout.answer_close.len()..])),
            None => (body, true, None),
        },
        None => ("", false, Some(rest)),
    };
    let mut began = None;
    if let (Some(calls), Some(after)) = (calls, after) {
        let after = &after[part(after)..];
        let (read, at) = read_from(calls, after, partial, tools)?;
        reply.calls = read;
        began = at.map(|at| (after, at));
    }
    if marked.is_some() {
        reply.content = trimmed(answer, open_ended);
        return Ok(reply);
    }
    // Not marked: the answer is what stands before the calls, without an opener left before a call.
    let (after, end) = began.unwrap_or((rest, rest.len()));
    let mut answer = after[..end].trim();
    if !layout.answer_close.is_empty() {
        answer = answer.find(&layout.answer_close).map_or(answer, |at| &answer[..at]);
    }
    if !layout.opener.is_empty() {
        answer = answer.trim_end().strip_suffix(layout.opener.as_str()).unwrap_or(answer);
    }
    reply.content = trimmed(answer, began.is_none());
    Ok(reply)
}

/// A piece of news about a reply that is being generated.
// Only the tests read a reply this way now, to check what `read_reply_so_far` gives as a reply grows; the crate's own
// streaming is `format::ReplyStream`, which reads the reply again with each piece the same way.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Delta {
    /// More of the reasoning.
    Reasoning(String),
    /// More of the answer.
    Content(String),
    /// A tool call: its name and id when it first appears, and more of its arguments' JSON text.
    Call {
        /// Which call of the reply, from 0.
        index: usize,
        /// The function's name, in the call's first piece.
        name: Option<String>,
        /// The id the model wrote, in the call's first piece, if its format has one.
        id: Option<String>,
        /// More of the arguments' text.
        arguments: String,
    },
}

/// A reply read as it is generated: each piece of text gives the news it brings.
///
/// The text so far is read again for each piece, which costs little beside generating it; what was sent is never
/// taken back, because a part is only sent once the text cannot make it anything else.
#[cfg(test)]
#[derive(Debug, Clone)]
pub struct Stream<'a> {
    wire: &'a Wire,
    asked: Asked<'a>,
    prompt: String,
    text: String,
    reasoning: String,
    content: String,
    /// For each call: whether its name was sent, and the arguments' text sent.
    calls: Vec<(bool, String)>,
}

#[cfg(test)]
impl<'a> Stream<'a> {
    /// A reply to the request `asked`, which continues `prompt`.
    #[must_use]
    pub fn new(wire: &'a Wire, asked: Asked<'a>, prompt: &str) -> Self {
        Stream {
            wire,
            asked,
            prompt: prompt.to_string(),
            text: String::new(),
            reasoning: String::new(),
            content: String::new(),
            calls: Vec::new(),
        }
    }

    /// The next piece of the reply (whole characters): the news it brings.
    ///
    /// # Errors
    ///
    /// As [`read_reply`], as soon as the text shows it.
    pub fn feed(&mut self, piece: &str) -> Result<Vec<Delta>, String> {
        self.text.push_str(piece);
        let reply = read_reply_as(self.wire, &self.asked, &self.prompt, &self.text, true)?;
        Ok(self.news(&reply))
    }

    /// The reply is whole: the last news, and the reply as [`read_reply`] gives it.
    ///
    /// # Errors
    ///
    /// As [`read_reply`].
    pub fn finish(&mut self) -> Result<(Vec<Delta>, Reply), String> {
        let reply = read_reply_as(self.wire, &self.asked, &self.prompt, &self.text, false)?;
        Ok((self.news(&reply), reply))
    }

    /// What `reply` has that was not sent yet.
    fn news(&mut self, reply: &Reply) -> Vec<Delta> {
        let mut news = Vec::new();
        let more = |sent: &mut String, now: &str| -> Option<String> {
            let added = now.strip_prefix(sent.as_str()).filter(|added| !added.is_empty())?.to_string();
            sent.push_str(&added);
            Some(added)
        };
        news.extend(more(&mut self.reasoning, &reply.reasoning).map(Delta::Reasoning));
        news.extend(more(&mut self.content, &reply.content).map(Delta::Content));
        for (index, call) in reply.calls.iter().enumerate() {
            if !call.named {
                break;
            }
            if self.calls.len() <= index {
                self.calls.push((false, String::new()));
            }
            let (named, sent) = &mut self.calls[index];
            let arguments = more(sent, &call.text);
            if !*named {
                *named = true;
                news.push(Delta::Call {
                    index,
                    name: Some(call.name.clone()),
                    id: call.id.clone(),
                    arguments: arguments.unwrap_or_default(),
                });
            } else if let Some(arguments) = arguments {
                news.push(Delta::Call { index, name: None, id: None, arguments });
            }
        }
        news
    }
}

/// How a model writes a reply: its calls, and what stands around them.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Wire {
    /// How it writes tool calls, if that is known: every way a call is read by.
    pub calls: Option<Calls>,
    /// The way the model itself writes a call, where that is not the way its template writes an earlier one (a
    /// form written out, [`known`]): a grammar holds a generation to this, while a reply is read either way.
    pub spoken: Option<Calls>,
    /// How the rest of a reply is laid out.
    pub layout: Layout,
    /// The form written out for it ([`known`]), if one applies.
    pub known: Option<&'static str>,
    /// What the model writes to say that it calls nothing, where its form has that (an empty list of calls): read
    /// as nothing, and let through where a call may come.
    pub nothing: Option<&'static str>,
}

/// Everything about a model's replies that its template shows, with a form written out for it where one applies:
/// that form's steps are added to the learned ones, so that a call is read either way.
#[must_use]
pub fn wire_of(template: &ChatTemplate, special: &SpecialTokens, variables: &Map<String, Value>) -> Wire {
    // A learned form that does not read back calls it was not learned from is not used: the reply is then read as
    // text, which is safer than reading calls wrongly.
    let mut wire = Wire {
        calls: learn(template, special, variables)
            .ok()
            .filter(|calls| check(template, special, variables, calls).is_ok()),
        spoken: None,
        layout: learn_layout(template, special, variables),
        known: None,
        nothing: None,
    };
    let user = json!([{"role": "user", "content": USER}]);
    let prompt = template.render_json(&user, Some(&tools()), true, special, variables).unwrap_or_default();
    if let Some(known) = known::of(&prompt) {
        wire.known = Some(known.name);
        wire.nothing = known.nothing;
        for form in known.forms {
            let Some(written) =
                ChatTemplate::new(form).ok().and_then(|form| learn(&form, &SpecialTokens::default(), &Map::new()).ok())
            else {
                continue;
            };
            // The first form written out is the one the model is held to.
            wire.spoken.get_or_insert_with(|| written.clone());
            match &mut wire.calls {
                Some(calls) => {
                    let new: Vec<Step> = written.steps.into_iter().filter(|step| !calls.steps.contains(step)).collect();
                    calls.steps.extend(new);
                    calls.several |= written.several;
                    calls.keys = calls.keys.take().or(written.keys);
                }
                None => wire.calls = Some(written),
            }
        }
    }
    wire
}

/// What a call written as one JSON object says so far, which may stop anywhere: its name once that is whole,
/// where its arguments stand in `json` as far as they are written, and whether they are whole.
fn call_so_far(json: &str, name_key: &str, arguments_key: &str) -> (Option<String>, Option<(usize, usize, bool)>) {
    // One frame for each object or list that is open: whether it is an object, its last key, whether a key is due.
    let mut frames: Vec<(bool, Option<String>, bool)> = Vec::new();
    let (mut name, mut arguments) = (None, None);
    let mut opened: Option<(usize, usize)> = None;
    let bytes = json.as_bytes();
    let mut at = 0;
    while at < bytes.len() {
        match bytes[at] {
            b'"' => {
                // A string: a key, or a value.
                let mut end = at + 1;
                while end < bytes.len() && bytes[end] != b'"' {
                    end += if bytes[end] == b'\\' { 2 } else { 1 };
                }
                if end >= bytes.len() {
                    break;
                }
                let string: Option<String> = serde_json::from_str(&json[at..=end]).ok();
                if let Some((true, key, key_due)) = frames.last_mut() {
                    if *key_due {
                        *key = string;
                        *key_due = false;
                    } else if opened.is_none() && key.as_deref() == Some(name_key) {
                        name = string;
                    } else if opened.is_none() && key.as_deref() == Some(arguments_key) && arguments.is_none() {
                        // Arguments given as JSON text in a string: they are known when the string is whole.
                        arguments = Some((at, end + 1, true));
                    }
                }
                at = end + 1;
                continue;
            }
            open @ (b'{' | b'[') => {
                let is_arguments =
                    matches!(frames.last(), Some((true, key, false)) if key.as_deref() == Some(arguments_key));
                if open == b'{' && is_arguments && opened.is_none() && arguments.is_none() {
                    opened = Some((at, frames.len()));
                }
                frames.push((open == b'{', None, open == b'{'));
            }
            b'}' | b']' => {
                frames.pop();
                if let Some((start, depth)) = opened.filter(|(_, depth)| frames.len() == *depth) {
                    arguments = Some((start, at + 1, true));
                    opened = None;
                    let _ = depth;
                }
            }
            b',' => {
                if let Some((true, _, key_due)) = frames.last_mut() {
                    *key_due = true;
                }
            }
            _ => {}
        }
        at += 1;
    }
    if let Some((start, _)) = opened {
        arguments = Some((start, json.len(), false));
    }
    (name, arguments)
}

/// The kinds of value the tool `name` takes for its argument `key`, by the request's tools.
fn kinds_of(tools: &Value, name: &str, key: &str) -> Option<Types> {
    let functions = tools.as_array()?.iter().map(|tool| tool.get("function").unwrap_or(tool));
    let parameters = functions.into_iter().find(|function| function["name"] == name)?.get("parameters")?;
    properties(parameters).into_iter().find(|property| property.name == key).map(|property| property.types)
}

/// A value written as a literal that is not quite JSON: keys without marks, strings between the marks given (or
/// JSON's, or Python's), Python's words for true, false and null. The value and how much of `text` it takes.
fn literal(text: &str, quotes: Option<&(String, String)>) -> Option<(Value, usize)> {
    let blank = |at: usize| at + (text[at..].len() - text[at..].trim_start().len());
    let pairs: Vec<(&str, &str)> = quotes
        .map(|(open, close)| (open.as_str(), close.as_str()))
        .into_iter()
        .chain([("\"", "\""), ("'", "'")])
        .collect();
    let string_at = |at: usize| -> Option<(String, usize)> {
        let (open, close) = pairs.iter().find(|(open, _)| text[at..].starts_with(open))?;
        let end = text[at + open.len()..].find(close)? + at + open.len();
        Some((text[at + open.len()..end].to_string(), end + close.len()))
    };
    let start = blank(0);
    match text[start..].chars().next()? {
        '{' => {
            let (mut map, mut at) = (Map::new(), blank(start + 1));
            while !text[at..].starts_with('}') {
                let (key, after) = string_at(at).or_else(|| {
                    let end = text[at..].find(':')? + at;
                    Some((text[at..end].trim().to_string(), end))
                })?;
                at = blank(after);
                at = blank(at + text[at..].starts_with(':').then_some(1)?);
                let (value, taken) = literal(&text[at..], quotes)?;
                map.insert(key, value);
                at = blank(at + taken);
                at = if text[at..].starts_with(',') { blank(at + 1) } else { at };
                if at >= text.len() {
                    return None;
                }
            }
            Some((Value::Object(map), at + 1))
        }
        '[' => {
            let (mut list, mut at) = (Vec::new(), blank(start + 1));
            while !text[at..].starts_with(']') {
                let (value, taken) = literal(&text[at..], quotes)?;
                list.push(value);
                at = blank(at + taken);
                at = if text[at..].starts_with(',') { blank(at + 1) } else { at };
                if at >= text.len() {
                    return None;
                }
            }
            Some((Value::Array(list), at + 1))
        }
        _ => {
            if let Some((string, end)) = string_at(start) {
                return Some((Value::String(string), end));
            }
            let end = text[start..].find([',', '}', ']']).map_or(text.len(), |i| start + i);
            let word = text[start..end].trim();
            let value = match word {
                "True" => Value::Bool(true),
                "False" => Value::Bool(false),
                "None" => Value::Null,
                _ => serde_json::from_str(word).unwrap_or_else(|_| Value::String(word.to_string())),
            };
            (!word.is_empty()).then_some((value, end))
        }
    }
}

/// A value that is not a string, read as JSON, or else as a literal with the string marks given.
fn value_with(raw: &str, quotes: Option<&(String, String)>) -> Value {
    let raw = raw.trim();
    serde_json::from_str(raw)
        .ok()
        .or_else(|| literal(raw, quotes).filter(|(_, taken)| *taken == raw.len()).map(|(value, _)| value))
        .unwrap_or_else(|| value_of(raw))
}

/// A value that is not a string, from how it was written: JSON, or Python's words for JSON's.
fn value_of(raw: &str) -> Value {
    let raw = raw.trim();
    serde_json::from_str(raw)
        .or_else(|_| match raw {
            "True" => Ok(Value::Bool(true)),
            "False" => Ok(Value::Bool(false)),
            "None" => Ok(Value::Null),
            _ => serde_json::from_str(&raw.replace('\'', "\"")),
        })
        .unwrap_or_else(|_| Value::String(raw.to_string()))
}

fn collect(value: &Value, name_key: &str, arguments_key: &str, read: &mut Vec<ReadCall>) {
    match value {
        Value::Object(map) => {
            let name = map.get(name_key).and_then(Value::as_str);
            let arguments = map.get(arguments_key).and_then(arguments_of);
            if let (Some(name), Some(arguments)) = (name, arguments) {
                let text = Value::Object(arguments.clone()).to_string();
                read.push(ReadCall {
                    name: name.to_string(),
                    arguments,
                    text,
                    named: true,
                    whole: true,
                    ..ReadCall::begun()
                });
            } else {
                map.values().for_each(|inner| collect(inner, name_key, arguments_key, read));
            }
        }
        Value::Array(list) => list.iter().for_each(|inner| collect(inner, name_key, arguments_key, read)),
        _ => {}
    }
}

/// Whether a value read back is the value written: a number or a boolean may have come back as its text.
fn same(read: &Value, wanted: &Value) -> bool {
    match (read, wanted) {
        (Value::String(a), Value::String(b)) => a == b || a.trim() == b.trim(),
        (Value::String(a), other) => &value_of(a) == other,
        (a, b) => a == b,
    }
}

/// Checks a learned description against its template: calls that were not used for learning (other names and
/// keys, text that needs escaping, a number, a boolean; one call, then two) are rendered and read back.
///
/// # Errors
///
/// What did not come back as it was written.
pub fn check(
    template: &ChatTemplate,
    special: &SpecialTokens,
    variables: &Map<String, Value>,
    calls: &Calls,
) -> Result<(), String> {
    let unseen = [
        Probe {
            name: "weather",
            id: "callid001",
            arguments: json!({"city": "Sao Paulo \"centre\" & <north>", "days": 3, "metric": true, "note": "one line, then more"}),
        },
        Probe { name: "lookup", id: "callid002", arguments: json!({"q": "x = y"}) },
    ];
    for count in if calls.several { 1..=2 } else { 1..=1 } {
        let mut outcome = Err(String::from("the check's calls do not render"));
        for variant in variants(Some(calls.arguments_as_text)) {
            let (Some(plain), Some(rendered)) = (
                turn(template, special, variables, variant, None),
                turn(template, special, variables, variant, Some(&unseen[..count])),
            ) else {
                continue;
            };
            // The calls stand after the turn's header; where a call opens as an answer does, what the two share
            // belongs to the call, and the whole turn is read.
            let header = common_prefix(&rendered, &plain);
            let matching = |read: &[ReadCall]| {
                read.len() == count
                    && read.iter().zip(&unseen).all(|(read, probe)| {
                        let Some(wanted) = probe.arguments.as_object() else { return false };
                        read.name == probe.name
                            && read.arguments.len() == wanted.len()
                            && wanted.iter().all(|(key, value)| read.arguments.get(key).is_some_and(|r| same(r, value)))
                    })
            };
            let mut read = read(calls, &rendered[header..])?;
            if !matching(&read) {
                read = self::read(calls, &rendered).unwrap_or(read);
            }
            if matching(&read) {
                outcome = Ok(());
                break;
            }
            let came: Vec<Value> = read.iter().map(|c| json!({"name": c.name, "arguments": c.arguments})).collect();
            outcome = Err(format!("{count} call(s) came back as {}", Value::Array(came)));
        }
        outcome?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::samples::*;
    use super::*;

    fn learned(source: &str) -> (ChatTemplate, Calls) {
        let template = ChatTemplate::new(source).unwrap();
        let calls = learn(&template, &SpecialTokens::default(), &Map::new()).unwrap();
        (template, calls)
    }

    fn holes(calls: &Calls) -> Vec<Hole> {
        let mut holes: Vec<Hole> = calls.steps.iter().map(|step| step.to).collect();
        holes.sort_unstable();
        holes.dedup();
        holes
    }

    #[test]
    fn a_call_that_is_one_json_object_is_learned_and_read_back() {
        let (template, calls) = learned(TAGGED_JSON);
        assert_eq!(holes(&calls), [Hole::Call, Hole::End]);
        assert_eq!(calls.keys, Some(("name".into(), "arguments".into())));
        assert!(calls.several);
        check(&template, &SpecialTokens::default(), &Map::new(), &calls).unwrap();
        // A reply as a model would write it, with text before the call.
        let read = read(&calls, "Let me look.\n[call]{\"name\": \"lookup\", \"arguments\": {\"q\": \"rain\"}}[/call]")
            .unwrap();
        assert_eq!((read[0].name.as_str(), &read[0].arguments["q"]), ("lookup", &json!("rain")));
    }

    #[test]
    fn a_name_then_json_is_learned_with_its_call_number() {
        let (template, calls) = learned(NAME_THEN_JSON);
        assert_eq!(holes(&calls), [Hole::Name, Hole::Arguments, Hole::End]);
        // The section opens once; each call carries its number, from 0.
        let opening = calls.steps.iter().find(|step| step.from == Hole::Start).unwrap();
        assert_eq!(
            opening.marker,
            [Piece::Text("[calls][call ".into()), Piece::Index { first: 0 }, Piece::Text("]fn.".into())]
        );
        check(&template, &SpecialTokens::default(), &Map::new(), &calls).unwrap();
    }

    #[test]
    fn an_element_for_each_argument_is_learned_with_its_kinds_of_value() {
        let (template, calls) = learned(ELEMENTS);
        assert_eq!(holes(&calls), [Hole::Name, Hole::Key, Hole::Text, Hole::Other, Hole::End]);
        // A key is followed by one text for a string and another for anything else.
        let after_key: Vec<String> =
            calls.steps.iter().filter(|step| step.from == Hole::Key).map(|step| written(&step.marker, 0)).collect();
        assert_eq!(after_key, ["\" text=\"yes\">", "\" text=\"no\">"]);
        check(&template, &SpecialTokens::default(), &Map::new(), &calls).unwrap();
    }

    #[test]
    fn keyword_arguments_are_learned() {
        let (template, calls) = learned(KEYWORDS);
        assert_eq!(calls.strings, Strings::Json);
        check(&template, &SpecialTokens::default(), &Map::new(), &calls).unwrap();
        let read = read(&calls, "CALL[weather(city=\"Oslo\", days=2)]").unwrap();
        assert_eq!(read[0].arguments, json!({"city": "Oslo", "days": 2}).as_object().unwrap().clone());
    }

    #[test]
    fn reasoning_is_learned_and_a_reply_is_read_whole() {
        let (template, calls) = learned(WITH_REASONING);
        let layout = learn_layout(&template, &SpecialTokens::default(), &Map::new());
        assert_eq!(layout.reasoning, Some(Reasoning { open: "[why]".into(), close: "[so]".into() }));
        assert_eq!(
            (layout.opener.as_str(), layout.answer_open.as_str(), layout.answer_close.as_str()),
            ("<<assistant>>", "", "<<end>>")
        );
        let text = "[why]It asks for rain.[so]\nLet me look.\n[call]{\"name\": \"lookup\", \"arguments\": {\"q\": \"rain\"}}[/call]";
        let reply = read_parts(Some(&calls), &layout, true, "<<assistant>>", text, false, None).unwrap();
        assert_eq!(
            (reply.reasoning.as_str(), reply.content.as_str(), reply.calls.len()),
            ("It asks for rain.", "Let me look.", 1)
        );
        // A model that goes on to its call without closing its reasoning.
        let reply = read_parts(
            Some(&calls),
            &layout,
            true,
            "<<assistant>>",
            "[why]Rain.\n[call]{\"name\": \"lookup\", \"arguments\": {}}[/call]",
            false,
            None,
        )
        .unwrap();
        assert_eq!((reply.reasoning.as_str(), reply.calls[0].name.as_str()), ("Rain.", "lookup"));
    }

    #[test]
    fn a_prompt_that_opens_the_reasoning_puts_the_reply_inside_it() {
        let template = ChatTemplate::new(PROMPT_OPENS).unwrap();
        let layout = learn_layout(&template, &SpecialTokens::default(), &Map::new());
        assert_eq!(layout.reasoning, Some(Reasoning { open: "<ponder>".into(), close: "</ponder>".into() }));
        let prompt = "<<assistant>>\n<ponder>\n";
        let reply = read_parts(None, &layout, true, prompt, "Hmm.\n</ponder>\n\nHello.", false, None).unwrap();
        assert_eq!((reply.reasoning.as_str(), reply.content.as_str()), ("Hmm.", "Hello."));
        // Left together, the answer shows the reasoning whole, with the opening the prompt wrote.
        let reply = read_parts(None, &layout, false, prompt, "Hmm.\n</ponder>\n\nHello.", false, None).unwrap();
        assert_eq!(reply.content, "<ponder>\nHmm.\n</ponder>\n\nHello.");
    }

    #[test]
    fn white_space_between_marks_is_not_held_to_the_letter() {
        let (_, calls) = learned(ELEMENTS);
        // The template breaks the line after each element; this reply does not, and indents.
        let read = read(&calls, "<do name=\"weather\"><arg key=\"city\" text=\"yes\">Oslo</arg>  <arg key=\"days\" text=\"no\">2</arg></do>").unwrap();
        assert_eq!(read[0].arguments, json!({"city": "Oslo", "days": 2}).as_object().unwrap().clone());
    }

    #[test]
    fn a_reply_that_stops_inside_a_mark_is_read_as_far_as_it_goes() {
        let (_, calls) = learned(KEYWORDS);
        let read = read(&calls, "CALL[weather(city=\"Oslo\", days=2)").unwrap();
        assert_eq!(read[0].arguments, json!({"city": "Oslo", "days": 2}).as_object().unwrap().clone());
    }

    #[test]
    fn the_forms_written_out_are_learned_and_read_back() {
        for form in known::KNOWN {
            for source in form.forms {
                let (template, calls) = learned(source);
                check(&template, &SpecialTokens::default(), &Map::new(), &calls)
                    .unwrap_or_else(|why| panic!("{}: {why}", form.name));
            }
        }
        let (_, calls) = learned(known::KNOWN[0].forms[0]);
        let read =
            read(&calls, "<|tool_call_start|>[weather(city=\"Oslo\", days=2), lookup(q=\"rain\")]<|tool_call_end|>")
                .unwrap();
        assert_eq!(read.iter().map(|call| call.name.as_str()).collect::<Vec<_>>(), ["weather", "lookup"]);
        assert_eq!(read[0].arguments, json!({"city": "Oslo", "days": 2}).as_object().unwrap().clone());
    }

    #[test]
    fn a_turn_of_parts_is_laid_out_and_read() {
        let (template, calls) = learned(PARTS);
        assert_eq!(holes(&calls), [Hole::NameAgain, Hole::Call, Hole::End]);
        check(&template, &SpecialTokens::default(), &Map::new(), &calls).unwrap();
        let layout = learn_layout(&template, &SpecialTokens::default(), &Map::new());
        assert_eq!(layout.reasoning, Some(Reasoning { open: "[[part]]think|".into(), close: "[[/part]]".into() }));
        assert_eq!((layout.answer_open.as_str(), layout.answer_close.as_str()), ("[[part]]say|", "[[/part]]"));
        // An answer opens as a call does, and is not taken for one.
        let reply = read_parts(
            Some(&calls),
            &layout,
            true,
            "",
            "[[part]]think|Rain?[[/part]][[part]]say|Sunny.[[/part]]",
            false,
            None,
        )
        .unwrap();
        assert_eq!((reply.reasoning.as_str(), reply.content.as_str(), reply.calls.len()), ("Rain?", "Sunny.", 0));
        let text = "[[part]]think|Rain?[[/part]][[part]]lookup|call|{\"name\": \"lookup\", \"args\": {\"q\": \"rain\"}}[[/part]]";
        let reply = read_parts(Some(&calls), &layout, true, "", text, false, None).unwrap();
        assert_eq!(
            (reply.reasoning.as_str(), reply.content.as_str(), reply.calls[0].name.as_str()),
            ("Rain?", "", "lookup")
        );
    }

    #[test]
    fn a_form_that_a_request_chooses_is_learned_for_that_request() {
        // A template that writes calls one way or another as the request's variable says.
        let source = format!(
            "{{% if style is defined and style == 'keywords' %}}{}{{% else %}}{}{{% endif %}}",
            KEYWORDS, TAGGED_JSON
        );
        let template = ChatTemplate::new(&source).unwrap();
        let special = SpecialTokens::default();
        let keywords: Map<String, Value> = std::iter::once(("style".to_string(), json!("keywords"))).collect();
        assert!(holes(&learn(&template, &special, &Map::new()).unwrap()).contains(&Hole::Call));
        let calls = learn(&template, &special, &keywords).unwrap();
        assert!(holes(&calls).contains(&Hole::Key));
        check(&template, &special, &keywords, &calls).unwrap();
    }

    #[test]
    fn literals_with_their_own_string_marks_are_read() {
        let (template, calls) = learned(LITERALS);
        assert_eq!(calls.quotes, Some(("<q>".into(), "</q>".into())));
        check(&template, &SpecialTokens::default(), &Map::new(), &calls).unwrap();
        let read = read(&calls, "[go]weather{city:<q>Oslo</q>,opts:{deep:[1,2],unit:<q>c</q>},wet:true}[/go]").unwrap();
        let wanted = json!({"city": "Oslo", "opts": {"deep": [1, 2], "unit": "c"}, "wet": true});
        assert_eq!(Value::Object(read[0].arguments.clone()), wanted);
    }

    #[test]
    fn a_call_without_arguments_is_read_where_the_reply_stops() {
        // A template that writes the opening of the results right after the calls, which the model leaves to the program.
        let (_, calls) = learned(&LITERALS.replace("[/go]{% endfor %}", "[/go]{% endfor %}[result]"));
        for text in ["[go]items{}[/go][result]", "[go]items{}[/go]", "[go]items{}"] {
            let read = read(&calls, text).unwrap();
            assert_eq!(
                (read.len(), read[0].name.as_str(), read[0].arguments.len(), read[0].whole),
                (1, "items", 0, true),
                "{text}"
            );
        }
        let read = read(&calls, "[go]items{of:<q>soap</q>}[/go]").unwrap();
        assert_eq!(Value::Object(read[0].arguments.clone()), json!({"of": "soap"}));
    }

    #[test]
    fn a_string_wrapped_when_it_needs_it_is_unwrapped() {
        // As ELEMENTS, without saying which values are text, and with awkward text between marks.
        let source = ELEMENTS.replace(" text=\"{{ 'yes' if v is string else 'no' }}\"", "").replace(
            "{{ v if v is string else v | tojson }}",
            "{{ (('<!' ~ v ~ '!>') if '<' in v else v) if v is string else v | tojson }}",
        );
        let (template, calls) = learned(&source);
        assert_eq!(calls.strings, Strings::Wrapped { open: "<!".into(), close: "!>".into() });
        check(&template, &SpecialTokens::default(), &Map::new(), &calls).unwrap();
        // Nothing marks a string here: a value says what it is by how it reads.
        let read =
            read(&calls, "<do name=\"weather\">\n<arg key=\"city\">Oslo</arg>\n<arg key=\"days\">2</arg>\n</do>")
                .unwrap();
        assert_eq!(read[0].arguments, json!({"city": "Oslo", "days": 2}).as_object().unwrap().clone());
    }

    #[test]
    fn what_the_request_asked_for_decides_how_a_reply_is_taken() {
        let template = ChatTemplate::new(WITH_REASONING).unwrap();
        let wire = wire_of(&template, &SpecialTokens::default(), &Map::new());
        let call = "[why]Rain.[so]\n[call]{\"name\": \"lookup\", \"arguments\": {\"q\": \"rain\"}}[/call]";
        let tools = Asked { tools: true, apart: true, ..Asked::default() };
        assert_eq!(read_reply(&wire, &tools, "", call).unwrap().calls[0].name, "lookup");
        // A request that named another tool does not get this call.
        let only = ["weather".to_string()];
        assert!(read_reply(&wire, &Asked { allowed: Some(&only), ..tools }, "", call).is_err());
        // Without tools nothing is read as a call.
        assert!(read_reply(&wire, &Asked { tools: false, ..tools }, "", call).unwrap().calls.is_empty());
        // A JSON answer: the value alone, out of its fence; text that is not JSON is refused.
        let json = Asked { apart: true, json: true, ..Asked::default() };
        let reply = read_reply(&wire, &json, "", "[why]Fill it.[so]\n```json\n{\"age\": 36}\n```").unwrap();
        assert_eq!((reply.reasoning.as_str(), reply.content.as_str()), ("Fill it.", "{\"age\": 36}"));
        assert!(read_reply(&wire, &json, "", "About 36.").is_err());
        // The reasoning was opened and never closed, and the reply is the JSON asked for: it is the answer.
        let reply = read_reply(&wire, &json, "<<assistant>>[why]", "{\"age\": 36}").unwrap();
        assert_eq!((reply.reasoning.as_str(), reply.content.as_str()), ("", "{\"age\": 36}"));
    }

    /// A reply fed a character at a time: the news of each character, and the news put together.
    fn streamed(wire: &Wire, asked: Asked<'_>, prompt: &str, text: &str) -> (Vec<Vec<Delta>>, Reply) {
        let mut stream = Stream::new(wire, asked, prompt);
        let mut news: Vec<Vec<Delta>> =
            text.chars().map(|c| stream.feed(c.encode_utf8(&mut [0; 4])).unwrap()).collect();
        let (last, whole) = stream.finish().unwrap();
        news.push(last);
        // Put together, the news is the reply as it is read whole.
        let mut together = Reply::default();
        let mut texts: Vec<String> = Vec::new();
        for delta in news.iter().flatten() {
            match delta {
                Delta::Reasoning(more) => together.reasoning.push_str(more),
                Delta::Content(more) => together.content.push_str(more),
                Delta::Call { index, name, arguments, .. } => {
                    if let Some(name) = name {
                        assert_eq!(*index, texts.len(), "a call's first piece comes once, in order");
                        assert_eq!(name, &whole.calls[*index].name);
                        texts.push(String::new());
                    }
                    texts[*index].push_str(arguments);
                }
            }
        }
        assert_eq!(
            (together.reasoning.as_str(), together.content.as_str()),
            (whole.reasoning.as_str(), whole.content.as_str())
        );
        assert_eq!(texts, whole.calls.iter().map(|call| call.text.clone()).collect::<Vec<_>>());
        for call in &whole.calls {
            assert_eq!(serde_json::from_str::<Value>(&call.text).unwrap(), Value::Object(call.arguments.clone()));
        }
        assert_eq!(whole, read_reply(wire, &asked, prompt, text).unwrap());
        (news, whole)
    }

    #[test]
    fn a_reply_is_read_as_it_comes() {
        let template = ChatTemplate::new(WITH_REASONING).unwrap();
        let wire = wire_of(&template, &SpecialTokens::default(), &Map::new());
        let asked = Asked { tools: true, apart: true, ..Asked::default() };
        let text =
            "[why]Rain?[so]\nLet me look.\n[call]{\"name\": \"lookup\", \"arguments\": {\"q\": \"rain\"}}[/call]";
        let (news, whole) = streamed(&wire, asked, "<<assistant>>", text);
        assert_eq!((whole.reasoning.as_str(), whole.content.as_str()), ("Rain?", "Let me look."));
        // The reasoning comes letter by letter, as soon as it cannot be anything else.
        let at = |needle: &str| text.find(needle).unwrap();
        assert_eq!(news[at("Rain?")], [Delta::Reasoning("R".into())]);
        // What may be the beginning of a mark is kept back: nothing of "[so]" or "[call]" is ever sent as text.
        assert!(
            news.iter()
                .flatten()
                .all(|delta| !matches!(delta, Delta::Reasoning(more) | Delta::Content(more) if more.contains('[')))
        );
        // The call is named as soon as its name is whole, and its arguments come as the model writes them.
        let named = news
            .iter()
            .position(|news| news.iter().any(|delta| matches!(delta, Delta::Call { name: Some(_), .. })))
            .unwrap();
        assert_eq!(named, at("\", \"arguments"));
        let pieces = news.iter().flatten().filter(|delta| matches!(delta, Delta::Call { .. })).count();
        assert!(pieces > 10, "the arguments come in pieces: {pieces}");
        assert_eq!(whole.calls[0].text, "{\"q\": \"rain\"}");
    }

    #[test]
    fn arguments_written_one_by_one_are_passed_on_as_json() {
        let template = ChatTemplate::new(KEYWORDS).unwrap();
        let wire = wire_of(&template, &SpecialTokens::default(), &Map::new());
        let asked = Asked { tools: true, apart: true, ..Asked::default() };
        let (news, whole) =
            streamed(&wire, asked, "", "CALL[weather(city=\"Oslo \\\"north\\\"\", days=2), lookup(q=\"x\")]");
        assert_eq!(whole.calls[0].text, "{\"city\":\"Oslo \\\"north\\\"\",\"days\":2}");
        assert_eq!(whole.calls[1].text, "{\"q\":\"x\"}");
        // A string is passed on while it is written; a number when it is whole (with what closes the arguments,
        // once the mark after it is whole: a mark that has only begun may yet be part of the value).
        let pieces: Vec<&str> = news
            .iter()
            .flatten()
            .filter_map(|delta| match delta {
                Delta::Call { index: 0, arguments, .. } => Some(arguments.as_str()),
                _ => None,
            })
            .collect();
        assert!(pieces.contains(&"O") && pieces.contains(&"2}"), "{pieces:?}");
    }

    #[test]
    fn a_json_answer_comes_as_it_is_written() {
        let template = ChatTemplate::new(WITH_REASONING).unwrap();
        let wire = wire_of(&template, &SpecialTokens::default(), &Map::new());
        let asked = Asked { apart: true, json: true, ..Asked::default() };
        for text in ["[why]Fill.[so]\n```json\n{\"age\": 36}\n```", "[why]Fill.[so]\n {\"age\": 36}\n"] {
            let (news, whole) = streamed(&wire, asked, "", text);
            assert_eq!(whole.content, "{\"age\": 36}");
            let answer: Vec<&str> = (news.iter().flatten())
                .filter_map(|delta| if let Delta::Content(piece) = delta { Some(piece.as_str()) } else { None })
                .collect();
            // In pieces, and only the value: no fence, no white space around it.
            assert!(answer.len() > 3, "{answer:?}");
            assert_eq!(answer.concat(), "{\"age\": 36}");
        }
        // Reasoning that has not closed may be the answer: nothing comes of it until it is known.
        let (news, whole) = streamed(&wire, asked, "", "[why]{\"age\": 36}");
        assert!(news[..news.len() - 1].iter().flatten().next().is_none(), "{news:?}");
        assert_eq!((whole.reasoning.as_str(), whole.content.as_str()), ("", "{\"age\": 36}"));
    }

    #[test]
    fn a_request_is_prepared_with_the_learned_form() {
        use crate::format::{Delta as Sent, ReplyStream, ToolChoice, Trigger};
        use crate::request::{ChatInputs, Reader, prepare};
        let template = ChatTemplate::new(WITH_REASONING).unwrap();
        let special = SpecialTokens::default();
        let reader = Reader::of(&template, &special);
        let messages = json!([{"role": "user", "content": "Will it rain?"}]);
        let tools = json!([{"type": "function", "function": {"name": "lookup", "description": "looks up",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}}]);
        let variables = Map::new();
        let inputs = ChatInputs {
            messages: &messages,
            tools: &tools,
            tool_choice: ToolChoice::Auto,
            allowed_tools: None,
            parallel_tool_calls: None,
            json_schema: None,
            extract_reasoning: true,
            enable_thinking: None,
            variables: &variables,
        };
        let prepared = prepare(&template, &special, &reader, &inputs).unwrap();
        let format = &prepared.format;
        // The grammar and what triggers it are made from the learned steps.
        assert!(prepared.prompt.ends_with("<<user>>Will it rain?<<end>>\n<<assistant>>"), "{}", prepared.prompt);
        assert!(format.grammar_lazy);
        assert!(matches!(format.grammar_triggers.as_slice(), [Trigger::Word(word)] if word == "[call]"));
        assert_eq!(
            (format.thinking_start_tag.as_str(), format.thinking_end_tags.as_slice()),
            ("[why]", ["[so]".to_string()].as_slice())
        );
        // A reply through the crate's own reading and its stream.
        let reply =
            "[why]Rain?[so]\nLet me look.\n[call]{\"name\": \"lookup\", \"arguments\": {\"q\": \"rain\"}}[/call]";
        let message = format.parse(reply, false).unwrap();
        assert_eq!((message.reasoning.as_str(), message.content.as_str()), ("Rain?", "Let me look."));
        assert_eq!(
            (message.tool_calls[0].name.as_str(), message.tool_calls[0].arguments.as_str()),
            ("lookup", "{\"q\": \"rain\"}")
        );
        let mut stream = ReplyStream::new(format);
        let mut sent: Vec<Sent> = Vec::new();
        for c in reply.chars() {
            sent.extend(stream.feed(c.encode_utf8(&mut [0; 4]).as_bytes()).unwrap());
        }
        sent.extend(stream.finish(b"").unwrap());
        assert!(sent.len() > 20, "the reply comes in pieces: {}", sent.len());
    }

    /// A template that shows the tools but never a call, and whose form is not written out: a request may still
    /// have an answer, but a required call, which nothing can hold the model to, is refused.
    #[test]
    fn a_required_call_that_cannot_be_held_to_is_refused() {
        use crate::format::ToolChoice;
        use crate::request::{ChatInputs, Reader, prepare};
        let source = "{% if tools %}<<tools>>{{ tools | tojson }}<<end>>\n{% endif %}\
            {% for m in messages %}<<{{ m.role }}>>{{ m.content }}<<end>>\n{% endfor %}\
            {% if add_generation_prompt %}<<assistant>>{% endif %}";
        let template = ChatTemplate::new(source).unwrap();
        let special = SpecialTokens::default();
        let reader = Reader::of(&template, &special);
        let messages = json!([{"role": "user", "content": "Will it rain?"}]);
        let tools = json!([{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]);
        let variables = Map::new();
        let ready = |tool_choice| {
            let inputs = ChatInputs {
                messages: &messages,
                tools: &tools,
                tool_choice,
                allowed_tools: None,
                parallel_tool_calls: None,
                json_schema: None,
                extract_reasoning: true,
                enable_thinking: None,
                variables: &variables,
            };
            prepare(&template, &special, &reader, &inputs)
        };
        let answered = ready(ToolChoice::Auto).unwrap();
        assert!(!answered.format.own.tools && answered.format.grammar.is_none());
        assert!(ready(ToolChoice::Required).is_err());
    }

    #[test]
    fn a_value_written_as_plain_text_is_what_the_tools_schema_says() {
        // As ELEMENTS, without saying which values are text.
        let source = ELEMENTS.replace(" text=\"{{ 'yes' if v is string else 'no' }}\"", "");
        let template = ChatTemplate::new(&source).unwrap();
        let wire = wire_of(&template, &SpecialTokens::default(), &Map::new());
        let tools = json!([{"type": "function", "function": {"name": "locker", "parameters": {"type": "object",
            "properties": {"code": {"type": "string"}, "shelf": {"type": "integer"}}}}}]);
        let text = "<do name=\"locker\">\n<arg key=\"code\">42</arg>\n<arg key=\"shelf\">3</arg>\n</do>";
        let asked = Asked { tools: true, apart: true, ..Asked::default() };
        // By how it reads, a code of digits is a number; by the schema it is the string it was meant to be.
        let guessed = read_reply(&wire, &asked, "", text).unwrap();
        assert_eq!(Value::Object(guessed.calls[0].arguments.clone()), json!({"code": 42, "shelf": 3}));
        let known = read_reply(&wire, &Asked { schemas: Some(&tools), ..asked }, "", text).unwrap();
        assert_eq!(Value::Object(known.calls[0].arguments.clone()), json!({"code": "42", "shelf": 3}));
        assert_eq!(known.calls[0].text, "{\"code\":\"42\",\"shelf\":3}");
    }

    /// A template that lists the tools and says in words how to call them, but never writes a call: the form
    /// written out for prompts that hold its texts is used, read in either order of a call's members and held to
    /// the first. (Written for this test, after the way Granite 3.3's template asks for calls.)
    #[test]
    fn a_form_written_out_is_used_where_the_prompt_asks_for_it() {
        let source = "{% if tools %}<|start_of_role|>system<|end_of_role|>Respond only with <|tool_call|> followed by a \
            JSON list of tools used.<|end_of_text|>\n<|start_of_role|>available_tools<|end_of_role|>{{ tools | tojson }}<|end_of_text|>\n{% endif %}\
            {% for m in messages %}<|start_of_role|>{{ m.role }}<|end_of_role|>{{ m.content }}<|end_of_text|>\n{% endfor %}\
            {% if add_generation_prompt %}<|start_of_role|>assistant<|end_of_role|>{% endif %}";
        let template = ChatTemplate::new(source).unwrap();
        let wire = wire_of(&template, &SpecialTokens::default(), &Map::new());
        assert_eq!(wire.known, Some("a list of JSON calls after a token"));
        let asked = Asked { tools: true, apart: true, ..Asked::default() };
        for text in [
            "<|tool_call|>[{\"arguments\": {\"city\": \"Paris\"}, \"name\": \"get_weather\"}]",
            "<|tool_call|>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}]",
        ] {
            let reply = read_reply(&wire, &asked, "", text).unwrap();
            assert_eq!(
                (reply.calls[0].name.as_str(), reply.calls[0].text.as_str()),
                ("get_weather", "{\"city\": \"Paris\"}")
            );
        }
        // An empty list says that nothing is called: read as nothing, and let through where a call may come (once
        // the word that opens a call is out), not where one must.
        let reply = read_reply(&wire, &asked, "", "<|tool_call|>[]").unwrap();
        assert!(reply.calls.is_empty() && reply.content.is_empty(), "{reply:?}");
        let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
            "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]);
        let accepts = |choice, text: &str| {
            let wanted = grammar::Wanted {
                tools: &tools,
                choice,
                allowed: None,
                parallel: false,
                json_schema: None,
                thinking: true,
            };
            let held = grammar::constraint(&wire, &wanted, "").unwrap().unwrap();
            std::sync::Arc::new(tensgrammar::Grammar::parse(&held.grammar, None).unwrap()).check(text).is_ok()
        };
        let call = "<|tool_call|>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}]";
        assert!(accepts(grammar::Choice::Auto, call) && accepts(grammar::Choice::Auto, "<|tool_call|>[]"));
        assert!(accepts(grammar::Choice::Required, call) && !accepts(grammar::Choice::Required, "<|tool_call|>[]"));
        // Without the texts in its prompt a template gets no form written out.
        let plain =
            ChatTemplate::new("{% for m in messages %}<<{{ m.role }}>>{{ m.content }}<<end>>\n{% endfor %}").unwrap();
        assert_eq!(wire_of(&plain, &SpecialTokens::default(), &Map::new()).known, None);
    }

    #[test]
    fn a_template_that_never_writes_calls_says_so() {
        let template =
            ChatTemplate::new("{% for m in messages %}<<{{ m.role }}>>{{ m.content }}<<end>>\n{% endfor %}").unwrap();
        assert_eq!(learn(&template, &SpecialTokens::default(), &Map::new()), Err(NotLearned::NoCallsWritten));
    }
}

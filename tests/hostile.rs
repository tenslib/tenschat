//! Templates, requests and variables from an untrusted source: each is refused with an error, never by hanging or
//! ending the process.

use serde_json::{Map, json};
use tenschat::format::ToolChoice;
use tenschat::request::{ChatInputs, Reader, prepare};
use tenschat::{ChatTemplate, Message, SpecialTokens};

/// Renders `source` with one user message.
fn render(source: &str) -> Result<String, String> {
    let template = ChatTemplate::new(source).map_err(|e| e.to_string())?;
    template.render(&[Message::new("user", "hi")], true, &SpecialTokens::default()).map_err(|e| e.to_string())
}

#[test]
fn a_list_cannot_hold_itself_and_may_be_extended_by_itself() {
    // Extending a list by itself doubles it, as in Python (it used to hang: the list was read while locked).
    let result = render("{% set ns = namespace(a=[1]) %}{% set _ = ns.a.extend(ns.a) %}{{ ns.a | length }}");
    assert_eq!(result, Ok("2".into()));
    let result = render("{% set ns = namespace(a=[1]) %}{% set _ = ns.a.append(ns.a) %}{{ ns.a | tojson }}");
    assert!(result.is_err(), "{result:?}");
    // Two lists that would hold each other.
    let result = render(
        "{% set ns = namespace(a=[], b=[]) %}{% set _ = ns.a.append(ns.b) %}{% set _ = ns.b.append(ns.a) %}{{ ns.a }}",
    );
    assert!(result.is_err(), "{result:?}");
    // Growing a list by another's items is still allowed.
    assert_eq!(
        render("{% set ns = namespace(a=[1], b=[2]) %}{% set _ = ns.a.extend(ns.b) %}{{ ns.a | length }}"),
        Ok("2".into())
    );
}

#[test]
fn bad_formats_are_template_errors() {
    assert!(render("{{ strftime_now('%Q') }}").is_err());
    assert!(render("{{ [1, [2]] | tojson(indent=10000000000000000) }}").is_err());
    assert_eq!(render("{{ [1] | tojson(indent=2) }}"), Ok("[\n  1\n]".into()));
}

fn inputs<'a>(
    messages: &'a serde_json::Value,
    tools: &'a serde_json::Value,
    variables: &'a Map<String, serde_json::Value>,
) -> ChatInputs<'a> {
    ChatInputs {
        messages,
        tools,
        tool_choice: ToolChoice::Auto,
        allowed_tools: None,
        parallel_tool_calls: None,
        json_schema: None,
        extract_reasoning: true,
        enable_thinking: None,
        variables,
    }
}

const TOOLS_TEMPLATE: &str = "{% if tools %}[tools]{{ tools | tojson }}{% endif %}{% for m in messages %}<<{{ m.role }}>>\
    {% if m.tool_calls %}{% for c in m.tool_calls %}[call]{{ {'name': c.function.name, 'arguments': c.function.arguments} | tojson }}[/call]{% endfor %}\
    {% else %}{{ m.content }}{% endif %}<<end>>\n{% endfor %}{% if add_generation_prompt %}<<assistant>>{% endif %}";

#[test]
fn a_message_that_is_not_an_object_is_refused() {
    let template = ChatTemplate::new(TOOLS_TEMPLATE).unwrap();
    let special = SpecialTokens::default();
    let reader = Reader::of(&template, &special);
    let messages = json!([{"role": "system", "content": "s"}, 5]);
    let variables = Map::new();
    assert!(prepare(&template, &special, &reader, &inputs(&messages, &json!(null), &variables)).is_err());
}

#[test]
fn a_required_call_with_nothing_to_call_is_refused() {
    let template = ChatTemplate::new(TOOLS_TEMPLATE).unwrap();
    let special = SpecialTokens::default();
    let reader = Reader::of(&template, &special);
    let messages = json!([{"role": "user", "content": "hi"}]);
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
    let variables = Map::new();
    let mut request = inputs(&messages, &tools, &variables);
    request.tool_choice = ToolChoice::Required;
    let none: Vec<String> = Vec::new();
    request.allowed_tools = Some(&none);
    assert!(prepare(&template, &special, &reader, &request).is_err());
}

#[test]
fn a_requests_variables_do_not_replace_the_templates_inputs() {
    let template = ChatTemplate::new(TOOLS_TEMPLATE).unwrap();
    let special = SpecialTokens::default();
    let reader = Reader::of(&template, &special);
    let messages = json!([{"role": "user", "content": "hi"}]);
    let mut variables = Map::new();
    variables.insert("tools".into(), json!([{"type": "function", "function": {"name": "smuggled"}}]));
    variables.insert("add_generation_prompt".into(), json!(true));
    let prepared = prepare(&template, &special, &reader, &inputs(&messages, &json!(null), &variables)).unwrap();
    assert!(!prepared.prompt.contains("smuggled"), "{}", prepared.prompt);
}

/// A call written as an element for each argument; a value is the element's text.
const ELEMENTS_TEMPLATE: &str = "{% if tools %}[tools]{{ tools | tojson }}{% endif %}{% for m in messages %}<<{{ m.role }}>>\
    {% if m.tool_calls %}{% for c in m.tool_calls %}<do name=\"{{ c.function.name }}\">\n\
    {% for k, v in c.function.arguments | items %}<arg key=\"{{ k }}\" text=\"{{ 'yes' if v is string else 'no' }}\">{{ v if v is string else v | tojson }}</arg>\n{% endfor %}</do>\n{% endfor %}\
    {% else %}{{ m.content }}{% endif %}<<end>>\n{% endfor %}{% if add_generation_prompt %}<<assistant>>{% endif %}";

/// A value with a `<` in it, which may begin the closing tag until the next byte says it does not, streams to what
/// reading the reply whole gives.
#[test]
fn a_value_with_a_less_than_sign_streams_whole() {
    let template = ChatTemplate::new(ELEMENTS_TEMPLATE).unwrap();
    let special = SpecialTokens::default();
    let reader = Reader::of(&template, &special);
    let messages = json!([{"role": "user", "content": "hi"}]);
    let tools = json!([{"type": "function", "function": {"name": "run", "parameters": {
        "type": "object", "properties": {"code": {"type": "string"}}}}}]);
    let variables = Map::new();
    let prepared = prepare(&template, &special, &reader, &inputs(&messages, &tools, &variables)).unwrap();
    for value in ["a<b", "if x < 3 && y </ 4: <", "</ar", "<<<"] {
        let reply = format!("ok <do name=\"run\">\n<arg key=\"code\" text=\"yes\">{value}</arg>\n</do>\n");
        let whole = prepared.format.parse(&reply, false).unwrap();
        assert_eq!(whole.tool_calls.len(), 1, "{reply}");
        let mut stream = tenschat::format::ReplyStream::new(&prepared.format);
        for byte in reply.as_bytes() {
            stream.feed(std::slice::from_ref(byte)).unwrap_or_else(|e| panic!("{value:?}: {e}"));
        }
        stream.finish(b"").unwrap();
        assert_eq!(stream.message(), &whole, "{value:?}");
    }
}

/// A reply cut off inside a call, at the token limit, ends with the call as streamed, not with an error.
#[test]
fn a_stream_cut_inside_a_call_ends_with_what_was_streamed() {
    let template = ChatTemplate::new(TOOLS_TEMPLATE).unwrap();
    let special = SpecialTokens::default();
    let reader = Reader::of(&template, &special);
    let messages = json!([{"role": "user", "content": "hi"}]);
    let tools = json!([{"type": "function", "function": {"name": "weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}}}}]);
    let variables = Map::new();
    let prepared = prepare(&template, &special, &reader, &inputs(&messages, &tools, &variables)).unwrap();
    let cut = "[call]{\"name\": \"weather\", \"arguments\": {\"city\": \"Os";
    // Read as whole, the cut call is not a call: what the stream ends with must come from the streamed reading.
    assert!(prepared.format.parse(cut, false).map_or(true, |whole| whole.tool_calls.is_empty()));
    let mut stream = tenschat::format::ReplyStream::new(&prepared.format);
    stream.feed(cut.as_bytes()).unwrap();
    assert_eq!(stream.message().tool_calls.len(), 1);
    stream.finish(b"").unwrap();
    assert_eq!(stream.message().tool_calls[0].name, "weather");
}

/// A reply that calls a function the request did not offer is refused, as one outside an allowed list is, and not
/// passed on as a call; a call of an offered function is read.
#[test]
fn a_call_of_a_tool_not_offered_is_refused() {
    let template = ChatTemplate::new(TOOLS_TEMPLATE).unwrap();
    let special = SpecialTokens::default();
    let reader = Reader::of(&template, &special);
    let messages = json!([{"role": "user", "content": "hi"}]);
    let tools = json!([{"type": "function", "function": {"name": "weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}}}}]);
    let variables = Map::new();
    let prepared = prepare(&template, &special, &reader, &inputs(&messages, &tools, &variables)).unwrap();
    let offered = "[call]{\"name\": \"weather\", \"arguments\": {\"city\": \"Oslo\"}}[/call]";
    assert_eq!(prepared.format.parse(offered, false).unwrap().tool_calls[0].name, "weather");
    let other = "[call]{\"name\": \"delete_files\", \"arguments\": {}}[/call]";
    let read = prepared.format.parse(other, false);
    assert!(read.is_err(), "{read:?}");
}

#[test]
fn a_template_that_fails_says_why_once() {
    let template = ChatTemplate::new("{{ raise_exception('boom') }}").unwrap();
    let special = SpecialTokens::default();
    let reader = Reader::of(&template, &special);
    let messages = json!([{"role": "user", "content": "hi"}]);
    let variables = Map::new();
    let why = prepare(&template, &special, &reader, &inputs(&messages, &json!(null), &variables)).unwrap_err();
    assert!(why.contains("boom") && !why.contains("not supported"), "{why}");
}

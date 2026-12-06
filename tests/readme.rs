//! The README's use, on a chat template written for this test (none is a model's): a conversation rendered, then a
//! request with a tool made ready and the model's reply read back into its text and its call, whole and as it
//! streams.

use serde_json::{Map, json};
use tenschat::format::{ReplyStream, ToolChoice, Trigger};
use tenschat::request::{ChatInputs, Reader, prepare};
use tenschat::{ChatTemplate, Message, SpecialTokens};

/// A template that lists the tools in a system turn and writes a call as one JSON object between two tags.
const TEMPLATE: &str = "{% if tools %}<<system>>You may call: {{ tools | tojson }}<<end>>\n{% endif %}\
    {% for m in messages %}<<{{ m.role }}>>\
    {% if m.tool_calls %}{% for c in m.tool_calls %}[call]{{ {'name': c.function.name, 'arguments': c.function.arguments} | tojson }}[/call]{% endfor %}\
    {% else %}{{ m.content }}{% endif %}<<end>>\n{% endfor %}\
    {% if add_generation_prompt %}<<assistant>>{% endif %}";

#[test]
fn a_conversation_is_rendered() {
    let template = ChatTemplate::new(TEMPLATE).unwrap();
    let messages = [Message::new("system", "Be brief."), Message::new("user", "Hello!")];
    let prompt = template.render(&messages, true, &SpecialTokens::default()).unwrap();
    assert_eq!(prompt, "<<system>>Be brief.<<end>>\n<<user>>Hello!<<end>>\n<<assistant>>");
}

#[test]
fn a_request_with_tools_is_prepared_and_its_reply_read() {
    let template = ChatTemplate::new(TEMPLATE).unwrap();
    let special = SpecialTokens::default();
    // Read once for each template: what it can take, and (on first use) how its model writes a call.
    let reader = Reader::of(&template, &special);
    let messages = json!([{"role": "user", "content": "Will it rain in Oslo?"}]);
    let tools = json!([{"type": "function", "function": {"name": "weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]);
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
    assert!(prepared.prompt.starts_with("<<system>>You may call: [{"), "{}", prepared.prompt);
    assert!(prepared.prompt.ends_with("<<user>>Will it rain in Oslo?<<end>>\n<<assistant>>"));

    // The grammar holds the reply from the word that opens a call; the text before it is free.
    let format = &prepared.format;
    assert!(format.grammar.is_some() && format.grammar_lazy);
    assert!(format.grammar_triggers.contains(&Trigger::Word("[call]".into())), "{:?}", format.grammar_triggers);

    // The reply, read whole.
    let reply = "Let me look.[call]{\"name\": \"weather\", \"arguments\": {\"city\": \"Oslo\"}}[/call]";
    let read = format.parse(reply, false).unwrap();
    assert_eq!(read.content, "Let me look.");
    assert_eq!(read.tool_calls.len(), 1);
    assert_eq!(read.tool_calls[0].name, "weather");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&read.tool_calls[0].arguments).unwrap(),
        json!({"city": "Oslo"})
    );

    // And as it streams, a few bytes at a time: the deltas add up to the same message.
    let mut stream = ReplyStream::new(format);
    let mut deltas = Vec::new();
    for chunk in reply.as_bytes().chunks(5) {
        deltas.extend(stream.feed(chunk).unwrap());
    }
    deltas.extend(stream.finish(b"").unwrap());
    assert!(!deltas.is_empty());
    assert_eq!(stream.message(), &read);
}

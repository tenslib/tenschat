# tenschat

Chat templates and tool calling for language models. A model is trained on conversations written in one exact
format, which it ships as a Jinja2 chat template; tenschat renders a conversation through it as transformers does.
For a request with tools, it gives the prompt, the grammar that holds the model's reply to a well-formed call, and
the reply read back into its text, its reasoning and its tool calls, whole or as it streams.

One of the [tenslib](https://github.com/tenslib) libraries for running language models in Rust.

- **Chat templates, safely:** templates come from model files and are untrusted. They are run by
  [minijinja](https://github.com/mitsuhiko/minijinja), which cannot reach files, processes or the network, with a
  fixed amount of work, so a template that loops forever is stopped. Where Jinja2 and other engines differ,
  templates have Jinja2's meaning, as transformers runs them.
- **A model's tool-call form is learned from its template:** the template is asked to show made-up calls, the
  marks around them are found in what it renders, and the description that comes out is checked by reading back
  calls it has not seen. One reader and one grammar maker serve every form learned so: one JSON object between
  tags, a name and then JSON, an element for each argument, Python-style keyword arguments. A model whose template
  never shows a call, or shows one in another form than the model writes, has its form written out as a small
  template of tenschat's own, learned the same way.
- **Messages in the shape the template reads:** what a template can take (tools, tool calls, arguments as objects
  or text, a system role, several calls at once) is found by rendering test conversations, and the request's
  messages are given to it accordingly. A template with no place for tools gets a generic form: the tools described
  in the system message and the reply held to a JSON envelope.
- **Grammars:** lazy with a free choice (the reply is free until the word that opens a call), from the first
  character when a call is required or the answer must fit a JSON schema; GBNF for
  [tensgrammar](https://github.com/tenslib/tensgrammar).
- **Replies read as they stream:** `ReplyStream` turns the text as it arrives into deltas of content, reasoning and
  tool calls, as the OpenAI chat API streams them.

```toml
[dependencies]
tenschat = "0.4"
serde_json = "1"
```

```rust
use serde_json::{json, Map};
use tenschat::format::ToolChoice;
use tenschat::request::{prepare, ChatInputs, Reader};
use tenschat::{ChatTemplate, SpecialTokens};

// A template of the kind models ship (this one is made up): it lists the tools and writes a call as JSON in tags.
let template = ChatTemplate::new(
    "{% if tools %}<<system>>You may call: {{ tools | tojson }}<<end>>\n{% endif %}\
     {% for m in messages %}<<{{ m.role }}>>\
     {% if m.tool_calls %}{% for c in m.tool_calls %}[call]{{ {'name': c.function.name, \
     'arguments': c.function.arguments} | tojson }}[/call]{% endfor %}\
     {% else %}{{ m.content }}{% endif %}<<end>>\n{% endfor %}\
     {% if add_generation_prompt %}<<assistant>>{% endif %}",
)?;
let special = SpecialTokens::default();
let reader = Reader::of(&template, &special); // once for each template

let messages = json!([{"role": "user", "content": "Will it rain in Oslo?"}]);
let tools = json!([{"type": "function", "function": {"name": "weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]);
let variables = Map::new();
let request = ChatInputs {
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
let prepared = prepare(&template, &special, &reader, &request)?;
// prepared.prompt goes to the tokenizer; prepared.format.grammar (GBNF) and its triggers to the sampler.

// What the model wrote, read back.
let reply = prepared.format.parse(r#"Let me look.[call]{"name": "weather", "arguments": {"city": "Oslo"}}[/call]"#, false)?;
assert_eq!(reply.content, "Let me look.");
assert_eq!(reply.tool_calls[0].name, "weather");
# Ok::<(), Box<dyn std::error::Error>>(())
```

`ChatTemplate::render` renders a plain conversation (`Message`s); `ChatTemplate::from_gguf_metadata` takes a GGUF
file's template. A model directory's templates and special tokens are read by
[tenstok](https://github.com/tenslib/tenstok) (`hf_sidecars`).

## What it does not do

It does not run a model or tokenise: the prompt is text, and the grammar is GBNF text for a sampler to enforce.
It does not fetch templates. A template whose call form can neither be learned nor is written out here gets no
grammar for calls and no reading of them (a call the model writes comes back as text), and a request that requires
a call is refused for it. A template can still nest values deeply enough to run out of stack, which minijinja does
not limit: the sandbox keeps a template from the system, not from the process it runs in.

## Compatibility

Templates render as transformers renders them (Jinja2's meaning where engines differ). For a request with tools,
the messages, the grammar and the reading of the reply give what llama.cpp's chat layer gives for the same model,
which the maintainers check against replies recorded from llama.cpp; the forms themselves are learned, not copied
from llama.cpp's handlers. NOTICE.md credits the code this follows.

## Alternatives

For rendering templates alone, minijinja with minijinja-contrib's Python compatibility is what tenschat itself uses.
Inference servers such as llama.cpp's and vLLM have tool calling built in, with a parser written for each family
of models.

## Checks

`make check`: formatting, clippy, docs and tests. CI runs the same for each push and pull request. The tests use
chat templates written for them, one for each way of writing a call or laying out a turn; none is a model's. It
needs Rust 1.99 or later. The comment standard is in [COMMENTING.md](COMMENTING.md).

## Licence

Copyright (c) 2026 goldnode and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.

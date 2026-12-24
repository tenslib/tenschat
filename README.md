# tenschat

Chat templates and tool calls for language models.

A model learns to chat from conversations written in one exact format, and every family of models uses a different one. Get it slightly
wrong and the model gets worse, often without any sign of why. The format comes with the model, as a template. tenschat uses that to
write the prompt, and to work out how the model calls tools.

It's one of the [tenslib](https://github.com/tenslib) libraries, a spare time project I started to learn how language models work.
It works on its own too.

- **Chat templates that match:** you get the same text as Hugging Face's transformers.
- **Safe to run:** a template is a little program out of somebody else's file. It can't reach your files, other programs or the
  network, and one that loops forever is stopped. ([minijinja](https://github.com/mitsuhiko/minijinja) does the running.)
- **Tool calls for models it's never seen:** instead of a parser for every family, it learns the format from the template (below).
- **Tools for models without them:** if the template has no place for tools, they're described in the system message, and the model
  answers in a simple JSON form.
- **Replies read as they arrive:** `ReplyStream` splits the text into the answer, the thinking and the tool calls, the way OpenAI's API
  streams them.

```toml
[dependencies]
tenschat = "0.5"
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

For a plain conversation, use `ChatTemplate::render`. `ChatTemplate::from_gguf_metadata` gets the template from a GGUF file, and
[tenstok](https://github.com/tenslib/tenstok) (`hf_sidecars`) from a Hugging Face folder.

## How it learns a model's tool calls

It asks the template to write out some made-up calls, and looks at what comes out: which marks go round a call, and how the name and
arguments are written. Then it checks itself, by reading back calls it hasn't seen yet.

That covers the ways models do it: one JSON object between tags, a name followed by JSON, an element for each argument, or something
like a Python function call. A few templates never show a call, or show it differently from how the model really writes them. For those
there's a small template of tenschat's own, which it learns from in the same way.

It finds out what else a template can take in a similar way (a system message, several calls at once, arguments as text or as
objects), by trying it with test conversations.

For each request you also get a grammar in GBNF, for [tensgrammar](https://github.com/tenslib/tensgrammar), that makes sure a call is
written properly. If the model is free to choose, the grammar only starts when a call does. If it has to call something, or the answer
has to fit a JSON schema, it applies from the first character.

## What it doesn't do

- It doesn't run a model or make tokens. The prompt and the grammar are text, for you to pass on.
- It doesn't download templates.
- If it can't work out how a model writes its calls, they come back as ordinary text. If you asked for a call to be required, you get
  an error.
- A template can still nest values so deeply that your program runs out of stack, which minijinja doesn't limit. So it's kept away from
  your system, but it could crash the program it runs in.

## Compared with others

For tools, you get the same messages, grammar and reading of the reply as llama.cpp gives for the same model. I check that against
recorded replies. [NOTICE.md](NOTICE.md) credits the code it follows.

If you only want to render templates, minijinja with minijinja-contrib's Python support is what tenschat uses itself. Servers such as
vLLM have tool calls built in, with a parser for each family of models.

## Working on it

`make check` runs everything: formatting, clippy, docs and tests. You need Rust 1.99 or later. How comments are written is in
[COMMENTING.md](COMMENTING.md). The tests use templates I wrote for them, one for each way of doing things, and none from real models.

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.

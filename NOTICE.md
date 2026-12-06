# Notices

tenschat is under the MIT licence or the Apache License 2.0, at your option (LICENSE-MIT, LICENSE-APACHE). Some of
its parts follow the code of other works under the MIT licence, whose notices below go with those parts.

## llama.cpp

The way a request reaches a chat template follows llama.cpp's chat layer (https://github.com/ggml-org/llama.cpp,
`common/chat.cpp`, `common/jinja/caps.cpp` and `common/parsers/`): which capabilities a template has, found by
rendering test conversations (`src/caps.rs`); the messages as a template reads them (`src/request.rs`); what some
templates are given before they render (`src/adjust.rs`); and the generic tool form for templates without tools,
whose instruction text is llama.cpp's (`src/generic.rs`). Each place cites the llama.cpp commit and file it follows.
How a reply is written and read is not taken from llama.cpp: it is learned from the model's own template
(`src/wire/`). llama.cpp's licence:

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## minja

The generic tool form's way of telling a model of tools its template cannot show, and of writing earlier calls
and results as text, follows the "polyfills" of minja (https://github.com/google/minja, `include/minja/chat-template.hpp`,
as vendored in llama.cpp). minja's licence:

```text
MIT License

Copyright (c) 2024 Google LLC

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Formats followed, with nothing copied

- Chat templates are rendered as Hugging Face's transformers renders them (https://github.com/huggingface/transformers,
  Apache License 2.0): Jinja2's meaning where engines differ, and the fields a template is given. No code of
  transformers is in this library.
- To read and write the tool calls and reasoning of particular model families, the library names the texts those
  models read and write: their special tokens and marks (such as `<|tool_call|>`, `<|tool_call_start|>`,
  `<|channel|>commentary to=functions.`, `<think>`) and a few words their templates show, by which a family is
  recognised (`src/wire/known.rs`, `src/adjust.rs`, `src/lib.rs`). They are named because a program that talks to
  these models must use them; they belong to the models' publishers. No model's chat template is held here: the
  forms in `src/wire/known.rs` and the templates of the tests were written for this library.

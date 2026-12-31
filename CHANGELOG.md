# Changelog

## 0.5.2

Three faults in the calls of models that write arguments as literals of their own, as the Gemma 4 models do:

- **A call of a tool without parameters** was refused where the reply ends before what the template writes after a call (`items{}`): "none of 2 steps
  follows".
- **An object or a list among the arguments** was cut off at its first comma while the grammar held the reply, and the arguments came out as JSON that does not
  close. The grammar now holds such a value to where it closes, and a number, a boolean, an object and a list each to its kind.
- **Arguments are held to the order the model writes them in** where its template sorts them by name. Held to the order of the tool's schema, an argument that
  need not be given could no longer be given once a later one was written.

## 0.5.1

- **Fixed: thinking and tool calls of models that mark them in square brackets** (`[THINK]`, `[TOOL_CALLS]`, `[ARGS]`: Mistral's).
  Where the marks are tokens of their own kind, as in NemoChonk Nano, they were left out of the reply's text, so its thinking came
  out as part of the answer and its calls as nothing. `preserved_tokens` names them now, as it does marks such as `<think>`.

## 0.5.0

- Built on tensformats 0.4.0 and tenstok 0.4.0 (was 0.3.5 and 0.3.5), with tensmem 0.12.0, tensmath-cuda 0.3.0 and
  tensmath 0.2.0 under them: breaking, since tenschat's API carries tensformats' error and metadata types. Nothing else
  in tenschat changed.

## 0.4.4

- Built on tensformats 0.3.5 and tenstok 0.3.5 (was 0.3.4 and 0.3.4), with tensmem 0.11.3, tensmath-cuda 0.2.9 and
  tensmath 0.1.4 under them. No change to this crate's API.

## 0.4.3

- Built on tensformats 0.3.4 and tenstok 0.3.4 (was 0.3.3 and 0.3.3), with tensmem 0.11.2 and tensmath-cuda 0.2.8
  under them. No change to this crate's API.

## 0.4.2

- Built on tensformats 0.3.3, tenstok 0.3.3 and tensgrammar 0.2.5 (was 0.3.0, 0.3.0 and 0.2.1). No change to this
  crate's API.

- A chat template that fails on a request says why once: `prepare`'s message no longer carries the words "not
  supported", which the caller's error adds (a server's answer read "not supported: not supported: ...").

## 0.4.1

- A reply that calls a function the request did not offer is refused (the reading fails with the function's name),
  as a call outside an `allowed_tools` list already was, instead of being passed on as a call. Generation is
  unchanged: the request's tools hold the grammar as before. On llama.cpp's 83 shipped templates the readings are
  otherwise unchanged.
- The documentation describes the library in its own terms.

## 0.4.0

The first public release.

- `ChatTemplate`: chat templates rendered as transformers renders them, in a sandbox with a fixed amount of work;
  a GGUF file's templates (`from_gguf_metadata`, `tool_use_from_gguf_metadata`).
- `request`: a chat request with tools or a response format made ready (`prepare`): the prompt, with the messages in
  the shape the template reads (`caps::Caps`, what a template can take), and the reply's format. How a model writes
  a tool call is learned from its own template, and checked by reading back calls it was not learned from; a
  template with no place for tools gets the generic tool form.
- `format`: the grammar, its triggers and the reading of the reply; `reply`: the reply's parts; `ReplyStream` and
  `deltas` for streaming.
- `Message`, `ReplyParts`: a conversation's turns, and a reply's reasoning taken apart from its answer.

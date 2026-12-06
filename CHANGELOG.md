# Changelog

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

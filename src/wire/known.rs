//! Tool-call forms that a model's chat template cannot teach, written out here.
//!
//! [`learn`](super::learn) reads a model's form from how its template writes an earlier call. Some templates never
//! write one (they only list the tools), and some models write a call another way than their template shows an
//! earlier one. For those the form is given here, in the same language everything else is in: a small chat template
//! of our own that writes a call as the model does, which is then learned like any other. Each was written from
//! the form its models are seen to write (and llama.cpp's parser for them reads); none is a model's template.
//!
//! A form applies when the prompt its model's template renders for a request with tools holds every text of
//! `when`: what the template shows, not what its source says.

/// A form written out for the models whose prompts hold certain texts.
#[derive(Debug, Clone, Copy)]
pub struct Known {
    /// A name for it.
    pub name: &'static str,
    /// The texts that a prompt with tools holds when the form applies.
    pub when: &'static [&'static str],
    /// Chat templates of ours that write a turn's calls as these models do.
    pub forms: &'static [&'static str],
    /// What these models write to say that they call nothing, if they do (an empty list of calls).
    pub nothing: Option<&'static str>,
}

/// A conversation around a turn's calls, which `calls` writes: the rest is only there so that it can be learned.
macro_rules! form {
    ($calls:expr) => {
        concat!(
            "{% for m in messages %}<<{{ m.role }}>>{% if m.tool_calls %}",
            $calls,
            "{% else %}{{ m.content }}{% endif %}<<end>>\n{% endfor %}"
        )
    };
}

/// The forms known.
pub const KNOWN: &[Known] = &[
    // A list of calls as Python writes them, between two tokens: [name(key="value", other=3), next(...)].
    Known {
        name: "keyword calls in a list",
        when: &["List of tools: ", "<|im_start|>assistant"],
        forms: &[form!(
            "<|tool_call_start|>[{% for c in m.tool_calls %}{{ c.function.name }}({% for k, v in c.function.arguments | items %}\
             {{ k }}={{ v | tojson }}{% if not loop.last %}, {% endif %}{% endfor %}){% if not loop.last %}, {% endif %}{% endfor %}]<|tool_call_end|>"
        )],
        nothing: None,
    },
    // A message on the commentary channel, addressed to the function, with the arguments as JSON; a turn's next
    // call is a message of its own.
    Known {
        name: "messages to a function on a channel",
        when: &["namespace functions {", "<|start|>assistant"],
        forms: &[form!(
            "{% for c in m.tool_calls %}{% if not loop.first %}<|start|>assistant{% endif %}<|channel|>commentary to=functions.{{ c.function.name }} \
             <|constrain|>json<|message|>{{ c.function.arguments | tojson }}<|call|>{% endfor %}"
        )],
        nothing: None,
    },
    // A JSON list of calls after one token, each call an object with the name and the arguments: the form the
    // template's own system text tells the model to answer in. Granite 3.3 2B writes a single call so, and two in one list with the arguments first: both are read,
    // and a generation is held to the first. Asked what needs no tool, it may write an empty list.
    Known {
        name: "a list of JSON calls after a token",
        when: &["<|tool_call|>", "<|start_of_role|>assistant<|end_of_role|>"],
        forms: &[
            form!(
                "<|tool_call|>[{% for c in m.tool_calls %}{\"name\": {{ c.function.name | tojson }}, \"arguments\": {{ c.function.arguments | tojson }}}\
                 {% if not loop.last %}, {% endif %}{% endfor %}]"
            ),
            form!(
                "<|tool_call|>[{% for c in m.tool_calls %}{\"arguments\": {{ c.function.arguments | tojson }}, \"name\": {{ c.function.name | tojson }}}\
                 {% if not loop.last %}, {% endif %}{% endfor %}]"
            ),
        ],
        nothing: Some("<|tool_call|>[]"),
    },
];

/// The form written out for the model whose template renders `prompt` for a request with tools, if there is one.
#[must_use]
pub fn of(prompt: &str) -> Option<&'static Known> {
    KNOWN.iter().find(|known| known.when.iter().all(|text| prompt.contains(text)))
}

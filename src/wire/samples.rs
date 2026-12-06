//! Chat templates written for the tests of this module, one for each way of writing a call or laying out a turn.
//! None is a model's.

/// One JSON object holds the name and the arguments, between two tags.
pub(super) const TAGGED_JSON: &str = "{% for m in messages %}<<{{ m.role }}>>\
    {% if m.tool_calls %}{% for c in m.tool_calls %}\n[call]{{ {'name': c.function.name, 'arguments': c.function.arguments} | tojson }}[/call]{% endfor %}\
    {% else %}{{ m.content }}{% endif %}<<end>>\n{% endfor %}";

/// The name with the call's number, then the arguments as JSON, in a section of calls.
pub(super) const NAME_THEN_JSON: &str = "{% for m in messages %}<<{{ m.role }}>>\
    {% if m.tool_calls %}[calls]{% for c in m.tool_calls %}[call {{ loop.index0 }}]fn.{{ c.function.name }} :: {{ c.function.arguments | tojson }}[end]{% endfor %}[/calls]\
    {% else %}{{ m.content }}{% endif %}<<end>>\n{% endfor %}";

/// An element for each argument, which says whether the value is text.
pub(super) const ELEMENTS: &str = "{% for m in messages %}<<{{ m.role }}>>\
    {% if m.tool_calls %}{% for c in m.tool_calls %}<do name=\"{{ c.function.name }}\">\n\
    {% for k, v in c.function.arguments | items %}<arg key=\"{{ k }}\" text=\"{{ 'yes' if v is string else 'no' }}\">{{ v if v is string else v | tojson }}</arg>\n{% endfor %}</do>\n{% endfor %}\
    {% else %}{{ m.content }}{% endif %}<<end>>\n{% endfor %}";

/// A call written as in Python, with keyword arguments.
pub(super) const KEYWORDS: &str = "{% for m in messages %}<<{{ m.role }}>>\
    {% if m.tool_calls %}CALL[{% for c in m.tool_calls %}{{ c.function.name }}(\
    {% for k, v in c.function.arguments | items %}{{ k }}={{ v | tojson }}{% if not loop.last %}, {% endif %}{% endfor %}){% if not loop.last %}, {% endif %}{% endfor %}]\
    {% else %}{{ m.content }}{% endif %}<<end>>\n{% endfor %}";

/// Reasoning between two marks that do not name each other, before the answer or the calls.
pub(super) const WITH_REASONING: &str = "{% for m in messages %}<<{{ m.role }}>>\
    {% if m.reasoning_content %}[why]{{ m.reasoning_content }}[so]\n{% endif %}\
    {% if m.tool_calls %}{% for c in m.tool_calls %}\n[call]{{ {'name': c.function.name, 'arguments': c.function.arguments} | tojson }}[/call]{% endfor %}\
    {% else %}{{ m.content }}{% endif %}<<end>>\n{% endfor %}{% if add_generation_prompt %}<<assistant>>{% endif %}";

/// Reasoning in a tag that the prompt opens when thinking is on, and that a turn always writes.
pub(super) const PROMPT_OPENS: &str = "{% for m in messages %}<<{{ m.role }}>>\n\
    {% if m.role == 'assistant' %}<ponder>\n{{ m.reasoning_content or '' }}\n</ponder>\n\n{% endif %}{{ m.content }}<<end>>\n{% endfor %}\
    {% if add_generation_prompt %}<<assistant>>\n<ponder>\n{% if enable_thinking is defined and not enable_thinking %}\n</ponder>\n\n{% endif %}{% endif %}";

/// A turn made of parts that all open alike: reasoning, an answer, or a call that names its function before
/// a JSON object that names it again. A prompt for a reply adds nothing.
pub(super) const PARTS: &str = "{% for m in messages %}{% if m.role == 'assistant' %}\
    {% if m.reasoning_content %}[[part]]think|{{ m.reasoning_content }}[[/part]]{% endif %}\
    {% if m.tool_calls %}{% for c in m.tool_calls %}[[part]]{{ c.function.name }}|call|{{ {'name': c.function.name, 'args': c.function.arguments} | tojson }}[[/part]]{% endfor %}\
    {% else %}[[part]]say|{{ m.content }}[[/part]]{% endif %}\
    {% else %}<<{{ m.role }}>>{{ m.content }}<<end>>{% endif %}\n{% endfor %}";

/// Arguments as a literal with keys that need no marks, sorted, and strings between marks of its own.
pub(super) const LITERALS: &str = "{% macro lit(v) %}{% if v is string %}<q>{{ v }}</q>\
    {% elif v is mapping %}{{ '{' }}{% for k, x in v | dictsort %}{{ k }}:{{ lit(x) }}{% if not loop.last %},{% endif %}{% endfor %}{{ '}' }}\
    {% elif v is sequence %}[{% for x in v %}{{ lit(x) }}{% if not loop.last %},{% endif %}{% endfor %}]\
    {% else %}{{ v | tojson }}{% endif %}{% endmacro %}\
    {% for m in messages %}<<{{ m.role }}>>\
    {% if m.tool_calls %}{% for c in m.tool_calls %}[go]{{ c.function.name }}{{ lit(c.function.arguments) }}[/go]{% endfor %}\
    {% else %}{{ m.content }}{% endif %}<<end>>\n{% endfor %}";

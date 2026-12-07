//! Tool calls whose markers are text, not tokens: Falcon3 writes `<tool_call>` and `</tool_call>`
//! as ordinary text, several tokens each (its tokenizer has no special token for them), and
//! between them a JSON list of calls, as its template asks:
//!
//! ```text
//! <tool_call>
//! [{"name": "get_weather", "arguments": {"city": "Paris"}}]
//! </tool_call>
//! ```
//!
//! The split is made on the decoded text. While the content could still be the start of
//! `<tool_call>`, that tail is held back from the stream; it is released, unchanged, as soon as it
//! cannot. The text between the markers becomes calls when it reads as calls (a list of
//! `{"name", "arguments"}`, a single such object, or OpenAI's `{"function": {…}}` as the template
//! writes them back in the history); otherwise it is handed back as content, markers included.
//! A call cut by the end of the turn (the model stops at its end-of-text token before
//! `</tool_call>`, or the budget runs out) is read as it stands.

use crate::{qwen, Piece};
use serde_json::{Map, Value};
use tokenizers::Tokenizer;

pub const CALL_OPEN: &str = "<tool_call>";
pub const CALL_CLOSE: &str = "</tool_call>";

/// The splitter on the text: content in, content and calls out.
pub struct TextSplit {
    /// Content not sent yet: the tail that may begin a marker.
    pending: String,
    /// Inside `<tool_call>` … : the call's text so far.
    call: Option<String>,
    /// Whether the next content's leading whitespace is dropped: at the start, and after a call.
    trimmed: bool,
}

impl Default for TextSplit {
    fn default() -> Self {
        TextSplit {
            pending: String::new(),
            call: None,
            trimmed: true,
        }
    }
}

impl TextSplit {
    /// More content; what can be sent now.
    pub fn push(&mut self, s: &str, out: &mut Vec<Piece>) {
        match &mut self.call {
            Some(c) => c.push_str(s),
            None => self.pending.push_str(s),
        }
        loop {
            if let Some(c) = &mut self.call {
                let Some(at) = c.find(CALL_CLOSE) else { return };
                let rest = c[at + CALL_CLOSE.len()..].to_string();
                c.truncate(at);
                let text = self.call.take().unwrap();
                emit_call(&text, true, out);
                self.trimmed = true;
                self.pending = rest;
                continue;
            }
            match self.pending.find(CALL_OPEN) {
                Some(at) => {
                    let before = self.pending[..at].trim_end().to_string();
                    self.content(before, out);
                    self.call = Some(self.pending[at + CALL_OPEN.len()..].to_string());
                    self.pending.clear();
                }
                None => {
                    // Keep the longest tail that is a start of the marker.
                    let keep = (1..CALL_OPEN.len().min(self.pending.len() + 1))
                        .rev()
                        .find(|&n| {
                            self.pending.is_char_boundary(self.pending.len() - n)
                                && CALL_OPEN.starts_with(&self.pending[self.pending.len() - n..])
                        })
                        .unwrap_or(0);
                    let cut = self.pending.len() - keep;
                    let send = self.pending[..cut].to_string();
                    self.pending.drain(..cut);
                    self.content(send, out);
                    return;
                }
            }
        }
    }

    /// The end of the turn: the held tail as content, an unclosed call read as it stands.
    pub fn finish(&mut self, out: &mut Vec<Piece>) {
        if let Some(text) = self.call.take() {
            emit_call(&text, false, out);
        }
        let rest = std::mem::take(&mut self.pending);
        self.content(rest.trim_end().to_string(), out);
    }

    fn content(&mut self, s: String, out: &mut Vec<Piece>) {
        let s = if self.trimmed {
            s.trim_start().to_string()
        } else {
            s
        };
        if !s.is_empty() {
            self.trimmed = false;
            out.push(Piece::Content(s));
        }
    }
}

/// The calls of `text` (what stood between the markers), or the text back as content.
fn emit_call(text: &str, closed: bool, out: &mut Vec<Piece>) {
    match parse_calls(text) {
        Some(calls) => out.extend(calls.into_iter().map(|(name, args)| Piece::ToolCall {
            name,
            arguments: args.to_string(),
        })),
        None => out.push(Piece::Content(format!(
            "{CALL_OPEN}{text}{}",
            if closed { CALL_CLOSE } else { "" }
        ))),
    }
}

/// Falcon3's calls: a JSON list of `{"name": …, "arguments": {…}}`, or one such object; OpenAI's
/// `{"function": {"name", "arguments"}}` accepted as well, the arguments an object or a JSON
/// string of one. `None` unless the whole text is calls, at least one.
pub fn parse_calls(text: &str) -> Option<Vec<(String, Value)>> {
    let v: Value = serde_json::from_str(text.trim()).ok()?;
    let list = match v {
        Value::Array(a) => a,
        o @ Value::Object(_) => vec![o],
        _ => return None,
    };
    let mut calls = Vec::with_capacity(list.len());
    for c in &list {
        let c = c.get("function").filter(|f| f.is_object()).unwrap_or(c);
        let name = c.get("name")?.as_str()?.to_string();
        let args = match c.get("arguments").or_else(|| c.get("parameters")) {
            None | Some(Value::Null) => Value::Object(Map::new()),
            Some(a @ Value::Object(_)) => a.clone(),
            Some(Value::String(s)) => serde_json::from_str::<Value>(s)
                .ok()
                .filter(Value::is_object)?,
            Some(_) => return None,
        };
        calls.push((name, args));
    }
    (!calls.is_empty()).then_some(calls)
}

/// Qwen's parser with markers no tokenizer gives (everything is content, decoded as it streams),
/// its content then split on the text markers.
pub struct OutputParser {
    inner: qwen::OutputParser,
    split: TextSplit,
}

impl OutputParser {
    pub fn after_prompt(tools: Option<&Value>, prompt: &[u32]) -> Self {
        let none = qwen::Markers {
            think_open: u32::MAX,
            think_close: u32::MAX,
            call_open: u32::MAX,
            call_close: u32::MAX,
        };
        OutputParser {
            inner: qwen::OutputParser::after_prompt(none, tools, prompt),
            split: TextSplit::default(),
        }
    }

    fn route(&mut self, pieces: Vec<Piece>, out: &mut Vec<Piece>) {
        for p in pieces {
            match p {
                Piece::Content(s) => self.split.push(&s, out),
                other => out.push(other),
            }
        }
    }

    pub fn push(&mut self, tok: &Tokenizer, id: u32) -> Vec<Piece> {
        let mut out = Vec::new();
        let pieces = self.inner.push(tok, id);
        self.route(pieces, &mut out);
        out
    }

    pub fn finish(&mut self, tok: &Tokenizer) -> Vec<Piece> {
        let mut out = Vec::new();
        let pieces = self.inner.finish(tok);
        self.route(pieces, &mut out);
        self.split.finish(&mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pieces of `chunks` streamed through the splitter, contents joined.
    fn run(chunks: &[&str]) -> (String, Vec<(String, String)>) {
        let mut s = TextSplit::default();
        let mut out = Vec::new();
        for c in chunks {
            s.push(c, &mut out);
        }
        s.finish(&mut out);
        let mut content = String::new();
        let mut calls = Vec::new();
        for p in out {
            match p {
                Piece::Content(c) => content.push_str(&c),
                Piece::ToolCall { name, arguments } => calls.push((name, arguments)),
                _ => unreachable!(),
            }
        }
        (content, calls)
    }

    #[test]
    fn plain_content_passes_unchanged() {
        assert_eq!(
            run(&["Le ciel ", "est bleu < 3 <tool", "s> fin"]),
            ("Le ciel est bleu < 3 <tools> fin".into(), vec![])
        );
    }

    #[test]
    fn a_call_split_across_chunks() {
        let (c, calls) = run(&[
            "<tool",
            "_call>\n[\n  {\"name\": \"get_weather\", ",
            "\"arguments\": {\"city\": \"Paris\"}}\n]\n</tool_",
            "call>",
        ]);
        assert_eq!(c, "");
        assert_eq!(
            calls,
            vec![("get_weather".into(), r#"{"city":"Paris"}"#.into())]
        );
    }

    #[test]
    fn prose_then_two_calls_then_prose() {
        let (c, calls) = run(&[
            "Je regarde.\n<tool_call>\n[{\"name\": \"a\", \"arguments\": {}}, ",
            "{\"name\": \"b\", \"arguments\": \"{\\\"x\\\": 1}\"}]\n</tool_call>\nVoilà.",
        ]);
        assert_eq!(c, "Je regarde.Voilà.");
        assert_eq!(
            calls,
            vec![
                ("a".into(), "{}".into()),
                ("b".into(), r#"{"x":1}"#.into())
            ]
        );
    }

    #[test]
    fn an_unclosed_call_at_the_end_is_read() {
        let (c, calls) = run(&["<tool_call>\n{\"name\": \"now\"}\n"]);
        assert_eq!((c.as_str(), calls), ("", vec![("now".into(), "{}".into())]));
    }

    #[test]
    fn openai_shape_is_read() {
        assert_eq!(
            parse_calls(r#"[{"type": "function", "function": {"name": "f", "arguments": {"q": "x"}}}]"#),
            Some(vec![("f".into(), serde_json::json!({"q": "x"}))])
        );
    }

    #[test]
    fn an_unreadable_call_stays_content() {
        assert_eq!(
            run(&["<tool_call>pas du JSON</tool_call>"]),
            ("<tool_call>pas du JSON</tool_call>".into(), vec![])
        );
        assert_eq!(parse_calls("[]"), None);
        assert_eq!(parse_calls(r#"[{"arguments": {}}]"#), None);
    }
}

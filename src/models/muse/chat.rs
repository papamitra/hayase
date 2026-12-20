use super::{Result, Tokenizer};
use minijinja::{Environment, Error, ErrorKind, context};
use serde::Deserialize;
use serde_json::Value;
use std::path::Path;

#[derive(Default, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Message {
    pub role: String,
    #[serde(default)]
    pub content: Value,
    pub tool_calls: Option<Vec<Value>>,
    pub tool_call_id: Option<String>,
    pub reasoning_content: Option<String>,
    pub name: Option<String>,
}

pub fn template(dir: &Path) -> Result<Environment<'static>> {
    let mut env = Environment::new();
    env.add_filter("tojson", |value: minijinja::Value| {
        serde_json::to_string(&value)
            .map_err(|_| Error::new(ErrorKind::InvalidOperation, "invalid JSON"))
    });
    env.set_fuel(Some(2_000_000));
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function(
        "raise_exception",
        |_: String| -> std::result::Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, "invalid chat"))
        },
    );
    // HF generation tags annotate training spans and emit no text.
    let source = std::fs::read_to_string(dir.join("chat_template.jinja"))?
        .replace("{%- generation %}", "{%- if true %}")
        .replace("{%- endgeneration %}", "{%- endif %}");
    env.add_template_owned("chat", source)?;
    Ok(env)
}

pub fn encode(
    env: &Environment<'_>,
    t: &Tokenizer,
    messages: &[Message],
    tools: &[Value],
    effort: Option<&str>,
) -> Result<Vec<u32>> {
    if messages.is_empty()
        || messages.iter().any(|m| {
            !matches!(
                m.role.as_str(),
                "user" | "assistant" | "tool" | "system" | "developer"
            )
        })
        || !matches!(effort, None | Some("low" | "medium" | "high" | "xhigh"))
    {
        return Err("invalid chat".into());
    }
    let now = unsafe { libc::time(std::ptr::null_mut()) };
    let mut utc = std::mem::MaybeUninit::uninit();
    if unsafe { libc::gmtime_r(&now, utc.as_mut_ptr()) }.is_null() {
        return Err("date unavailable".into());
    }
    let date = unsafe { utc.assume_init() };
    let current_date = format!(
        "{:04}-{:02}-{:02}",
        1900 + date.tm_year,
        1 + date.tm_mon,
        date.tm_mday
    );
    encode_at(env, t, messages, tools, effort, &current_date)
}

fn encode_at(
    env: &Environment<'_>,
    t: &Tokenizer,
    messages: &[Message],
    tools: &[Value],
    effort: Option<&str>,
    current_date: &str,
) -> Result<Vec<u32>> {
    let text = env.get_template("chat")?.render(context! {
        messages, tools, reasoning_effort => effort.unwrap_or("xhigh"), current_date,
        add_generation_prompt => true, bos_token => "<|begin_of_text|>"
    })?;
    let ids = t.encode(text, false)?.get_ids().to_vec();
    if ids.first() != Some(&200000) {
        return Err("invalid chat BOS".into());
    }
    Ok(ids)
}

#[derive(Default)]
pub struct Parser {
    header: String,
    pub calls: Vec<(String, String)>,
    channel: Option<&'static str>,
}
impl Parser {
    pub fn push(&mut self, text: &str) -> Option<(&'static str, String)> {
        match text {
            "<|start|>" | "<|eom|>" => {
                self.header.clear();
                self.channel = None;
                None
            }
            "<|message|>" => {
                self.channel = match self
                    .header
                    .trim()
                    .strip_prefix("assistant")
                    .unwrap_or(self.header.trim())
                    .trim()
                {
                    "to=user" | "to=commentary" | "" => Some("content"),
                    "to=self" => Some("reasoning_content"),
                    x if x.starts_with("to=") => {
                        self.calls.push((x[3..].to_string(), String::new()));
                        Some("tool")
                    }
                    _ => None,
                };
                self.header.clear();
                None
            }
            _ => {
                if self.channel == Some("tool") {
                    self.calls.last_mut()?.1.push_str(text);
                    None
                } else if let Some(key) = self.channel {
                    Some((key, text.to_owned()))
                } else {
                    if self.header.len() < 128 {
                        self.header.push_str(text)
                    }
                    None
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn separates_channels() {
        let mut p = Parser::default();
        for token in [" to", "=self", "<|message|>"] {
            assert!(p.push(token).is_none());
        }
        assert_eq!(p.push("a"), Some(("reasoning_content", "a".into())));
        for token in [
            "<|eom|>",
            "<|start|>",
            "assistant",
            " to=user",
            "<|message|>",
        ] {
            assert!(p.push(token).is_none());
        }
        assert_eq!(p.push("b"), Some(("content", "b".into())));
    }
    #[test]
    #[ignore = "requires MUSE_MODEL and MUSE_CHAT_REFERENCE (HF template IDs)"]
    fn official_chat_ids() -> Result<()> {
        let root = std::env::var_os("MUSE_MODEL").ok_or("MUSE_MODEL")?;
        let dir = Path::new(&root);
        let t = Tokenizer::from_file(dir.join("tokenizer.json"))?;
        let m = [
            ("system", "Answer clearly."),
            ("user", "1+2?"),
            ("assistant", "3"),
            ("user", "次は <|message|> です。"),
        ]
        .map(|(role, content)| Message {
            role: role.into(),
            content: content.into(),
            ..Default::default()
        });
        let ids = encode_at(&template(dir)?, &t, &m, &[], Some("low"), "2026-12-20")?;
        let expected: Vec<u32> = serde_json::from_reader(std::fs::File::open(
            std::env::var_os("MUSE_CHAT_REFERENCE").ok_or("MUSE_CHAT_REFERENCE")?,
        )?)?;
        assert!(ids == expected, "reference token IDs differ");
        Ok(())
    }
}

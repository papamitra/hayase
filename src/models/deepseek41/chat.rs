//! DeepSeek V4.1 chat template, reasoning boundaries and DSML tool calls.
use super::chat::{self, ChatAdapter, Emit, OutputParser, Preparation, Prepared};
use minijinja::{Environment, Error, ErrorKind, context};
use serde::Serialize;
use serde_json::{Value as Json, json};
use std::{
    collections::HashSet,
    io::{self, Write},
};

const BOS: &str = "<｜begin▁of▁sentence｜>";
pub const IMAGE: &str = "<｜deepseek_image｜>";
const OPEN: &str = "<｜DSML｜ calls>";
const CLOSE: &str = "</｜DSML｜ calls>";
const THINK_END: &str = "</think>";

// Match the deployed Jinja filter's separators and unescaped Unicode.
struct Spaced;
impl serde_json::ser::Formatter for Spaced {
    fn begin_array_value<W: Write + ?Sized>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { w.write_all(b", ") }
    }
    fn begin_object_key<W: Write + ?Sized>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        self.begin_array_value(w, first)
    }
    fn begin_object_value<W: Write + ?Sized>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(b": ")
    }
}
fn to_json(value: minijinja::Value) -> Result<String, Error> {
    let mut bytes = Vec::new();
    value
        .serialize(&mut serde_json::Serializer::with_formatter(
            &mut bytes, Spaced,
        ))
        .map_err(|_| Error::from(ErrorKind::InvalidOperation))?;
    Ok(String::from_utf8(bytes).expect("JSON is UTF-8"))
}

#[cfg(feature = "deepseek-recipe")]
#[path = "chat_recipe.rs"]
mod recipe;

#[path = "chat_sampling.rs"]
mod sampling;
use sampling::{Mode, Requested};

struct Adapter {
    mode: Mode,
    template: Template,
    vision: Option<Vision>,
}

pub(super) fn load() -> Result<Box<dyn ChatAdapter>, chat::Error> {
    let path = std::env::var_os("HAYASE_CHAT_TEMPLATE");
    let template = match std::env::var("HAYASE_CHAT_BACKEND").as_deref() {
        #[cfg(feature = "deepseek-recipe")]
        Ok("recipe") => Template::Recipe,
        #[cfg(feature = "deepseek-recipe")]
        Err(std::env::VarError::NotPresent) if path.is_none() => Template::Recipe,
        Ok("jinja") | Err(std::env::VarError::NotPresent) => Template::new(
            std::fs::read_to_string(path.ok_or("set HAYASE_CHAT_TEMPLATE")?)?,
        )?,
        #[cfg(not(feature = "deepseek-recipe"))]
        Ok("recipe") => return Err("build with --features deepseek-recipe".into()),
        _ => return Err("invalid HAYASE_CHAT_BACKEND".into()),
    };
    let mode = match std::env::var("HAYASE_SAMPLING_MODE") {
        Ok(name) => Mode::parse(&name)?,
        Err(std::env::VarError::NotPresent) => Mode::Custom,
        Err(_) => return Err("invalid HAYASE_SAMPLING_MODE".into()),
    };
    if mode == Mode::Recipe && matches!(template, Template::Jinja(_)) {
        return Err("recipe sampling requires recipe backend".into());
    }
    Ok(Box::new(Adapter {
        mode,
        template,
        vision: None,
    }))
}

impl ChatAdapter for Adapter {
    fn default_model_id(&self) -> &'static str {
        "hayase-deepseek-v4.1-flash-1017"
    }
    fn prepare(&mut self, data: Json) -> Preparation<'_> {
        Box::pin(async move {
            let mut prompt = self.template.render_with_mode(data, self.mode)?;
            // Cancellation must discard a child with an outstanding response.
            let mut vision = self.vision.take();
            let (files, image_files) = match prompt.encode_images(&mut vision).await {
                Ok(result) => result,
                Err(err) if err.kind() == std::io::ErrorKind::FileTooLarge => {
                    self.vision = vision;
                    return Err("Images exceed the 32768 image token limit");
                }
                Err(_) => return Err("Invalid image or unavailable vision encoder"),
            };
            self.vision = vision;
            Ok(Prepared {
                sampling: prompt.sampling,
                text: prompt.text,
                special_ranges: prompt.special_ranges,
                files,
                image_files,
                parser: Box::new(prompt.parser),
            })
        })
    }
}

enum Template {
    Jinja(Box<Environment<'static>>),
    #[cfg(feature = "deepseek-recipe")]
    Recipe,
}
pub struct Prompt {
    sampling: crate::sampling::Sampling,
    pub text: String,
    pub images: Vec<String>,
    special_ranges: Option<Vec<std::ops::Range<usize>>>,
    pub parser: Parser,
}

impl Template {
    pub fn new(source: String) -> Result<Self, Error> {
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_fuel(Some(5_000_000));
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |_: String| -> Result<String, Error> {
            Err(ErrorKind::InvalidOperation.into())
        });
        env.add_filter("tojson", to_json);
        env.add_template_owned("chat", source)?;
        Ok(Self::Jinja(Box::new(env)))
    }
    #[cfg(test)]
    pub fn render(&self, data: Json) -> Result<Prompt, &'static str> {
        self.render_with_mode(data, Mode::Custom)
    }
    fn render_with_mode(&self, mut data: Json, default: Mode) -> Result<Prompt, &'static str> {
        let sampling = Requested::parse(&data, default)?;
        // Auto leaves the budget to the chat template. Keep the parser in the
        // same mode as the generation prompt, including explicit opt-outs.
        let kwargs = &data["chat_template_kwargs"];
        let requested = [
            &kwargs["reasoning_effort"],
            &data["reasoning_effort"],
            &data["reasoning"]["effort"],
        ]
        .into_iter()
        .find(|v| !v.is_null())
        .unwrap_or(&Json::Null);
        let disabled = match data["thinking"]["type"].as_str() {
            Some("disabled") => true,
            Some("enabled") | None => false,
            _ => return Err("invalid thinking.type"),
        };
        let forced = data["tool_choice"] == "required" || data["tool_choice"].is_object();
        // The V4.1 recipe starts forced tool calls immediately after the answer marker.
        if forced
            && !disabled
            && kwargs["enable_thinking"] != false
            && (data["thinking"]["type"] == "enabled"
                || kwargs["enable_thinking"] == true
                || !requested.is_null()
                    && requested != false
                    && !matches!(
                        requested.as_str(),
                        Some("none" | "off" | "minimal" | "disabled" | "false" | "auto" | "")
                    ))
        {
            return Err("forced tool choice requires thinking disabled");
        }
        let (thinking, effort) = if disabled || forced || kwargs["enable_thinking"] == false {
            (false, None)
        } else {
            match requested {
                Json::Null => (true, None),
                Json::Bool(false) => (false, None),
                Json::String(s) => match s.as_str() {
                    "auto" | "" => (true, None),
                    "none" | "off" | "minimal" | "disabled" | "false" => (false, None),
                    "low" => (true, Some(50)),
                    "medium" => (true, Some(62)),
                    "high" => (true, Some(75)),
                    "max" | "xhigh" => (true, Some(100)),
                    _ => return Err("invalid reasoning_effort"),
                },
                v => (
                    true,
                    Some(
                        v.as_u64()
                            .filter(|x| (1..=100).contains(x))
                            .ok_or("invalid reasoning_effort")?,
                    ),
                ),
            }
        };
        let choice = &data["tool_choice"];
        let named = if choice.is_object() && choice["type"] == "function" {
            Some(
                choice["function"]["name"]
                    .as_str()
                    .ok_or("invalid function choice")?
                    .to_owned(),
            )
        } else {
            None
        };
        if !choice.is_null()
            && !matches!(choice.as_str(), Some("none" | "auto" | "required"))
            && named.is_none()
        {
            return Err("invalid tool_choice");
        }
        if let Self::Jinja(_) = self
            && (forced
                || !data["response_format"].is_null() && data["response_format"]["type"] != "text")
        {
            return Err("forced tools and structured output require the recipe backend");
        }
        let tools = if choice == "none" {
            vec![]
        } else {
            match data.get_mut("tools").map(Json::take).unwrap_or_default() {
                Json::Null => vec![],
                Json::Array(a) => a,
                _ => return Err("invalid tools"),
            }
        };
        let mut names = HashSet::new();
        for t in &tools {
            let name = t["function"]["name"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or("invalid function")?;
            if t["type"] != "function" || !names.insert(name.to_owned()) {
                return Err("invalid tool");
            }
        }
        if forced && names.is_empty() {
            return Err("tool_choice requires tools");
        }
        if let Some(name) = named {
            if !names.contains(&name) {
                return Err("unknown tool_choice function");
            }
            names.retain(|n| n == &name);
        }
        let messages = data
            .get_mut("messages")
            .and_then(Json::as_array_mut)
            .ok_or("invalid messages")?;
        match messages.last().and_then(|m| m["role"].as_str()) {
            Some("user" | "tool") => {}
            // SillyTavern appends its summary instruction after the conversation.
            // The official renderer adds the assistant marker after a system turn.
            #[cfg(feature = "deepseek-recipe")]
            Some("system" | "developer" | "assistant") if matches!(self, Self::Recipe) => {}
            _ => return Err("unsupported final message role"),
        }
        let mut images = vec![];
        for m in messages.iter_mut() {
            match m["role"].as_str() {
                Some("developer") => m["role"] = json!("system"),
                Some("system" | "user" | "assistant" | "tool") => {}
                _ => return Err("invalid role"),
            }
            if !m["tool_calls"].is_null() {
                for call in m["tool_calls"].as_array_mut().ok_or("invalid calls")? {
                    let args = call
                        .pointer_mut("/function/arguments")
                        .ok_or("missing arguments")?;
                    if let Some(s) = args.as_str() {
                        *args = serde_json::from_str(s).map_err(|_| "invalid arguments")?;
                    }
                    if !args.is_object() {
                        return Err("expected argument object");
                    }
                }
            }
            match &m["content"] {
                Json::String(_) => {}
                Json::Null if m["tool_calls"].is_array() => {}
                Json::Array(parts) => {
                    for p in parts {
                        match p["type"].as_str() {
                            Some("text") if p["text"].is_string() => {}
                            Some("image_url") => images.push(
                                p["image_url"]["url"]
                                    .as_str()
                                    .ok_or("invalid image")?
                                    .to_owned(),
                            ),
                            _ => return Err("invalid content part"),
                        }
                    }
                }
                _ => return Err("invalid content"),
            }
        }
        let parser = Parser {
            thinking,
            names,
            tail: String::new(),
        };
        let env = match self {
            Self::Jinja(env) => env,
            #[cfg(feature = "deepseek-recipe")]
            Self::Recipe => {
                let messages = std::mem::take(messages);
                return recipe::render(&data, messages, tools, images, parser, effort, sampling);
            }
        };
        let text = env
            .get_template("chat")
            .unwrap()
            .render(context! {
                messages, tools,
                thinking_mode => if thinking { "thinking" } else { "chat" },
                reasoning_effort => effort,
                add_generation_prompt => true,
            })
            .map_err(|_| "template rejected request")?;
        let text = text.strip_prefix(BOS).ok_or("expected BOS")?;
        if text.matches(IMAGE).count() != images.len() {
            return Err("image count mismatch");
        }
        Ok(Prompt {
            sampling: sampling.jinja()?,
            text: text.to_owned(),
            images,
            special_ranges: None,
            parser,
        })
    }
}

pub struct Parser {
    thinking: bool,
    names: HashSet<String>,
    tail: String,
}
impl OutputParser for Parser {
    fn push(&mut self, piece: &str, emit: &mut Emit<'_>) {
        self.tail.push_str(piece);
        loop {
            let field = if self.thinking {
                "reasoning_content"
            } else {
                "content"
            };
            let marker = if self.thinking { THINK_END } else { OPEN };
            if !self.thinking && self.names.is_empty() {
                emit(field, &self.tail);
                self.tail.clear();
                return;
            }
            if self.tail.starts_with(marker) && !self.thinking {
                return;
            }
            if let Some(i) = self.tail.find(marker) {
                if i > 0 {
                    emit(field, &self.tail[..i]);
                }
                if !self.thinking {
                    self.tail.drain(..i);
                    return;
                }
                self.tail.drain(..i + marker.len());
                self.thinking = false;
                if self.tail.is_empty() {
                    return;
                }
            } else {
                let n = self
                    .tail
                    .rfind('<')
                    .filter(|&i| marker.starts_with(&self.tail[i..]))
                    .unwrap_or(self.tail.len());
                if n > 0 {
                    emit(field, &self.tail[..n]);
                    self.tail.drain(..n);
                }
                return;
            }
        }
    }
    fn finish(&mut self, id: u64, emit: &mut Emit<'_>) -> Vec<Json> {
        let tail = std::mem::take(&mut self.tail);
        if !self.thinking
            && let Some(calls) = calls(tail.trim(), &self.names, id)
        {
            return calls;
        }
        if !tail.is_empty() {
            emit(
                if self.thinking {
                    "reasoning_content"
                } else {
                    "content"
                },
                &tail,
            );
        }
        vec![]
    }
}
fn calls(text: &str, names: &HashSet<String>, id: u64) -> Option<Vec<Json>> {
    let mut rest = text.strip_prefix(OPEN)?.strip_suffix(CLOSE)?.trim();
    let mut calls = vec![];
    while !rest.is_empty() {
        let (name, body) = rest
            .strip_prefix("<｜DSML｜ invoke name=\"")?
            .split_once("\">")?;
        if !names.contains(name) {
            return None;
        }
        let (mut params, next) = body.split_once("</｜DSML｜ invoke>")?;
        rest = next.trim();
        let mut args = serde_json::Map::new();
        while !params.trim().is_empty() {
            let (key, value) = params
                .trim_start()
                .strip_prefix("<｜DSML｜ parameter name=\"")?
                .split_once("\" string=\"")?;
            let (string, value) = value.split_once("\">")?;
            let (value, next) = value.split_once("</｜DSML｜ parameter>")?;
            params = next;
            let val = match string {
                "true" => json!(value),
                "false" => serde_json::from_str(value).ok()?,
                _ => return None,
            };
            if key.is_empty() || args.insert(key.to_owned(), val).is_some() {
                return None;
            }
        }
        calls.push(json!({"type":"function","id":format!("call_{id}_{}",calls.len()),"function":{"name":name,"arguments":Json::Object(args).to_string()}}));
    }
    (!calls.is_empty()).then_some(calls)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_markers_and_calls() {
        let s = format!(
            "考え</think>答え{OPEN}\n<｜DSML｜ invoke name=\"test\"><｜DSML｜ parameter name=\"x\" string=\"false\">42</｜DSML｜ parameter></｜DSML｜ invoke>{CLOSE}"
        );
        for i in s.char_indices().map(|p| p.0) {
            let mut p = Parser {
                thinking: true,
                names: HashSet::from(["test".into()]),
                tail: String::new(),
            };
            let (mut thinking, mut answer) = (String::new(), String::new());
            let mut add = |field, v: &str| {
                if field == "content" {
                    answer.push_str(v)
                } else {
                    thinking.push_str(v)
                }
            };
            p.push(&s[..i], &mut add);
            p.push(&s[i..], &mut add);
            let calls = p.finish(1, &mut add);
            assert_eq!(calls[0]["function"]["arguments"], r#"{"x":42}"#);
            assert_eq!(thinking, "考え");
            assert_eq!(answer, "答え");
        }
    }
    #[test]
    fn invalid_tool_output_is_returned_as_text() {
        for text in [
            format!("a{OPEN}"),
            format!("{OPEN}<｜DSML｜ invoke name=\"other\"></｜DSML｜ invoke>{CLOSE}"),
        ] {
            let mut parser = Parser {
                thinking: false,
                names: HashSet::from(["test".into()]),
                tail: String::new(),
            };
            let mut result = String::new();
            let mut add = |_: &str, s: &str| result.push_str(s);
            parser.push(&text, &mut add);
            assert!(parser.finish(1, &mut add).is_empty());
            assert_eq!(text, result);
        }
    }

    #[test]
    fn render_modes() {
        let t = Template::new(format!(
            "{BOS}{{{{ thinking_mode }}}}:{{{{ reasoning_effort }}}}"
        ))
        .unwrap();
        for (e, v) in [
            (json!("low"), 50),
            (json!("medium"), 62),
            (json!("high"), 75),
            (json!("max"), 100),
            (json!(9), 9),
        ] {
            let p = t
                .render(json!({"messages":[{"role":"user","content":"x"}],"reasoning_effort":e}))
                .unwrap();
            assert_eq!(p.text, format!("thinking:{v}"));
        }
        assert!(
            t.render(json!({"messages":[{"role":"user","content":"x"}],"reasoning_effort":0}))
                .is_err()
        );
    }
    #[test]
    fn auto_uses_template_budget_and_respects_explicit_opt_out() {
        let t = Template::new(format!("{BOS}{{{{ thinking_mode }}}}:{{{{ reasoning_effort if reasoning_effort is not none else 75 }}}}")).unwrap();
        for (mut request, expected, thinking) in [
            (json!({}), "thinking:75", true),
            (json!({"include_reasoning":true}), "thinking:75", true),
            (json!({"reasoning_effort":null}), "thinking:75", true),
            (json!({"reasoning_effort":"auto"}), "thinking:75", true),
            (
                json!({"reasoning":{"effort":"medium"}}),
                "thinking:62",
                true,
            ),
            (json!({"reasoning_effort":"none"}), "chat:75", false),
            (
                json!({"reasoning_effort":"high","chat_template_kwargs":{"enable_thinking":false}}),
                "chat:75",
                false,
            ),
        ] {
            request["messages"] = json!([{"role":"user","content":"x"}]);
            let p = t.render(request).unwrap();
            assert_eq!(p.text, expected);
            assert_eq!(p.parser.thinking, thinking);
        }
    }
    #[test]
    fn reference_template() {
        let Ok(dir) = std::env::var("HAYASE_TEST_TEMPLATE_DIR") else {
            return;
        };
        let read =
            |file: &str| std::fs::read_to_string(std::path::Path::new(&dir).join(file)).unwrap();
        let template = Template::new(read("chat_template.jinja")).unwrap();
        let tokenizer =
            tokenizers::Tokenizer::from_file(std::path::Path::new(&dir).join("tokenizer.json"))
                .unwrap();
        for (i, line) in read("reference.jsonl").lines().enumerate() {
            let case: Json = serde_json::from_str(line).unwrap();
            let p = template.render(case["request"].clone()).unwrap();
            let ids = |s: &str| tokenizer.encode(s, false).unwrap().get_ids().to_vec();
            let expected = case["text"].as_str().unwrap();
            let actual = format!("{BOS}{}", p.text);
            assert!(
                ids(expected) == ids(&actual),
                "token mismatch case {i}, first byte {:?}",
                expected
                    .bytes()
                    .zip(actual.bytes())
                    .position(|(a, b)| a != b)
            );
        }
    }
}

#[path = "chat_vision.rs"]
mod vision;
pub use vision::Vision;

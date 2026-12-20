//! Convert between OpenAI function calls and the ATEM form in chat_template.jinja.
//! The host application owns tool execution. Never dispatch model-provided names.
use super::{Result, chat::Message};
use serde_json::{Value, json};
fn name_ok(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && !matches!(name, "self" | "user" | "commentary" | "tool")
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b))
}
pub fn prepare(messages: &mut [Message], tools: &[Value]) -> Result<()> {
    let mut names = std::collections::HashSet::new();
    for t in tools {
        let name = t["function"]["name"].as_str().ok_or("missing name")?;
        if t["type"] != "function" || !name_ok(name) || !names.insert(name) {
            return Err("invalid tool".into());
        }
    }
    let mut pending = std::collections::HashSet::new();
    for m in messages {
        if m.role == "tool" {
            if !pending.remove(m.tool_call_id.as_deref().ok_or("missing call ID")?) {
                return Err("unknown call".into());
            }
        } else if !pending.is_empty() {
            return Err("missing tool result".into());
        }
        if let Some(calls) = &mut m.tool_calls {
            if m.role != "assistant" {
                return Err("invalid role".into());
            }
            for c in calls {
                let id = c["id"].as_str().ok_or("missing call ID")?;
                if id.is_empty()
                    || !pending.insert(id.to_owned())
                    || c["type"] != "function"
                    || !c["function"]["name"].as_str().is_some_and(name_ok)
                {
                    return Err("invalid call".into());
                }
                let args = &mut c["function"]["arguments"];
                if let Some(text) = args.as_str() {
                    *args = serde_json::from_str(text)?;
                }
                if !args.is_object() {
                    return Err("expected object".into());
                }
            }
        }
    }
    if !pending.is_empty() {
        return Err("missing tool result".into());
    }
    Ok(())
}

pub fn parse(recipient: &str, body: &str, tools: &[Value]) -> Option<Value> {
    let inner = body
        .trim()
        .strip_prefix("<atem:function_calls>")?
        .strip_suffix("</atem:function_calls>")?
        .trim();
    let (name, params) = inner
        .strip_prefix("<atem:invoke name=\"")?
        .split_once("\">")?;
    if recipient != "tool" && recipient != name {
        return None;
    }
    let f = &tools.iter().find(|t| t["function"]["name"] == name)?["function"];
    let mut args = json!({});
    let mut rest = params.strip_suffix("</atem:invoke>")?.trim();
    while !rest.is_empty() {
        let (key, value) = rest
            .strip_prefix("<atem:parameter name=\"")?
            .split_once("\">")?;
        let (text, tail) = value.split_once("</atem:parameter>")?;
        if key.is_empty() || args.get(key).is_some() {
            return None;
        }
        let schema = &f["parameters"]["properties"][key];
        let v = match schema["type"].as_str() {
            Some("string") => json!(text),
            Some("array" | "object" | "boolean" | "number" | "integer" | "null") => {
                serde_json::from_str(text).ok()?
            }
            _ => serde_json::from_str(text).unwrap_or_else(|_| json!(text)),
        };
        args[key] = v;
        rest = tail.trim();
    }
    Some(
        json!({"type":"function","id":format!("call_{:016x}",rand::random::<u64>()),"function":{"name":name,"arguments":args.to_string()}}),
    )
}

#[test]
fn atem() {
    let body = r#"<atem:function_calls><atem:invoke name="lookup"><atem:parameter name="code">001</atem:parameter><atem:parameter name="count">2</atem:parameter></atem:invoke></atem:function_calls>"#;
    let tools = [
        json!({"function":{"name":"lookup","parameters":{"properties":{"code":{"type":"string"},"count":{"type":"integer"}}}}}),
    ];
    let call = parse("lookup", body, &tools).unwrap();
    let args: Value =
        serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"code":"001","count":2}));
    assert!(parse("other", body, &tools).is_none());
    assert!(parse("lookup", body, &[]).is_none());
    assert!(parse("lookup", &body[..100], &tools).is_none());
}

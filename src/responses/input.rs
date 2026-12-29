use serde_json::{Value, json};
use std::collections::HashMap;

type Checked<T> = Result<T, &'static str>;

fn string<'a>(item: &'a Value, key: &str) -> Checked<&'a str> {
    item[key]
        .as_str()
        .ok_or("Missing or invalid string field in Responses input")
}

fn content(value: &Value) -> Checked<Value> {
    if value.is_string() {
        return Ok(value.clone());
    }
    let mut parts = Vec::new();
    let mut text = String::new();
    let mut image = false;
    for part in value.as_array().ok_or("Expected text or content parts")? {
        match part["type"].as_str() {
            Some("input_text" | "output_text" | "text") => {
                let s = string(part, "text")?;
                text.push_str(s);
                parts.push(json!({"type":"text","text":s}));
            }
            Some("input_image") => {
                image = true;
                parts.push(
                    json!({"type":"image_url","image_url":{"url":string(part,"image_url")?}}),
                );
            }
            _ => return Err("Unsupported content part"),
        }
    }
    Ok(if image {
        Value::Array(parts)
    } else {
        text.into()
    })
}

fn qualified(ns: Option<&str>, name: &str) -> String {
    ns.map_or_else(|| name.to_string(), |n| format!("{n}__{name}"))
}
fn messages(req: &Value) -> Checked<Vec<Value>> {
    let mut messages = vec![];
    if !req["instructions"].is_null() {
        messages.push(json!({"role":"system","content":string(req,"instructions")?}));
    }
    if let Some(s) = req["input"].as_str() {
        messages.push(json!({"role":"user","content":s}));
        return Ok(messages);
    }
    for item in req["input"]
        .as_array()
        .ok_or("Expected input string or array")?
    {
        match item["type"].as_str() {
            None | Some("message") => {
                let role = match string(item, "role")? {
                    "developer" | "system" => "system",
                    r @ ("assistant" | "user") => r,
                    _ => return Err("Unsupported message role"),
                };
                messages.push(json!({"role":role,"content":content(&item["content"])?}));
            }
            Some("function_call" | "custom_tool_call") => {
                let args = if item["type"] == "custom_tool_call" {
                    json!({"input":string(item,"input")?}).to_string()
                } else {
                    string(item, "arguments")?.to_owned()
                };
                let call = json!({"type":"function","id":string(item,"call_id")?,
                    "function":{"name":qualified(item["namespace"].as_str(),string(item,"name")?),"arguments":args}});
                if let Some(last) = messages.last_mut().filter(|m| m["role"] == "assistant") {
                    if last["tool_calls"].is_null() {
                        last["tool_calls"] = json!([]);
                    }
                    last["tool_calls"].as_array_mut().unwrap().push(call);
                } else {
                    messages.push(json!({"role":"assistant","content":"","tool_calls":[call]}));
                }
            }
            Some("function_call_output" | "custom_tool_call_output") => {
                messages.push(json!({"role":"tool","tool_call_id":string(item,"call_id")?,"content":content(&item["output"])?}));
            }
            // A summary is not a new assistant message or an instruction.
            Some("reasoning") => {}
            _ => return Err("Unsupported input item; send the full message and function history"),
        }
    }
    Ok(messages)
}

pub(super) struct Tool {
    pub namespace: Option<String>,
    pub name: String,
    pub custom: bool,
}
pub(super) type Tools = HashMap<String, Tool>;

pub(super) struct Request {
    pub chat: Value,
    pub stream: bool,
    pub tools: Tools,
}

pub(super) fn convert(req: Value) -> Checked<Request> {
    if !req["previous_response_id"].is_null()
        || !req["conversation"].is_null()
        || req["store"] == true
        || req["background"] == true
    {
        return Err("Stateless responses only; use store=false and send the full input");
    }

    let stream = match req.get("stream") {
        None => false,
        Some(v) => v.as_bool().ok_or("Expected boolean stream")?,
    };
    let mut chat = json!({"model":string(&req,"model")?,"messages":messages(&req)?,
        "stream":true,"stream_options":{"include_usage":true}});
    for key in [
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "tool_choice",
        "parallel_tool_calls",
    ] {
        if !req[key].is_null() {
            chat[key] = req[key].clone();
        }
    }
    let format = &req["text"]["format"];
    match format["type"].as_str() {
        Some("text") => {}
        None if format.is_null() => {}
        Some("json_object") => chat["response_format"] = format.clone(),
        Some("json_schema") => {
            let mut schema = format.clone();
            schema.as_object_mut().unwrap().remove("type");
            chat["response_format"] = json!({"type":"json_schema","json_schema":schema});
        }
        _ => return Err("Unsupported text format"),
    }
    match req["tool_choice"].as_str() {
        Some("auto" | "none" | "required") => {}
        None if req["tool_choice"].is_null() => {}
        None if matches!(
            req["tool_choice"]["type"].as_str(),
            Some("function" | "custom")
        ) =>
        {
            let choice = &req["tool_choice"];
            let name = qualified(choice["namespace"].as_str(), string(choice, "name")?);
            chat["tool_choice"] = json!({"type":"function","function":{"name":name}});
        }
        _ => return Err("Unsupported tool_choice"),
    }
    if !req["max_output_tokens"].is_null() {
        chat["max_tokens"] = req["max_output_tokens"]
            .as_u64()
            .filter(|n| *n > 0)
            .ok_or("Invalid max_output_tokens")?
            .into();
    }
    if let Some(effort) = req["reasoning"]["effort"].as_str() {
        chat["reasoning_effort"] = effort.into();
    }
    let mut registry = HashMap::new();
    if !req["tools"].is_null() {
        let mut tools = vec![];
        let groups = req["tools"].as_array().ok_or("Expected a tools array")?;
        for group in groups {
            let (ns, items) = match group["type"].as_str() {
                Some("namespace") => (
                    Some(string(group, "name")?),
                    group["tools"]
                        .as_array()
                        .ok_or("Expected namespace tools")?
                        .as_slice(),
                ),
                Some("function" | "custom") => (None, std::slice::from_ref(group)),
                // Codex can advertise optional hosted tools again on resume.
                // Do not expose them to the model as executable functions.
                Some("web_search" | "web_search_preview" | "image_generation" | "tool_search") => {
                    continue;
                }
                _ => return Err("Unknown Responses tool type; use function, custom or namespace"),
            };
            for t in items {
                let original = string(t, "name")?;
                let name = qualified(ns, original);
                let tool = Tool {
                    namespace: ns.map(str::to_owned),
                    name: original.to_owned(),
                    custom: t["type"] == "custom",
                };
                if original.is_empty() || registry.insert(name.clone(), tool).is_some() {
                    return Err("Empty or duplicate tool name");
                }
                let description = t["description"].as_str().unwrap_or_default();
                let parameters = match t["type"].as_str() {
                    Some("function") => match &t["parameters"] {
                        Value::Null => json!({"type":"object","properties":{}}),
                        v if v.is_object() => v.clone(),
                        _ => return Err("Invalid function parameters"),
                    },
                    Some("custom") => {
                        json!({"type":"object","properties":{"input":{"type":"string","description":t["format"]["definition"].as_str().unwrap_or("Raw tool input")}},"required":["input"],"additionalProperties":false})
                    }
                    _ => return Err("Only client-side function and custom tools are supported"),
                };
                tools.push(json!({"type":"function","function":{"name":name,"description":description,"parameters":parameters}}));
            }
        }
        if tools.is_empty() && !groups.is_empty() && req["tool_choice"] != "none" {
            return Err("Hayase requires a client-side tool when tools are provided");
        }
        chat["tools"] = tools.into();
    }
    Ok(Request {
        chat,
        stream,
        tools: registry,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resume_preserves_client_tools_only() {
        let mut req = json!({"model":"test","input":"test","tools":[
            {"type":"web_search"},{"type":"web_search_preview"},
            {"type":"namespace","name":"files","tools":[{"type":"function","name":"read"}]},
            {"type":"image_generation"},{"type":"tool_search"},
            {"type":"custom","name":"patch"}
        ]});
        let parsed = convert(req.clone()).unwrap();
        assert_eq!(parsed.tools.len(), 2);
        assert_eq!(parsed.chat["tools"][0]["function"]["name"], "files__read");
        assert!(parsed.tools["patch"].custom);
        req["tool_choice"] = json!({"type":"web_search"});
        assert!(convert(req.clone()).is_err());
        req["tool_choice"] = json!("auto");
        req["tools"][0]["type"] = json!("unknown");
        assert!(convert(req.clone()).is_err());
        req["tools"] = json!([{"type":"web_search"}]);
        assert!(convert(req).is_err());
    }
}

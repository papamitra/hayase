use serde_json::{Value, json};
use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

static SERIAL: AtomicU64 = AtomicU64::new(0);

pub(super) struct Output {
    response: Value,
    tools: super::input::Tools,
    active: Option<bool>, // true for a reasoning summary
    text: String,
    finished: bool,
    sequence: u64,
}

impl Output {
    pub fn new(model: &Value, tools: super::input::Tools) -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let id = format!(
            "resp_{:x}_{:x}",
            now.as_nanos(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        );
        Self {
            response: json!({"id":id,"object":"response","model":model,"created_at":now.as_secs(),
            "status":"in_progress","output":[],"error":null,"incomplete_details":null,"usage":null,"store":false}),
            tools,
            active: None,
            text: String::new(),
            finished: false,
            sequence: 0,
        }
    }
    fn index(&self) -> usize {
        self.response["output"].as_array().unwrap().len()
    }
    fn id(&self, prefix: &str) -> String {
        format!(
            "{prefix}_{}_{}",
            self.response["id"].as_str().unwrap(),
            self.index()
        )
    }
    pub fn number(&mut self, event: &mut Value) {
        event["sequence_number"] = self.sequence.into();
        self.sequence += 1;
    }
    pub fn initial(&self, kind: &str) -> Value {
        json!({"type":kind,"response":self.response})
    }
    fn done(&mut self, item: Value, events: &mut Vec<Value>) {
        events.push(
            json!({"type":"response.output_item.done","output_index":self.index(),"item":item}),
        );
        self.response["output"].as_array_mut().unwrap().push(item);
    }
    fn part(&mut self, reason: bool, delta: Option<&str>, events: &mut Vec<Value>) {
        let i = self.index();
        let id = self.id(if reason { "rs" } else { "msg" });
        let (field, kind, part) = if reason {
            (
                "summary_index",
                "reasoning_summary",
                json!({"type":"summary_text","text":""}),
            )
        } else {
            (
                "content_index",
                "content",
                json!({"type":"output_text","text":"","annotations":[]}),
            )
        };
        let group = if reason { "summary" } else { "content" };
        let mut item = if reason {
            json!({"type":"reasoning","id":id,"summary":[]})
        } else {
            json!({"type":"message","role":"assistant","id":id,"content":[],"status":"in_progress"})
        };
        let name = if reason {
            "reasoning_summary_text"
        } else {
            "output_text"
        };
        if let Some(text) = delta {
            if self.active.is_none() {
                events.push(
                    json!({"type":"response.output_item.added","output_index":i,"item":item}),
                );
                events.push(json!({"type":format!("response.{kind}_part.added"),"output_index":i,"item_id":id,(field):0,"part":part}));
                self.active = Some(reason);
            }
            self.text.push_str(text);
            events.push(json!({"type":format!("response.{name}.delta"),"output_index":i,"item_id":id,(field):0,"delta":text}));
        } else {
            let mut part = part;
            part["text"] = std::mem::take(&mut self.text).into();
            events.push(json!({"type":format!("response.{name}.done"),"output_index":i,"item_id":id,(field):0,"text":part["text"]}));
            events.push(json!({"type":format!("response.{kind}_part.done"),"output_index":i,"item_id":id,(field):0,"part":part}));
            item[group] = json!([part]);
            item["status"] = if self.response["status"] == "incomplete" {
                "incomplete"
            } else {
                "completed"
            }
            .into();
            self.done(item, events);
            self.active = None;
        }
    }
    fn close(&mut self, events: &mut Vec<Value>) {
        if let Some(reason) = self.active {
            self.part(reason, None, events)
        }
    }
    // All three Hayase backends emit complete calls, never fragments.
    fn call(&mut self, call: &Value, events: &mut Vec<Value>) -> Result<(), ()> {
        self.close(events);
        let f = &call["function"];
        let name = f["name"].as_str().ok_or(())?;
        let args = f["arguments"].as_str().ok_or(())?;
        // A resumed history can contain bare names from before a namespace
        // was added. Prefer an exact registration and never guess between tools.
        let tool = if let Some(tool) = self.tools.get(name) {
            tool
        } else {
            let mut candidates = self.tools.values().filter(|t| t.name == name);
            let only = candidates.next().ok_or(())?;
            if candidates.next().is_some() {
                return Err(());
            }
            only
        };
        let name = &tool.name;
        let (kind, key, prefix, value) = if tool.custom {
            let body: Value = serde_json::from_str(args).map_err(|_| ())?;
            (
                "custom_tool_call",
                "input",
                "ctc",
                body["input"].as_str().ok_or(())?.to_owned(),
            )
        } else {
            ("function_call", "arguments", "fc", args.to_owned())
        };
        let id = self.id(prefix);
        let i = self.index();
        let mut item = json!({"type":kind,"id":id,"call_id":call["id"].as_str().ok_or(())?,
            "name":name,(key):"","status":"in_progress"});
        if let Some(ns) = &tool.namespace {
            item["namespace"] = ns.as_str().into();
        }
        events.push(json!({"type":"response.output_item.added","output_index":i,"item":item}));
        events.push(json!({"type":format!("response.{kind}_{key}.delta"),"item_id":id,"output_index":i,"delta":value}));
        events.push(json!({"type":format!("response.{kind}_{key}.done"),"item_id":id,"output_index":i,"name":name,(key):value}));
        item[key] = value.into();
        item["status"] = "completed".into();
        self.done(item, events);
        Ok(())
    }
    pub fn chunk(&mut self, v: Value) -> Result<Vec<Value>, ()> {
        if !v["error"].is_null() {
            return Err(());
        }
        let mut events = vec![];
        let usage = &v["usage"];
        if usage.is_object() {
            self.response["usage"] = json!({"input_tokens":usage["prompt_tokens"],"output_tokens":usage["completion_tokens"],
                "total_tokens":usage["total_tokens"],"input_tokens_details":{"cached_tokens":usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0)},
                "output_tokens_details":{"reasoning_tokens":usage["completion_tokens_details"]["reasoning_tokens"].as_u64().unwrap_or(0)}});
        }
        let choice = &v["choices"][0];
        let d = &choice["delta"];
        for (key, reason) in [("reasoning_content", true), ("content", false)] {
            if let Some(s) = d[key].as_str().filter(|s| !s.is_empty()) {
                if self.active != Some(reason) {
                    self.close(&mut events)
                }
                self.part(reason, Some(s), &mut events);
            }
        }
        if let Some(calls) = d["tool_calls"].as_array() {
            for call in calls {
                self.call(call, &mut events)?;
            }
        }
        if let Some(reason) = choice["finish_reason"].as_str() {
            self.finished = true;
            if reason == "length" {
                self.response["status"] = "incomplete".into();
                self.response["incomplete_details"] = json!({"reason":"max_output_tokens"});
            }
        }
        Ok(events)
    }
    pub fn finish(mut self, ok: bool) -> Vec<Value> {
        let mut events = vec![];
        let kind = if !ok || !self.finished {
            self.response["status"] = "failed".into();
            self.response["error"] = json!({"code":"server_error","message":"Inference failed"});
            "response.failed"
        } else {
            self.close(&mut events);
            if self.response["status"] == "incomplete" {
                "response.incomplete"
            } else {
                self.response["status"] = "completed".into();
                "response.completed"
            }
        };
        events.push(json!({"type":kind,"response":self.response}));
        for event in &mut events {
            self.number(event)
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_only_unambiguous_tool_names() {
        let tool = json!({"type":"function","name":"exec_command"});
        let ns = |name| json!({"type":"namespace","name":name,"tools":[tool]});
        let call = |tools: Value, name: &str| {
            let req = crate::responses::input::convert(
                json!({"model":"test","input":"test","tools":tools}),
            )
            .unwrap();
            let mut out = Output::new(&json!("test"), req.tools);
            let mut events = vec![];
            out.call(
                &json!({"id":"c","function":{"name":name,"arguments":"{}"}}),
                &mut events,
            )?;
            Ok::<_, ()>(events[0]["item"].clone())
        };
        let one = json!([ns("functions")]);
        let bare = call(one.clone(), "exec_command").unwrap();
        assert_eq!(bare["namespace"], "functions");
        assert_eq!(bare["name"], "exec_command");
        assert!(call(one, "unknown").is_err());
        let both = json!([ns("functions"), ns("other")]);
        assert!(call(both.clone(), "exec_command").is_err());
        assert_eq!(
            call(both, "other__exec_command").unwrap()["namespace"],
            "other"
        );
        assert!(
            call(json!([tool, ns("functions")]), "exec_command").unwrap()["namespace"].is_null()
        );
    }
}

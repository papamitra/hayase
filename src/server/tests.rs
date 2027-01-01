use super::*;
use std::net::SocketAddr;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    time::{Duration, timeout},
};

async fn start() -> (SocketAddr, mpsc::Receiver<Job>) {
    start_with_alias(None).await
}
async fn start_with_alias(alias: Option<&str>) -> (SocketAddr, mpsc::Receiver<Job>) {
    let (jobs, rx) = mpsc::channel(2);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = router(Api {
        jobs,
        context: 262144,
        queue: RequestQueue::new(),
        model: "test".into(),
        model_alias: alias.map(Into::into),
        auth: "Bearer test".into(),
    });
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    (addr, rx)
}
async fn send(addr: SocketAddr, key: &str, stream: bool) -> TcpStream {
    send_model(addr, key, stream, "test").await
}
async fn send_model(addr: SocketAddr, key: &str, stream: bool, model: &str) -> TcpStream {
    let body=json!({"model":model,"messages":[{"role":"user","content":"test"}],"stream":stream,"stream_options":{"include_usage":true}}).to_string();
    let mut s = TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).await.unwrap();
    s
}
async fn read(mut s: TcpStream) -> String {
    let mut text = String::new();
    timeout(Duration::from_secs(3), s.read_to_string(&mut text))
        .await
        .unwrap()
        .unwrap();
    text
}
async fn next(rx: &mut mpsc::Receiver<Job>) -> Job {
    timeout(Duration::from_secs(3), rx.recv())
        .await
        .unwrap()
        .unwrap()
}
#[tokio::test]
async fn auth_and_responses() {
    let (addr, mut rx) = start().await;
    assert!(
        read(send(addr, "bad", false).await)
            .await
            .starts_with("HTTP/1.1 401")
    );
    for stream in [false, true] {
        let s = send(addr, "test", stream).await;
        let job = next(&mut rx).await;
        for part in [
            Part::Started,
            Part::Text("reasoning_content", "thinking".into()),
            Part::Text("content", "answer".into()),
            Part::Done {
                reason: "tool_calls",
                calls: vec![
                    json!({"type":"function","id":"call_1","function":{"name":"f","arguments":"{}"}}),
                ],
                counts: json!({"prompt_tokens_details":{"cached_tokens":128}}),
            },
        ] {
            job.tx.send(part).await.unwrap();
        }
        let text = read(s).await;
        assert!(text.starts_with("HTTP/1.1 200"));
        for expected in [
            r#""cached_tokens":128"#,
            r#""reasoning_content":"thinking""#,
            r#""content":"answer""#,
            r#""finish_reason":"tool_calls""#,
        ] {
            assert!(text.contains(expected));
        }
        assert_eq!(text.contains("data: [DONE]"), stream);
    }
}
#[tokio::test]
async fn disconnect_before_and_after_headers() {
    let (addr, mut rx) = start().await;
    for (stream, started) in [(false, false), (false, true), (true, true)] {
        let mut s = send(addr, "test", stream).await;
        let job = next(&mut rx).await;
        if started {
            job.tx.send(Part::Started).await.unwrap();
        }
        if stream {
            let mut byte = [0];
            s.read_exact(&mut byte).await.unwrap();
        }
        drop(s);
        timeout(Duration::from_secs(3), job.tx.closed())
            .await
            .unwrap();
        assert!(job.cancel.load(Ordering::Acquire));
    }
}
#[tokio::test]
async fn queue_is_bounded() {
    let (addr, mut rx) = start().await;
    let a = send(addr, "test", false).await;
    let active = next(&mut rx).await;
    let b = send(addr, "test", false).await;
    let c = send(addr, "test", false).await;
    timeout(Duration::from_secs(3), async {
        loop {
            let mut socket = TcpStream::connect(addr).await.unwrap();
            socket
                .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                .await
                .unwrap();
            if read(socket).await.contains(r#""queued":2"#) {
                break;
            }
        }
    })
    .await
    .unwrap();
    assert!(
        read(send(addr, "test", false).await)
            .await
            .starts_with("HTTP/1.1 429")
    );
    drop((a, b, c));
    timeout(Duration::from_secs(3), active.tx.closed())
        .await
        .unwrap();
}

#[tokio::test]
async fn health_tracks_worker_even_after_disconnect() {
    let (addr, mut rx) = start().await;
    let check = |busy| async move {
        let mut socket = TcpStream::connect(addr).await.unwrap();
        socket
            .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let response = read(socket).await;
        let body: Value = serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(
            body,
            json!({"status":"ok","context":262144,"busy":busy,"queued":0})
        );
    };
    check(false).await;
    let request = send(addr, "test", false).await;
    let active = next(&mut rx).await;
    check(true).await;
    drop(request);
    timeout(Duration::from_secs(3), active.tx.closed())
        .await
        .unwrap();
    check(true).await;
    drop(active);
    check(false).await;
}

// Exercise the real HTTP worker with no model, tokenizer or GPU dependency.
#[tokio::test]
async fn worker_uses_injected_chat_adapter() {
    use hayase::models::{
        chat::{ChatAdapter, Emit, OutputParser, Preparation, Prepared},
        session::{Event as ModelEvent, Session},
    };
    struct Echo;
    impl ChatAdapter for Echo {
        fn default_model_id(&self) -> &'static str {
            "test"
        }
        fn prepare(&mut self, data: Value) -> Preparation<'_> {
            Box::pin(async move {
                let text = data["messages"][0]["content"]
                    .as_str()
                    .ok_or("missing text")?;
                Ok(Prepared {
                    sampling: Default::default(),
                    text: format!("!{text}!"),
                    special_ranges: Some(vec![0..1, text.len() + 1..text.len() + 2]),
                    files: None,
                    image_files: vec![],
                    parser: Box::new(Echo),
                })
            })
        }
    }
    impl OutputParser for Echo {
        fn push(&mut self, piece: &str, emit: &mut Emit<'_>) {
            emit("content", piece);
        }
        fn finish(&mut self, _: u64, emit: &mut Emit<'_>) -> Vec<Value> {
            emit("content", "!");
            vec![]
        }
    }
    let (addr, rx) = start().await;
    let (ready, _) = oneshot::channel();
    let mut worker = Worker::new(rx, ready, Box::new(Echo));
    let stream = send(addr, "test", false).await;
    let task = tokio::task::spawn_blocking(move || {
        let (req, _) = worker.receive().unwrap();
        assert_eq!(req.prompt, "!test!");
        assert_eq!(req.special_ranges, Some(vec![0..1, 5..6]));
        worker.send(ModelEvent::Prefill {
            prefill: 2,
            reused: 1,
        });
        worker.send(ModelEvent::Delta { delta: "echo" });
        worker.send(ModelEvent::Finish {
            finish_reason: "stop",
            prompt_tokens: 3,
            completion_tokens: 1,
        });
    });
    let body = read(stream).await;
    task.await.unwrap();
    assert!(body.contains(r#""content":"echo!""#));
    assert!(body.contains(r#""cached_tokens":1"#));
}

#[tokio::test]
async fn model_alias_is_opt_in_and_responses_identify_the_active_model() {
    let (original, _rx) = start().await;
    let (addr, mut rx) = start_with_alias(Some("old")).await;
    for (target, id) in [(original, "old"), (addr, "unrelated"), (addr, "")] {
        let response = read(send_model(target, "test", false, id).await).await;
        assert!(response.starts_with("HTTP/1.1 400"));
    }
    let request = send_model(addr, "test", false, "old").await;
    let job = next(&mut rx).await;
    job.tx.send(Part::Started).await.unwrap();
    job.tx
        .send(Part::Done {
            reason: "stop",
            calls: vec![],
            counts: json!({}),
        })
        .await
        .unwrap();
    let response = read(request).await;
    assert!(response.starts_with("HTTP/1.1 200"));
    let (_, body) = response.split_once("\r\n\r\n").unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(body).unwrap()["model"],
        "test"
    );
}

#[test]
fn server_preset_for_published_1214_shards() {
    let mut args = vec![
        "--model".into(),
        "/dir/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf".into(),
    ];
    assert_eq!(
        server_defaults(&mut args, "legacy"),
        "hayase-deepseek-v4.1-flash-1214"
    );
    assert_eq!(args[0] == "--config", cfg!(feature = "hip"));
    let mut custom = vec![
        "--config".into(),
        "custom.toml".into(),
        "--model".into(),
        args.last().unwrap().clone(),
    ];
    let before = custom.clone();
    server_defaults(&mut custom, "legacy");
    assert_eq!(custom, before);
    let mut old = vec!["--model".into(), "old.gguf".into()];
    assert_eq!(server_defaults(&mut old, "legacy"), "legacy");
    assert_eq!(old.len(), 2);
}

#[cfg(feature = "hip")]
#[test]
fn server_discovers_adjacent_files_and_respects_overrides() {
    let dir = std::env::temp_dir().join(format!("hayase-ds-files-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let files = [
        "tokenizer.json",
        "DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf",
        "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf",
    ];
    for file in files {
        std::fs::write(dir.join(file), []).unwrap();
    }
    for (model, gsq) in [
        (
            "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf",
            false,
        ),
        (
            "DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf",
            false,
        ),
        (
            "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf",
            true,
        ),
    ] {
        let input = vec!["--model".into(), dir.join(model).into_os_string()];
        let mut args = input.clone();
        server_defaults(&mut args, "legacy");
        for (flag, file) in ["--stream-json", "--dspark", "--ple"]
            .into_iter()
            .zip(files)
        {
            assert_eq!(
                args.windows(2)
                    .any(|p| p[0] == flag && p[1] == dir.join(file)),
                flag != "--ple" || gsq
            );
        }
        let mut explicit = input;
        explicit.extend(["--dspark".into(), "other.gguf".into()]);
        server_defaults(&mut explicit, "legacy");
        assert_eq!(explicit.iter().filter(|a| *a == "--dspark").count(), 1);
        assert_eq!(explicit.last().unwrap(), "other.gguf");
    }
    let extra = dir.join("extra");
    std::fs::create_dir(&extra).unwrap();
    let nested = extra.join(files[1]);
    std::fs::rename(dir.join(files[1]), &nested).unwrap();
    let mut args = vec![
        "--model".into(),
        dir.join("DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf")
            .into_os_string(),
    ];
    server_defaults(&mut args, "legacy");
    assert!(
        args.windows(2)
            .any(|p| p[0] == "--dspark" && p[1] == nested)
    );
    std::fs::rename(&nested, dir.join(files[1])).unwrap();
    std::fs::remove_dir(extra).unwrap();
    for file in files {
        std::fs::remove_file(dir.join(file)).unwrap();
    }
    std::fs::remove_dir(dir).unwrap();
}

async fn responses_request(addr: SocketAddr, key: &str, body: Value) -> TcpStream {
    post_request(addr, key, "/v1/responses", body).await
}

async fn post_request(addr: SocketAddr, key: &str, path: &str, body: Value) -> TcpStream {
    let mut s = TcpStream::connect(addr).await.unwrap();
    let data = body.to_string();
    s.write_all(format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{data}",data.len()).as_bytes()).await.unwrap();
    s
}

#[tokio::test]
async fn responses_history_and_events() {
    let (addr, mut jobs) = start().await;
    let mut req = json!({"model":"test","instructions":"system","input":[
 {"role":"developer","content":[{"type":"input_text","text":"dev"}]},
 {"role":"user","content":"sample"},
 {"type":"function_call","name":"lookup","namespace":"demo","arguments":"{}","call_id":"c1"},
 {"type":"function_call_output","call_id":"c1","output":[{"type":"input_text","text":"ok"}]}],
 "max_output_tokens":42,"reasoning":{"effort":"low"},"tools":[{"type":"namespace","name":"demo","tools":[{"type":"function","name":"lookup"}]}],"store":false});
    assert!(
        read(responses_request(addr, "bad", req.clone()).await)
            .await
            .starts_with("HTTP/1.1 401")
    );
    for stream in [false, true] {
        req["stream"] = stream.into();
        let socket = responses_request(addr, "test", req.clone()).await;
        let job = next(&mut jobs).await;
        assert_eq!(job.limit, 42);
        assert_eq!(
            job.data["messages"][3]["tool_calls"][0]["function"]["name"],
            "demo__lookup"
        );
        assert_eq!(job.data["messages"][4]["tool_call_id"], "c1");
        assert_eq!(job.data["reasoning_effort"], "low");
        job.permit.progress.prefill();
        for part in [
            Part::Started,
            Part::Text("reasoning_content", "brief".into()),
            Part::Text("content", "テスト".into()),
            Part::Done {
                reason: "tool_calls",
                calls: vec![
                    json!({"type":"function","id":"c2","function":{"name":"demo__lookup","arguments":"{}"}}),
                ],
                counts: json!({"prompt_tokens":23,"completion_tokens":7,"total_tokens":30,"prompt_tokens_details":{"cached_tokens":5}}),
            },
        ] {
            job.tx.send(part).await.unwrap();
        }
        let response = read(socket).await;
        assert!(response.starts_with("HTTP/1.1 200"));
        let body = response.split_once("\r\n\r\n").unwrap().1;
        assert_eq!(body.contains(": prefill"), stream);
        let v: Value = if stream {
            let events: Vec<Value> = body
                .lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .map(|s| serde_json::from_str(s).unwrap())
                .collect();
            for (i, e) in events.iter().enumerate() {
                assert_eq!(e["sequence_number"], i);
            }
            for kind in [
                "response.created",
                "response.reasoning_summary_text.delta",
                "response.output_text.delta",
                "response.function_call_arguments.done",
                "response.output_item.done",
            ] {
                assert!(events.iter().any(|e| e["type"] == kind));
            }
            let last = events.last().unwrap();
            assert_eq!(last["type"], "response.completed");
            last["response"].clone()
        } else {
            serde_json::from_str(body).unwrap()
        };
        assert_eq!(v["output"][0]["summary"][0]["text"], "brief");
        assert_eq!(v["output"][1]["content"][0]["text"], "テスト");
        assert_eq!(v["output"][2]["namespace"], "demo");
        assert_eq!(v["output"][2]["name"], "lookup");
        assert_eq!(v["output"][2]["call_id"], "c2");
        assert_eq!(v["usage"]["input_tokens_details"]["cached_tokens"], 5);
    }
}

#[tokio::test]
async fn responses_stateless_and_incomplete() {
    let (addr, mut jobs) = start().await;
    for extra in [
        json!({"previous_response_id":"x"}),
        json!({"store":true}),
        json!({"tools":[{"type":"web_search"}]}),
        json!({"input":[{"type":"item_reference","id":"x"}]}),
    ] {
        let mut req = json!({"model":"test","input":"x"});
        req.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        assert!(
            read(responses_request(addr, "test", req).await)
                .await
                .starts_with("HTTP/1.1 400")
        );
    }
    for failed in [true, false] {
        let socket = responses_request(
            addr,
            "test",
            json!({"model":"test","input":"test","stream":true}),
        )
        .await;
        let job = next(&mut jobs).await;
        job.tx.send(Part::Started).await.unwrap();
        if !failed {
            job.tx
                .send(Part::Done {
                    reason: "length",
                    calls: vec![],
                    counts: json!({}),
                })
                .await
                .unwrap();
        }
        drop(job.tx);
        let s = read(socket).await;
        assert!(s.contains(if failed {
            "response.failed"
        } else {
            "response.incomplete"
        }));
        assert!(!s.contains("response.completed"));
    }
}

#[tokio::test]
async fn count_and_context_errors() {
    let (addr, mut jobs) = start().await;
    let req = json!({"model":"test","input":"a","text":{"format":{"type":"json_schema","name":"x","schema":{"type":"object"}}}});
    let path = "/v1/responses/input_tokens";
    assert!(
        read(post_request(addr, "bad", path, req.clone()).await)
            .await
            .starts_with("HTTP/1.1 401")
    );
    let s = post_request(addr, "test", path, req.clone()).await;
    let job = next(&mut jobs).await;
    assert!(job.count_only);
    assert_eq!(job.data["response_format"]["json_schema"]["name"], "x");
    job.tx.send(Part::InputTokens(37)).await.unwrap();
    assert!(read(s).await.contains(r#""input_tokens":37"#));
    drop(job);
    let s = responses_request(addr, "test", req).await;
    let job = next(&mut jobs).await;
    assert!(!job.count_only);
    job.tx.send(Part::Length(262145)).await.unwrap();
    let response = read(s).await;
    assert!(response.contains("context_length_exceeded") && response.contains("262145"));
}

#[tokio::test]
async fn named_tool_response() {
    let (addr, mut jobs) = start().await;
    let s=responses_request(addr,"test",json!({"model":"test","input":"a","tools":[{"type":"function","name":"f"}],"tool_choice":{"type":"function","name":"f"},"parallel_tool_calls":false})).await;
    let job = next(&mut jobs).await;
    assert_eq!(job.data["tool_choice"]["function"]["name"], "f");
    assert_eq!(job.data["parallel_tool_calls"], false);
    job.tx.send(Part::Invalid("end")).await.unwrap();
    assert!(read(s).await.starts_with("HTTP/1.1 400"));
}

#[tokio::test]
async fn prefill_comments_do_not_change_completion() {
    let (addr, mut rx) = start().await;
    for stream in [false, true] {
        let s = send(addr, "test", stream).await;
        let job = next(&mut rx).await;
        job.permit.progress.prefill();
        for part in [
            Part::Started,
            Part::Text("content", "ok".into()),
            Part::Done {
                reason: "stop",
                calls: vec![],
                counts: json!({}),
            },
        ] {
            job.tx.send(part).await.unwrap();
        }
        let response = read(s).await;
        assert_eq!(response.contains(": prefill"), stream);
        assert!(response.contains(r#""content":"ok""#));
        assert_eq!(response.contains("data: [DONE]"), stream);
    }
}

#[tokio::test]
#[ignore = "wall-clock check of queue and SSE deadlines"]
async fn long_queue_and_idle_stream() {
    let (addr, mut rx) = start().await;
    let first = send(addr, "test", false).await;
    let active = next(&mut rx).await;
    let s = send(addr, "test", true).await;
    tokio::time::sleep(Duration::from_secs(31)).await;
    drop((first, active));
    let job = next(&mut rx).await;
    job.tx.send(Part::Started).await.unwrap();
    tokio::time::sleep(Duration::from_secs(12)).await;
    job.tx
        .send(Part::Done {
            reason: "stop",
            calls: vec![],
            counts: json!({}),
        })
        .await
        .unwrap();
    let response = read(s).await;
    assert!(response.starts_with("HTTP/1.1 200"));
    assert!(response.contains(": keep-alive"));
    assert!(response.contains("data: [DONE]"));
}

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
        activity: Arc::new(tokio::sync::Semaphore::new(CAPACITY)),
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
        job.admit.send(()).unwrap();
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
            job.admit.send(()).unwrap();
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
    let b = send(addr, "test", false).await;
    timeout(Duration::from_secs(3), async {
        while rx.len() != 2 {
            tokio::task::yield_now().await
        }
    })
    .await
    .unwrap();
    assert!(
        read(send(addr, "test", false).await)
            .await
            .starts_with("HTTP/1.1 429")
    );
    drop((a, b));
    for _ in 0..2 {
        let job = next(&mut rx).await;
        timeout(Duration::from_secs(3), job.tx.closed())
            .await
            .unwrap();
    }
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
        assert_eq!(body, json!({"status":"ok","context":262144,"busy":busy}));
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
    job.admit.send(()).unwrap();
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

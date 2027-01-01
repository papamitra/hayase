//! Stateless Responses adapter shared by the model-specific chat routes.
//! No loopback HTTP or detached worker: dropping the client drops the chat body.
mod input;
mod output;
use axum::{
    Json, RequestExt,
    body::Body,
    extract::Request,
    http::{StatusCode, header},
    middleware::Next,
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
};
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::convert::Infallible;

fn error(code: StatusCode, msg: &str) -> Response {
    (code,Json(json!({"error":{"type":if code.is_server_error(){"server_error"}else{"invalid_request_error"},"message":msg}}))).into_response()
}

#[derive(Clone)]
pub struct ExtendedChat;

pub async fn serve(req: Request, next: Next) -> Response {
    let (mut parts, body) = req.into_parts();
    let request = Request::from_parts(parts.clone(), body);
    let Json(value) = match request.extract::<Json<Value>, _>().await {
        Ok(v) => v,
        Err(e) => return error(e.status(), "Invalid Responses request body"),
    };
    let input = match input::convert(value) {
        Ok(v) => v,
        Err(msg) => return error(StatusCode::BAD_REQUEST, msg),
    };
    if parts.extensions.get::<ExtendedChat>().is_none()
        && (!input.chat["response_format"].is_null()
            || input.chat["tool_choice"] == "required"
            || input.chat["tool_choice"].is_object())
    {
        return error(
            StatusCode::BAD_REQUEST,
            "This backend does not support forced tools or structured output",
        );
    }
    let count_only = parts.uri.path() == "/v1/responses/input_tokens";
    let mut output = output::Output::new(&input.chat["model"], input.tools);
    parts.headers.remove(header::CONTENT_LENGTH);
    let chat = next
        .run(Request::from_parts(
            parts,
            Body::from(input.chat.to_string()),
        ))
        .await;
    if count_only || !chat.status().is_success() {
        return chat;
    }
    let mut chunks = chat.into_body().into_data_stream();
    // Hayase's local SSE writers produce one JSON data line per event.
    // A body frame can split a UTF-8 sequence or contain multiple events.
    let events = async_stream::stream! {
        for kind in ["response.created","response.in_progress"]{
            let mut v=output.initial(kind);
            output.number(&mut v);
            yield Some(v);
        }
        let mut buf=Vec::new();
        let mut failure=Some("Backend stream ended early");
        'stream: while let Some(Ok(frame))=chunks.next().await{
            for line in frame.split_inclusive(|b|*b==b'\n'){
                buf.extend_from_slice(line);
                if !line.ends_with(b"\n"){continue}
                if buf.trim_ascii()==b": prefill" && input.stream {
                    // Transport comments do not consume a response sequence number.
                    yield None;
                }
                if let Some(data)=buf.strip_prefix(b"data:"){
                    let data=data.trim_ascii();
                    if data==b"[DONE]"{failure=None;break 'stream}
                    let Ok(value)=serde_json::from_slice(data) else{failure=Some("Invalid backend event");break 'stream};
                    let batch=match output.chunk(value){Ok(batch)=>batch,Err(message)=>{failure=Some(message);break 'stream}};
                    for mut v in batch{
                        output.number(&mut v);
                        yield Some(v);
                    }
                }
                buf.clear();
            }
        }
        for v in output.finish(failure){yield Some(v);}
    };
    if input.stream {
        return Sse::new(events.map(|v| {
            let Some(v) = v else {
                return Ok(Event::default().comment("prefill"));
            };
            Ok::<_, Infallible>(
                Event::default()
                    .event(v["type"].as_str().unwrap())
                    .data(v.to_string()),
            )
        }))
        .keep_alive(
            KeepAlive::default()
                .interval(std::time::Duration::from_secs(10))
                .text("keep-alive"),
        )
        .into_response();
    }
    tokio::pin!(events);
    while let Some(event) = events.next().await {
        let Some(mut v) = event else { continue };
        match v["type"].as_str() {
            Some("response.completed" | "response.incomplete") => {
                return Json(v["response"].take()).into_response();
            }
            Some("response.failed") => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"error":v["response"]["error"]})),
                )
                    .into_response();
            }
            _ => {}
        }
    }
    error(StatusCode::INTERNAL_SERVER_ERROR, "Inference failed")
}

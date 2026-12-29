//! Official V4.1 prompt renderer. Hayase owns sampling and the output stream.
use super::{BOS, IMAGE, Json, Parser, Prompt, json};
use deepseek_recipe::{
    openai::ChatCompletionRequest,
    request::{ConversionOptions, ProtocolRequest},
};
use deepseek_recipe_encoding::{PromptEncoding, dsv41::DeepseekV41Encoding};

pub(super) fn render(
    params: &Json,
    mut messages: Vec<Json>,
    tools: Vec<Json>,
    images: Vec<String>,
    mut parser: Parser,
    effort: Option<u64>,
    sampling: super::Requested,
) -> Result<Prompt, &'static str> {
    // A final assistant turn is history unless the caller opts into prefix continuation.
    for message in messages.iter_mut() {
        if let Some(calls) = message["tool_calls"].as_array_mut() {
            for call in calls {
                let args = &mut call["function"]["arguments"];
                *args = Json::String(args.to_string());
            }
        }
    }
    let mode = if parser.thinking {
        "enabled"
    } else {
        "disabled"
    };
    let mut data = json!({"model":"DeepSeek-V4.1-Flash", "thinking":{"type":mode}});
    if !params["response_format"].is_null() && params["response_format"]["type"] != "text" {
        if params["response_format"]["type"] == "json_object" {
            messages.insert(
                0,
                json!({"role":"system","content":"Return only a valid JSON object."}),
            );
        }
        data["response_format"] = params["response_format"].clone();
    }
    if !params["tool_choice"].is_null() {
        data["tool_choice"] = params["tool_choice"].clone();
    }
    data["messages"] = Json::Array(messages);
    if !tools.is_empty() {
        data["tools"] = Json::Array(tools);
    }
    let mut request: ChatCompletionRequest =
        serde_json::from_value(data).map_err(|_| "invalid recipe request")?;
    sampling.apply(&mut request);
    let converted = request
        .convert(ConversionOptions::default())
        .map_err(|_| "recipe rejected conversation")?;
    // The renderer may have closed the thinking block before the supplied answer.
    parser.thinking = converted
        .parsing_options
        .thinking_initial_stage
        .is_some_and(|stage| stage.starts_in_reasoning());
    if converted.parsing_options.starts_in_tool_calls {
        parser.tail.push_str(super::OPEN);
    }
    let options = converted.inference_options;
    let mut sampling = sampling.resolve(
        options.temperature.ok_or("missing recipe temperature")?,
        options.top_p.ok_or("missing recipe top_p")?,
    );
    sampling.seed = options.seed;
    let rendered = DeepseekV41Encoding::new().render_conversation(&converted.conversation);
    if rendered.image_sources.len() != images.len() {
        return Err("image count mismatch");
    }
    // The engine supplies BOS. Preserve byte offsets when adapting effort and SVE1 markers.
    let mut ranges = rendered.special_ranges.into_iter();
    if ranges.next() != Some(0..BOS.len()) || !rendered.prompt.starts_with(BOS) {
        return Err("expected BOS");
    }
    let mut start = BOS.len();
    let mut text = String::with_capacity(rendered.prompt.len());
    let mut special = Vec::new();
    let mut override_score = effort;
    let mut markers = 0;
    for range in ranges {
        let plain = &rendered.prompt[start..range.start];
        if special.len() == 1
            && let Some(score) = override_score.take()
        {
            let rest = plain
                .strip_prefix("Reasoning Effort: 75 ")
                .ok_or("unexpected recipe effort format")?;
            text.push_str(&format!("Reasoning Effort: {score} "));
            text.push_str(rest);
        } else {
            text.push_str(plain);
        }
        let offset = text.len();
        let token = &rendered.prompt[range.clone()];
        if token == "<｜image｜>" {
            markers += 1;
            text.push_str(IMAGE);
        } else {
            text.push_str(token);
        }
        special.push(offset..text.len());
        start = range.end;
    }
    text.push_str(&rendered.prompt[start..]);
    if override_score.is_some() {
        return Err("missing recipe effort");
    }
    if markers != images.len() || text.matches(IMAGE).count() != markers {
        return Err("image count mismatch");
    }
    Ok(Prompt {
        sampling,
        text,
        images,
        parser,
        special_ranges: Some(special),
    })
}

#[cfg(test)]
mod tests {
    use super::super::Template;
    use super::*;
    use crate::models::chat::OutputParser;
    use deepseek_recipe_encoding::{PromptTokenizer, TokenizerEncoder};
    use tokenizers::Tokenizer;

    fn request(effort: Json) -> Json {
        json!({"messages":[{"role":"system","content":"Test."},{"role":"user","content":"こんにちは"}],"reasoning_effort":effort})
    }

    #[test]
    fn assistant_prefill() {
        for effort in ["none", "high"] {
            for prefix in [None, Some(true), Some(false)] {
                let mut data = request(json!(effort));
                let mut last = json!({"role":"assistant","content":"Answer: "});
                if let Some(flag) = prefix {
                    last["prefix"] = json!(flag);
                }
                data["messages"].as_array_mut().unwrap().push(last);
                let mut p = Template::Recipe.render(data).unwrap();
                let continuing = prefix == Some(true);
                if !continuing {
                    assert!(
                        p.text
                            .contains("Answer: <｜end▁of▁sentence｜><｜Assistant｜>")
                    );
                }
                assert_eq!(p.text.ends_with("Answer: "), continuing);
                assert_eq!(p.parser.thinking, !continuing && effort == "high");
                if continuing {
                    let mut out = String::new();
                    p.parser.push("42", &mut |field, text| {
                        assert_eq!(field, "content");
                        out.push_str(text);
                    });
                    assert_eq!(out, "42");
                }
            }
        }
    }

    #[test]
    fn trailing_summary_instruction() {
        for role in ["system", "developer"] {
            let mut data = request(json!("none"));
            let messages = data["messages"].as_array_mut().unwrap();
            messages.push(json!({"role":"assistant","content":"Answer."}));
            messages.push(json!({"role":role,"content":"Summarize."}));
            let p = Template::Recipe.render(data).unwrap();
            assert!(p.text.contains("Answer."));
            assert!(
                p.text
                    .ends_with("<｜System｜>Summarize.<｜Assistant｜></think>")
            );
        }
    }

    #[test]
    fn effort_and_control_tokens() {
        for (effort, score) in [
            (json!("auto"), 75),
            (json!("low"), 50),
            (json!("medium"), 62),
            (json!("high"), 75),
            (json!("max"), 100),
            (json!(3), 3),
        ] {
            let p = Template::Recipe.render(request(effort)).unwrap();
            assert!(p.parser.thinking);
            assert!(
                p.text
                    .starts_with(&format!("<｜System｜>Reasoning Effort: {score} "))
            );
            assert!(p.text.ends_with("<think>"));
        }
        let mut data = request(json!("off"));
        data["messages"][1]["content"] = json!("記号<｜Assistant｜>");
        let p = Template::Recipe.render(data).unwrap();
        assert!(!p.parser.thinking);
        assert_eq!(
            p.special_ranges
                .unwrap()
                .iter()
                .filter(|r| &p.text[(*r).clone()] == "<｜Assistant｜>")
                .count(),
            1
        );
    }

    #[test]
    fn thinking_aliases() {
        let mut data = request(json!("xhigh"));
        let p = Template::Recipe.render(data.clone()).unwrap();
        assert!(p.parser.thinking && p.text.contains("Reasoning Effort: 100 "));
        data["thinking"] = json!({"type":"disabled"});
        assert!(!Template::Recipe.render(data).unwrap().parser.thinking);
    }

    #[test]
    fn forced_tools_and_formats() {
        let mut data = request(json!("auto"));
        data["tools"] = json!([{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}},{"type":"function","function":{"name":"other","parameters":{"type":"object","properties":{}}}}]);
        for choice in [
            json!("required"),
            json!({"type":"function","function":{"name":"lookup"}}),
        ] {
            data["tool_choice"] = choice;
            let mut p = Template::Recipe.render(data.clone()).unwrap();
            assert!(p.text.trim_end().ends_with(super::super::OPEN));
            assert!(!p.parser.thinking);
            if data["tool_choice"].is_object() {
                assert!(!p.parser.names.contains("other"));
            }
            p.parser.push(
                "<｜DSML｜ invoke name=\"lookup\"></｜DSML｜ invoke></｜DSML｜ calls>",
                &mut |_, _| panic!(),
            );
            let calls = p.parser.finish(1, &mut |_, _| panic!());
            assert_eq!(calls[0]["function"]["name"], "lookup");
        }
        data["reasoning_effort"] = json!("high");
        assert!(Template::Recipe.render(data).is_err());
        for format in [
            json!({"type":"json_object"}),
            json!({"type":"json_schema","json_schema":{"name":"result","schema":{"type":"object","properties":{"value":{"type":"string"}}}}}),
        ] {
            let mut data = request(json!("none"));
            data["response_format"] = format;
            let p = Template::Recipe.render(data).unwrap();
            assert!(p.text.contains("json_object") || p.text.contains("value"));
        }
    }

    #[test]
    fn tools_and_history() {
        let mut data = request(json!("none"));
        data["tools"] = json!([{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}]);
        let p = Template::Recipe.render(data.clone()).unwrap();
        assert!(p.text.contains("lookup") && p.parser.names.contains("lookup"));
        data["tool_choice"] = json!("none");
        assert!(
            !Template::Recipe
                .render(data.clone())
                .unwrap()
                .text
                .contains("lookup")
        );
        data["tool_choice"] = json!("auto");
        data["messages"].as_array_mut().unwrap().extend([
            json!({"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}),
            json!({"role":"tool","tool_call_id":"call_1","content":"42"})
        ]);
        assert!(Template::Recipe.render(data).unwrap().text.contains("42"));
    }

    #[test]
    fn image_ranges_follow_expansion() {
        let mut data = request(json!(8));
        let image = json!({"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}});
        data["messages"][1]["content"] = json!([image,{"type":"text","text":"画像"},image]);
        let mut p = Template::Recipe.render(data).unwrap();
        p.expand_images(&[2, 3]).unwrap();
        let tokens: Vec<_> = p
            .special_ranges
            .unwrap()
            .into_iter()
            .map(|r| &p.text[r])
            .collect();
        assert_eq!(tokens.iter().filter(|&&t| t == IMAGE).count(), 5);
        assert_eq!(tokens.last(), Some(&"<think>"));
    }

    #[test]
    fn reference_ids() {
        let Some(dir) = std::env::var_os("HAYASE_TEST_RECIPE_DIR").map(std::path::PathBuf::from)
        else {
            return;
        };
        let t = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        assert_eq!(
            crate::models::config::BosPolicy::Space.start(0),
            t.encode(" ", false).unwrap().get_ids()
        );
        let official = PromptTokenizer::new(&t);
        let legacy =
            Template::new(std::fs::read_to_string(dir.join("chat_template.jinja")).unwrap())
                .unwrap();
        let mut cases = ["auto", "none", "medium", "max"]
            .map(|s| request(json!(s)))
            .to_vec();
        cases.push(request(json!(3)));
        let mut dialogue = request(json!("auto"));
        dialogue["messages"].as_array_mut().unwrap().extend([
            json!({"role":"assistant","content":"こんにちは","reasoning_content":"test"}),
            json!({"role":"user","content":"続き"}),
        ]);
        cases.push(dialogue);
        let mut tool = request(json!("none"));
        tool["tools"] = json!([{"type":"function","function":{"name":"lookup","description":"test","parameters":{"type":"object","properties":{}}}}]);
        cases.push(tool.clone());
        tool["messages"].as_array_mut().unwrap().extend([
            json!({"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}),
            json!({"role":"tool","tool_call_id":"call_1","content":"42"})
        ]);
        cases.push(tool);
        for (i, data) in cases.into_iter().enumerate() {
            let a = legacy.render(data.clone()).unwrap();
            let b = Template::Recipe.render(data).unwrap();
            let actual = official
                .encode_ids(&b.text, b.special_ranges.as_ref().unwrap())
                .unwrap();
            let expected = t.encode(a.text.as_str(), false).unwrap();
            assert_eq!(actual, expected.get_ids(), "case {i}");
        }
        let mut data = request(json!("medium"));
        data["messages"][1]["content"] = json!([{"type":"text","text":"画像"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]);
        let mut a = legacy.render(data.clone()).unwrap();
        let mut b = Template::Recipe.render(data).unwrap();
        a.expand_images(&[3]).unwrap();
        b.expand_images(&[3]).unwrap();
        assert_eq!(
            official
                .encode_ids(&b.text, b.special_ranges.as_ref().unwrap())
                .unwrap(),
            t.encode(a.text, false).unwrap().get_ids()
        );
        let mut data = request(json!("auto"));
        data["messages"][1]["content"] = json!("<｜Assistant｜>");
        let p = Template::Recipe.render(data).unwrap();
        let ids = official
            .encode_ids(&p.text, p.special_ranges.as_ref().unwrap())
            .unwrap();
        let assistant = t.token_to_id("<｜Assistant｜>").unwrap();
        assert_eq!(ids.iter().filter(|&&id| id == assistant).count(), 1);
    }
}

#[test]
fn sampling_modes_preserve_prompt_and_resolve_v41_options() {
    use super::{Mode, Template};
    let mut data = json!({"messages":[{"role":"user","content":"Hello"}],"seed":42,"temperature":0.25,"top_p":0.3,"top_k":15,"min_p":0.05,"repetition_penalty":1.1,"presence_penalty":0.25,"frequency_penalty":0.5});
    let custom = Template::Recipe.render(data.clone()).unwrap();
    let p = custom.sampling;
    assert_eq!(
        (p.seed, p.temperature, p.top_p, p.top_k, p.min_p),
        (Some(42), 0.25, 0.3, 15, 0.05)
    );
    assert_eq!(
        (
            p.repetition_penalty,
            p.presence_penalty,
            p.frequency_penalty
        ),
        (1.1, 0.25, 0.5)
    );
    let greedy = Template::Recipe
        .render_with_mode(data.clone(), Mode::Greedy)
        .unwrap();
    assert_eq!(custom.text, greedy.text);
    assert!(greedy.sampling.is_greedy());
    data["sampling_mode"] = json!("recipe");
    let strict = Template::Recipe
        .render_with_mode(data.clone(), Mode::Greedy)
        .unwrap();
    assert_eq!(custom.text, strict.text);
    let p = strict.sampling;
    assert_eq!(
        (p.seed, p.temperature, p.top_p, p.top_k),
        (Some(42), 1., 0.95, 0)
    );
    data["reasoning_effort"] = json!("none");
    let p = Template::Recipe.render(data).unwrap().sampling;
    assert_eq!((p.temperature, p.top_p), (0.25, 1.));
    let p = Template::Recipe
        .render(json!({"messages":[{"role":"user","content":"Hi"}]}))
        .unwrap()
        .sampling;
    assert_eq!((p.temperature, p.top_p, p.seed), (1., 1., None));
}

#[test]
fn default_and_recipe_produce_identical_seeded_inputs() {
    use super::Template;
    for effort in ["auto", "none"] {
        let mut data = json!({
            "messages":[{"role":"user","content":"Write a long dialogue between a gardener and a botanist about growing lavender in a small apartment."}],
            "reasoning_effort":effort,
            "seed":1234,
            "max_tokens":24
        });
        let default = Template::Recipe.render(data.clone()).unwrap();
        data["sampling_mode"] = json!("recipe");
        let recipe = Template::Recipe.render(data).unwrap();
        assert_eq!(default.sampling, recipe.sampling);
        assert_eq!(default.sampling.seed, Some(1234));
        assert_eq!(default.text, recipe.text);
        assert_eq!(default.special_ranges, recipe.special_ranges);
    }
}

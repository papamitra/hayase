//! Reader for the 1214 llama.cpp DFlash DSpark GGUF with native MXFP4 experts.
//! The tensor names below are aliases in the index. No weights are copied.
use super::*;

pub(super) fn normalize(model: &mut Gguf) -> io::Result<()> {
    let field = |key: &str| model.metadata.get(&format!("dflash.{key}"));
    for key in [
        "expert_weights_norm",
        "has_confidence_head",
        "sample_from_anchor",
        "hyper_connection.single_pass",
    ] {
        if !matches!(field(key), Some(Value::Bool(true))) {
            return Err(invalid(format!("unsupported dflash.{key}")));
        }
    }
    for key in ["swiglu_clamp_exp", "swiglu_clamp_shexp"] {
        if !matches!(field(key), Some(Value::Array(v)) if v.len() == STAGES && v.iter().all(|item| matches!(item, Value::Float(10.))))
        {
            return Err(invalid(format!("unsupported dflash.{key}")));
        }
    }
    if !matches!(field("attention.compress_ratios"), Some(Value::Array(v)) if v.len() == STAGES && v.iter().all(|value| value.as_u64() == Some(0)))
    {
        return Err(invalid("unsupported DFlash attention compression"));
    }
    if model.tensors.contains_key("conf_proj.bias")
        || model.tensors.contains_key("dflash.dspark.confidence.bias")
    {
        return Err(invalid("unexpected DFlash confidence bias"));
    }
    for (short, canonical) in [
        ("fc.weight", CONTEXT_PROJECTION),
        ("enc.output_norm.weight", CONTEXT_NORM),
        ("markov_w1.weight", MARKOV_INPUT),
        ("markov_w2.weight", MARKOV_OUTPUT),
        ("conf_proj.weight", "dflash.dspark.confidence.weight"),
    ] {
        let mut tensor = model
            .tensors
            .remove(short)
            .ok_or_else(|| invalid(format!("missing DFlash tensor {short}")))?;
        if short == "conf_proj.weight" && tensor.dimensions == [(DIM + MARKOV) as u64, 1] {
            tensor.dimensions.pop();
        }
        if model.tensors.insert(canonical.to_owned(), tensor).is_some() {
            return Err(invalid("ambiguous DFlash tensor naming"));
        }
    }
    Ok(())
}

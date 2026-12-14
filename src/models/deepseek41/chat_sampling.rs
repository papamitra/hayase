//! Resolve the OpenAI request once, before any model or prefix-cache work.
use super::Json;
use crate::sampling::Sampling;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Mode {
    Greedy,
    Recipe,
    Custom,
}

impl Mode {
    pub(super) fn parse(value: &str) -> Result<Self, &'static str> {
        match value {
            "greedy" => Ok(Self::Greedy),
            "recipe" => Ok(Self::Recipe),
            "custom" => Ok(Self::Custom),
            _ => Err("invalid sampling_mode"),
        }
    }
}

pub(super) struct Requested {
    mode: Mode,
    values: Sampling,
    temperature: Option<f32>,
    top_p: Option<f32>,
}

impl Requested {
    pub(super) fn parse(data: &Json, default: Mode) -> Result<Self, &'static str> {
        let mode = match &data["sampling_mode"] {
            Json::Null => default,
            Json::String(name) => Mode::parse(name)?,
            _ => return Err("invalid sampling_mode"),
        };
        let mut req = Self {
            mode,
            values: Sampling::default(),
            temperature: None,
            top_p: None,
        };
        if mode == Mode::Greedy {
            return Ok(req);
        }
        let number = |name: &str, min: f32, max: f32, error: &'static str| match &data[name] {
            Json::Null => Ok(None),
            v => v
                .as_f64()
                .map(|x| x as f32)
                .filter(|x| (min..=max).contains(x))
                .map(Some)
                .ok_or(error),
        };
        req.temperature = number("temperature", 0., 2., "invalid temperature")?;
        req.top_p = number("top_p", f32::MIN_POSITIVE, 1., "invalid top_p")?;
        req.values.seed = match &data["seed"] {
            Json::Null => None,
            v if mode == Mode::Custom && v.as_i64() == Some(-1) => None,
            v => Some(
                v.as_u64()
                    .filter(|&n| n <= i64::MAX as u64)
                    .ok_or("invalid seed")?,
            ),
        };
        if mode == Mode::Custom {
            req.values.top_k = match &data["top_k"] {
                Json::Null => 0,
                v if v.as_i64() == Some(-1) => 0,
                v => v
                    .as_u64()
                    .and_then(|x| u32::try_from(x).ok())
                    .ok_or("invalid top_k")?,
            };
            req.values.min_p = number("min_p", 0., 1., "invalid min_p")?.unwrap_or(0.);
            req.values.repetition_penalty = number(
                "repetition_penalty",
                0.01,
                100.,
                "invalid repetition_penalty",
            )?
            .unwrap_or(1.);
            req.values.frequency_penalty =
                number("frequency_penalty", -2., 2., "invalid frequency_penalty")?.unwrap_or(0.);
            req.values.presence_penalty =
                number("presence_penalty", -2., 2., "invalid presence_penalty")?.unwrap_or(0.);
        }
        Ok(req)
    }

    pub(super) fn jinja(self) -> Result<Sampling, &'static str> {
        if self.mode == Mode::Recipe {
            return Err("recipe sampling requires recipe backend");
        }
        Ok(self.resolve(1., 1.))
    }

    #[cfg(feature = "deepseek-recipe")]
    pub(super) fn apply(&self, request: &mut deepseek_recipe::openai::ChatCompletionRequest) {
        request.temperature = self.temperature;
        request.top_p = self.top_p;
        request.seed = self.values.seed;
    }

    pub(super) fn resolve(mut self, temperature: f32, top_p: f32) -> Sampling {
        if self.mode == Mode::Greedy {
            return Sampling::default();
        }
        if self.mode == Mode::Recipe {
            self.values.temperature = temperature;
            self.values.top_p = top_p;
        } else {
            self.values.temperature = self.temperature.unwrap_or(temperature);
            self.values.top_p = self.top_p.unwrap_or(top_p);
        }
        self.values
    }
}

#[test]
fn invalid_settings_are_rejected_before_inference() {
    use serde_json::json;
    for data in [
        json!({"sampling_mode":"unknown"}),
        json!({"seed":-2}),
        json!({"top_p":0}),
        json!({"temperature":2.1}),
        json!({"min_p":1.1}),
        json!({"top_k":2.5}),
        json!({"repetition_penalty":0}),
        json!({"frequency_penalty":3}),
        json!({"presence_penalty":-3}),
    ] {
        assert!(Requested::parse(&data, Mode::Custom).is_err());
    }
    let p = Requested::parse(&json!({"seed":-1,"temperature":0,"top_k":-1}), Mode::Custom)
        .unwrap()
        .jinja()
        .unwrap();
    assert!(p.is_greedy());
    assert_eq!(p.seed, None);
    assert!(
        Requested::parse(&json!({}), Mode::Recipe)
            .unwrap()
            .jinja()
            .is_err()
    );
}

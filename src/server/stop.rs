// Only buffer the suffix that might begin a stop sequence on the next delta.
#[derive(Default)]
pub(super) struct Stops {
    patterns: Vec<String>,
    pending: String,
    pub matched: bool,
}
impl Stops {
    pub fn parse(value: &serde_json::Value) -> Result<Self, &'static str> {
        let list = match value {
            serde_json::Value::Null => return Ok(Self::default()),
            serde_json::Value::String(_) => std::slice::from_ref(value),
            serde_json::Value::Array(a) if a.len() <= 64 => a.as_slice(),
            _ => return Err("Expected a stop string or up to 64 stop strings"),
        };
        let mut stops = Self::default();
        for s in list {
            let s = s
                .as_str()
                .filter(|s| !s.is_empty() && s.len() <= 1024)
                .ok_or("Expected a non-empty stop string of at most 1024 bytes")?;
            stops.patterns.push(s.to_owned());
        }
        Ok(stops)
    }
    pub fn push(&mut self, s: &str, mut emit: impl FnMut(&str)) {
        if self.matched {
            return;
        }
        if self.patterns.is_empty() {
            return emit(s);
        }
        self.pending.push_str(s);
        if let Some(end) = self
            .patterns
            .iter()
            .filter_map(|p| self.pending.find(p))
            .min()
        {
            if end > 0 {
                emit(&self.pending[..end]);
            }
            self.pending.clear();
            self.matched = true;
            return;
        }
        let keep = self
            .patterns
            .iter()
            .map(|p| {
                let n = self.pending.len().min(p.len() - 1);
                (1..=n)
                    .rev()
                    .find(|&i| self.pending.as_bytes().ends_with(&p.as_bytes()[..i]))
                    .unwrap_or(0)
            })
            .max()
            .unwrap_or(0);
        let end = self.pending.len() - keep;
        if end > 0 {
            emit(&self.pending[..end]);
            self.pending.drain(..end);
        }
    }
    pub fn finish(&mut self, emit: impl FnOnce(&str)) {
        if !self.pending.is_empty() {
            emit(&self.pending);
            self.pending.clear();
        }
    }
}
#[cfg(test)]
#[test]
fn unicode_and_overlapping_stops() {
    use serde_json::json;
    for (parts, expected, matched) in [
        (vec!["A終", "了B", "C"], "A", true),
        (vec!["A終", "端STOP!"], "A終端", true),
        (vec!["A終"], "A終", false),
        (vec!["STOP終了"], "", true),
    ] {
        let mut stops = Stops::parse(&json!(["終了", "STOP", "STOP!"])).unwrap();
        let mut out = String::new();
        for s in parts {
            stops.push(s, |x| out.push_str(x));
        }
        stops.finish(|x| out.push_str(x));
        assert_eq!((out.as_str(), stops.matched), (expected, matched));
    }
    assert!(Stops::parse(&json!([""])).is_err());
}

// The recipe renders the schema. Hold back structured content until it validates,
// so neither an SSE client nor a non-streaming caller receives malformed JSON.
use super::*;
pub(super) struct Structured {
    pub text: String,
    schema: Option<jsonschema::Validator>,
}
impl Structured {
    pub fn parse(format: &Value) -> Result<Option<Self>, &'static str> {
        let schema = match format["type"].as_str() {
            None if format.is_null() => return Ok(None),
            Some("text") => return Ok(None),
            Some("json_object") => None,
            Some("json_schema") => {
                let schema = &format["json_schema"]["schema"];
                if !schema.is_object() {
                    return Err("Expected JSON schema object");
                }
                // jsonschema is built without HTTP or file resolution.
                Some(jsonschema::validator_for(schema).map_err(|_| "Invalid JSON schema")?)
            }
            _ => return Err("Unsupported response_format"),
        };
        Ok(Some(Self {
            text: String::new(),
            schema,
        }))
    }
    pub fn valid(&self) -> bool {
        let Ok(v) = serde_json::from_str::<Value>(&self.text) else {
            return false;
        };
        self.schema
            .as_ref()
            .map_or_else(|| v.is_object(), |s| s.is_valid(&v))
    }
}
#[test]
fn check_object_and_schema() {
    let mut f = Structured::parse(&json!({"type":"json_object"}))
        .unwrap()
        .unwrap();
    f.text = "[]".into();
    assert!(!f.valid());
    f.text = "{}".into();
    assert!(f.valid());
    let mut f = Structured::parse(
        &json!({"type":"json_schema","json_schema":{"schema":{"type":"object","required":["v"]}}}),
    )
    .unwrap()
    .unwrap();
    f.text = "{}".into();
    assert!(!f.valid());
    f.text = r#"{"v":1}"#.into();
    assert!(f.valid());
}

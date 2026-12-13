//! Deterministic sorted-key JSON pretty-printer over [`ojas_io::JsonValue`].
//!
//! Object entries are sorted lexicographically by key at every nesting level so
//! serialization output is reproducible across runs and platforms.

use std::fmt::Write as _;

use ojas_io::{JsonNumber, JsonValue};

/// Serialize `value` to deterministic pretty-printed JSON with 2-space
/// indentation, lexicographically sorted object keys, and a trailing newline.
pub fn to_pretty_json(value: &JsonValue) -> String {
    let mut out = String::new();
    write_pretty(value, &mut out, 0);
    out.push('\n');
    out
}

fn write_pretty(value: &JsonValue, out: &mut String, indent: usize) {
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Number(JsonNumber::U64(n)) => {
            let _ = write!(out, "{n}");
        }
        JsonValue::Number(JsonNumber::I64(n)) => {
            let _ = write!(out, "{n}");
        }
        JsonValue::Number(JsonNumber::F64(f)) => {
            if f.is_nan() {
                out.push_str("\"NaN\"");
            } else if f.is_infinite() {
                out.push_str(if *f > 0.0 { "\"inf\"" } else { "\"-inf\"" });
            } else {
                let _ = write!(out, "{f:?}");
            }
        }
        JsonValue::String(s) => out.push_str(&ojas_io::quote(s)),
        JsonValue::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push_str("[\n");
            let child_indent = indent + 2;
            for (i, item) in items.iter().enumerate() {
                push_indent(out, child_indent);
                write_pretty(item, out, child_indent);
                if i + 1 < items.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            push_indent(out, indent);
            out.push(']');
        }
        JsonValue::Object(fields) => {
            if fields.is_empty() {
                out.push_str("{}");
                return;
            }
            let mut sorted: Vec<(&str, &JsonValue)> =
                fields.iter().map(|(k, v)| (k.as_str(), v)).collect();
            sorted.sort_by_key(|(a, _)| *a);

            out.push_str("{\n");
            let child_indent = indent + 2;
            for (i, (k, v)) in sorted.iter().enumerate() {
                push_indent(out, child_indent);
                out.push_str(&ojas_io::quote(k));
                out.push_str(": ");
                write_pretty(v, out, child_indent);
                if i + 1 < sorted.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            push_indent(out, indent);
            out.push('}');
        }
    }
}

fn push_indent(out: &mut String, spaces: usize) {
    for _ in 0..spaces {
        out.push(' ');
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_io::{parse_json, JsonObj};

    #[test]
    fn pretty_prints_sorted_keys_and_nested_containers() {
        let value = JsonValue::from(
            JsonObj::new()
                .with("z", 1u32)
                .with(
                    "a",
                    JsonObj::new()
                        .with("second", true)
                        .with("first", JsonValue::Null)
                        .with("empty_obj", JsonObj::new())
                        .with("empty_arr", Vec::<JsonValue>::new()),
                )
                .with("m", vec![JsonValue::from(-5i64), JsonValue::from(1.5f64)]),
        );

        let rendered = to_pretty_json(&value);
        let expected = concat!(
            "{\n",
            "  \"a\": {\n",
            "    \"empty_arr\": [],\n",
            "    \"empty_obj\": {},\n",
            "    \"first\": null,\n",
            "    \"second\": true\n",
            "  },\n",
            "  \"m\": [\n",
            "    -5,\n",
            "    1.5\n",
            "  ],\n",
            "  \"z\": 1\n",
            "}\n",
        );
        assert_eq!(rendered, expected);
    }

    #[test]
    fn escapes_strings_with_ojas_io_quote_and_round_trips() {
        let tricky_key = "k\"\\\n\t";
        let tricky_val = "line1\nline2\r\t\"\\ \x08\x0c\x01é";
        let value = JsonValue::from(JsonObj::new().with(tricky_key, tricky_val));

        let rendered = to_pretty_json(&value);
        let expected = format!(
            "{{\n  {}: {}\n}}\n",
            ojas_io::quote(tricky_key),
            ojas_io::quote(tricky_val)
        );
        assert_eq!(rendered, expected);
        assert!(rendered.contains("\\u0008\\u000c\\u0001é"));

        let parsed = parse_json(&rendered).unwrap();
        assert_eq!(
            parsed.get(tricky_key).unwrap().as_str().unwrap(),
            tricky_val
        );
    }

    #[test]
    fn formats_non_finite_floats_as_json_strings() {
        let value = JsonValue::from(vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY]);
        assert_eq!(
            to_pretty_json(&value),
            "[\n  \"NaN\",\n  \"inf\",\n  \"-inf\"\n]\n"
        );
    }
}

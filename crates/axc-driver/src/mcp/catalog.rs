//! MCP protocol surface: `initialize`, `ping`, `tools/list` and the tool catalog.
//!
//! The input schemas are written by hand. `schemas_match_request_structs` keeps them in
//! step with the serde request structs, which all reject unknown fields.

use serde_json::{json, Value};

/// Protocol revisions this server implements, newest first.
///
/// 2025-03-26 is absent because it requires JSON-RPC batching, which is not supported.
pub const PROTOCOL_VERSIONS: &[&str] = &["2025-11-25", "2025-06-18", "2024-11-05"];

const INSTRUCTIONS: &str = "Compile, benchmark and tune AXIOM-Compute (.axc) GPU kernels. \
Start with load_source to see a kernel's buffers and @strategy holes, then bench_variant for one \
assignment or grid_search for all of them. Use verify_rewrite to check a hand-edited kernel \
against the original. Paths are relative to the server's working directory.";

/// Result of `initialize`: the client's version if supported, otherwise our newest.
pub fn initialize_result(params: &Value) -> Value {
    let requested: Option<&str> = params.get("protocolVersion").and_then(Value::as_str);
    let version: &str = PROTOCOL_VERSIONS
        .iter()
        .copied()
        .find(|v| Some(*v) == requested)
        .unwrap_or(PROTOCOL_VERSIONS[0]);
    json!({
        "protocolVersion": version,
        "capabilities": { "tools": {} },
        "serverInfo": { "name": "axc-mcp", "version": env!("CARGO_PKG_VERSION") },
        "instructions": INSTRUCTIONS,
    })
}

/// Result of `tools/list`. The catalog is small, so it is never paginated.
pub fn tools_list_result() -> Value {
    json!({ "tools": tools() })
}

/// Wrap a tool handler's outcome in a `tools/call` result.
///
/// Failures are reported with `isError` rather than as protocol errors, so the model sees
/// the message and can correct its arguments.
pub fn call_result(outcome: Result<Value, Value>) -> Value {
    let (body, is_error): (Value, bool) = match outcome {
        Ok(v) => (v, false),
        Err(v) => (v, true),
    };
    json!({ "content": [{ "type": "text", "text": body.to_string() }], "isError": is_error })
}

fn object(properties: Value, required: &[&str]) -> Value {
    json!({
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": false,
    })
}

fn string(description: &str) -> Value {
    json!({ "type": "string", "description": description })
}

fn byte_sizes(description: &str) -> Value {
    json!({ "type": "array", "items": { "type": "integer", "minimum": 0 }, "description": description })
}

fn assignments() -> Value {
    json!({
        "type": "object",
        "additionalProperties": { "type": "integer" },
        "description": "Value for each @strategy hole, e.g. {\"workgroup_x\": 64}. A missing hole uses its first candidate.",
    })
}

fn workgroups(description: &str) -> Value {
    json!({
        "type": "array", "items": { "type": "integer", "minimum": 0 },
        "minItems": 3, "maxItems": 3, "description": description,
    })
}

/// Build a schema for a tool that reads one kernel source, plus `extra` properties.
fn source_object(extra: Value, required: &[&str]) -> Value {
    let mut props: Value = json!({
        "source": string("Inline .axc source. Give exactly one of source or path."),
        "path": string("Path to a .axc file. Give exactly one of source or path."),
        "kernel": string("Kernel name. Required when the source defines more than one."),
    });
    if let (Value::Object(p), Value::Object(e)) = (&mut props, extra) {
        p.extend(e);
    }
    object(props, required)
}

fn tool(name: &str, description: &str, read_only: bool, schema: Value) -> Value {
    json!({
        "name": name,
        "description": description,
        "inputSchema": schema,
        "annotations": { "readOnlyHint": read_only, "openWorldHint": false },
    })
}

const PUSH_CONSTANTS: &str =
    "Base64 push-constant bytes, laid out as load_source reports. Default: all zero.";

fn tools() -> Vec<Value> {
    vec![
        tool(
            "load_source",
            "Parse a kernel and return its buffers, push constants, workgroup size and @strategy holes.",
            true,
            source_object(json!({}), &[]),
        ),
        tool(
            "enumerate_variants",
            "List every combination of @strategy hole values.",
            true,
            source_object(json!({}), &[]),
        ),
        tool(
            "compile_variant",
            "Compile one assignment of hole values to validated SPIR-V, returned as base64.",
            true,
            source_object(json!({ "assignments": assignments() }), &[]),
        ),
        tool(
            "bench_variant",
            "Run one assignment on the local GPU and return its timings. Known kernels (saxpy, \
             vector_add) are also checked against a CPU reference; see correctness.status.",
            true,
            source_object(
                json!({
                    "assignments": assignments(),
                    "input_sizes": byte_sizes("Size in bytes of each buffer, in binding order."),
                    "sample_count": { "type": "integer", "minimum": 1, "description": "Number of timed runs." },
                    "workgroup_override": workgroups("Dispatch size [x, y, z] in workgroups."),
                    "push_constants_base64": string(PUSH_CONSTANTS),
                    "output_sizes": byte_sizes("Readback size in bytes of each buffer. Default: input_sizes."),
                }),
                &["input_sizes", "sample_count"],
            ),
        ),
        tool(
            "grid_search",
            "Compile and time every @strategy combination on the local GPU, rank them, and record \
             the result in the optimization history. A variant that cannot be resolved, compiled, \
             prepared on this device (for example `Requirements: SubgroupSizeMismatch`), checked or \
             timed is invalid and the search goes on; there is no fallback winner. When no variant is \
             valid the call is a JSON-RPC error whose `data.statuses` lists every variant's status.",
            false,
            source_object(
                json!({
                    "holes_override": {
                        "type": "object",
                        "additionalProperties": { "type": "array", "items": { "type": "integer" } },
                        "description": "Replaces all of the kernel's holes with these candidate lists.",
                    },
                    "input_sizes": byte_sizes("Size in bytes of each buffer, in binding order."),
                    "sample_count": { "type": "integer", "minimum": 1, "description": "Number of timed runs per variant." },
                    "correctness": string("\"none\", \"bit-exact\" or \"fp-tol:<ulp>\"."),
                }),
                &[],
            ),
        ),
        tool(
            "optimization_history",
            "Return earlier grid_search results for a source file.",
            true,
            object(json!({ "source_path": string("Path to the .axc file.") }), &["source_path"]),
        ),
        tool(
            "verify_rewrite",
            "Run an original and a rewritten kernel on the same generated inputs and report \
             whether their outputs agree within a tolerance.",
            true,
            object(
                json!({
                    "original_source": string("Inline original source. Give exactly one of original_source or original_path."),
                    "original_path": string("Path to the original .axc file."),
                    "rewritten_source": string("Inline rewritten source. Give exactly one of rewritten_source or rewritten_path."),
                    "rewritten_path": string("Path to the rewritten .axc file."),
                    "assignments": assignments(),
                    "tolerance": string("\"bit-exact\" (default), \"ulp:N\" or \"rel:EPS\"."),
                    "buffer_sizes": byte_sizes("Size in bytes of each buffer, in binding order."),
                    "output_sizes": byte_sizes("Readback size in bytes of each buffer. Default: buffer_sizes."),
                    "workgroups": workgroups("Dispatch size [x, y, z]. Required for kernels using shared memory or cooperative matrices."),
                    "push_constants_base64": string(PUSH_CONSTANTS),
                    "seed": { "type": "integer", "minimum": 0, "description": "Input generator seed. Default 0." },
                    "kernel": string("Kernel name, used in both sources."),
                }),
                &["buffer_sizes"],
            ),
        ),
        tool(
            "append_optimization_log",
            "Append a measured result to the kernel's @optimization_log block. Edits the source file.",
            false,
            object(
                json!({
                    "source_path": string("Path to the .axc file to edit."),
                    "kernel": string("Kernel name."),
                    "metric": { "type": "integer", "description": "Measured value, in unit." },
                    "unit": { "type": "string", "enum": ["mtflops", "pct_milli", "ns", "us", "ms", "bytes"] },
                    "verdict": {
                        "type": "string",
                        "enum": ["PASS", "FAIL", "REJECT", "SKIPPED", "NONDETERMINISTIC_ORACLE", "ERROR", "REGRESS"],
                    },
                    "ts": string("RFC 3339 timestamp. Default: now."),
                    "note": string("Free-text note."),
                }),
                &["source_path", "kernel", "metric", "unit", "verdict"],
            ),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp::{dispatch, tools as t};
    use std::collections::BTreeSet;

    /// serde's unknown-field error names every field a struct accepts.
    fn fields<T: serde::de::DeserializeOwned>() -> BTreeSet<String> {
        let err: String = match serde_json::from_value::<T>(json!({ "zz_unknown": 1 })) {
            Ok(_) => panic!("request struct must reject unknown fields"),
            Err(e) => e.to_string(),
        };
        err.split('`').skip(1).step_by(2).filter(|f| *f != "zz_unknown").map(str::to_owned).collect()
    }

    #[test]
    fn schemas_match_request_structs() {
        let structs: Vec<(&str, BTreeSet<String>)> = vec![
            ("load_source", fields::<t::load_source::LoadSourceRequest>()),
            ("enumerate_variants", fields::<t::enumerate_variants::EnumerateVariantsRequest>()),
            ("compile_variant", fields::<t::compile_variant::CompileVariantRequest>()),
            ("bench_variant", fields::<t::bench_variant::BenchVariantRequest>()),
            ("grid_search", fields::<t::grid_search::GridSearchRequest>()),
            ("optimization_history", fields::<t::optimization_history::OptHistoryRequest>()),
            ("verify_rewrite", fields::<t::verify_rewrite::VerifyRewriteRequest>()),
            ("append_optimization_log", fields::<t::append_optimization_log::AppendOptimizationLogRequest>()),
        ];
        let listed: Vec<Value> = tools();
        let names: Vec<&str> = listed.iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(names, dispatch::TOOL_METHODS);
        assert_eq!(names, structs.iter().map(|s| s.0).collect::<Vec<_>>());
        for (tool, (name, expected)) in listed.iter().zip(&structs) {
            let schema: &Value = &tool["inputSchema"];
            let props: BTreeSet<String> =
                schema["properties"].as_object().unwrap().keys().cloned().collect();
            assert_eq!(&props, expected, "{name}: schema and request struct differ");
            for r in schema["required"].as_array().unwrap() {
                assert!(props.contains(r.as_str().unwrap()), "{name}: unknown required field {r}");
            }
        }
    }

    #[test]
    fn version_negotiation() {
        let v = |p: Value| initialize_result(&p)["protocolVersion"].as_str().unwrap().to_owned();
        assert_eq!(v(json!({ "protocolVersion": "2024-11-05" })), "2024-11-05");
        assert_eq!(v(json!({ "protocolVersion": "2099-01-01" })), PROTOCOL_VERSIONS[0]);
        assert_eq!(v(Value::Null), PROTOCOL_VERSIONS[0]);
    }
}

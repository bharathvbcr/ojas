//! No f32 operation in the `Numerics::Exact` shader is left to the compiler.
//!
//! WGSL lets an implementation fuse and reassociate float operations however
//! the source is laid out (15.7.5), and wgpu compiles Metal shaders with fast
//! math on. The shader once relied on writing `let p = a * b; acc = acc + p;`
//! as two statements, and Apple GPUs fused them. Every f32 operation now goes
//! through the `ex_*` helpers; this reads the parsed module, so a new kernel
//! with a bare `+` fails here on every platform, not only on a Mac.

use ojas_kernels::{wgsl_module, WgslModule};
use wgpu::naga;

/// The only functions that may hold a raw f32 operation.
const HELPERS: [&str; 3] = ["ex_add", "ex_sub", "ex_mul"];
/// Built-ins whose f32 result WGSL defines exactly.
const EXACT_BUILTINS: [naga::MathFunction; 1] = [naga::MathFunction::Round];

/// `function: what` for each raw f32 operation outside [`HELPERS`], and how
/// many f32 operations were seen in all.
fn raw_f32_operations(source: &str) -> (Vec<String>, usize) {
    let module = naga::front::wgsl::parse_str(source).expect("the shader parses");
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("the shader validates");
    let mut raw = Vec::new();
    let mut seen = 0usize;
    let functions = module
        .functions
        .iter()
        .map(|(h, f)| (f.name.clone().unwrap_or_default(), f, &info[h]))
        .chain(
            module
                .entry_points
                .iter()
                .enumerate()
                .map(|(i, e)| (e.name.clone(), &e.function, info.get_entry_point(i))),
        );
    for (name, function, types) in functions {
        for (handle, expression) in function.expressions.iter() {
            let is_f32 = types[handle].ty.inner_with(&module.types).scalar_kind()
                == Some(naga::ScalarKind::Float);
            if !is_f32 {
                continue;
            }
            let what = match expression {
                naga::Expression::Binary { op, .. } => format!("{op:?}"),
                naga::Expression::Math { fun, .. } if !EXACT_BUILTINS.contains(fun) => {
                    format!("{fun:?}")
                }
                _ => continue,
            };
            seen += 1;
            if !HELPERS.contains(&name.as_str()) {
                raw.push(format!("{name}: {what}"));
            }
        }
    }
    (raw, seen)
}

#[test]
fn every_f32_operation_goes_through_a_helper() {
    let source = wgsl_module(WgslModule::Exact).unwrap();
    // common.wgsl's f32 helpers are shared with the Fast modules. They are
    // declared in this module too; the Exact kernels must not call them.
    let exact = source
        .split_once("// Fixed-order, non-FMA Numerics::Exact kernels")
        .expect("exact.wgsl follows common.wgsl")
        .1;
    let own: Vec<&str> = exact
        .lines()
        .filter_map(|l| l.strip_prefix("fn "))
        .filter_map(|l| l.split('(').next())
        .collect();
    assert!(
        own.contains(&"ex_mul") && own.contains(&"exact_gemm"),
        "{own:?}"
    );
    let (raw, seen) = raw_f32_operations(&source);
    let (mine, shared): (Vec<&str>, Vec<&str>) = raw
        .iter()
        .map(String::as_str)
        .partition(|r| own.contains(&r.split(':').next().unwrap_or("")));
    assert!(
        mine.is_empty(),
        "raw f32 operations in exact.wgsl: {mine:?}"
    );
    assert!(
        seen > HELPERS.len(),
        "the scan saw too few f32 operations: {seen}"
    );
    assert!(
        !shared.is_empty(),
        "common.wgsl's own f32 helpers were not seen"
    );
    for r in shared {
        let name = r.split(':').next().unwrap_or("");
        let called = exact
            .lines()
            .map(|l| l.split("//").next().unwrap_or(""))
            .any(|l| {
                l.match_indices(&format!("{name}(")).any(|(at, _)| {
                    !l[..at].ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_')
                })
            });
        assert!(
            !called,
            "exact.wgsl calls common.wgsl's {name}, which has raw f32 operations"
        );
    }
}

#[test]
fn the_scan_finds_a_planted_operation() {
    let shader = |body: &str| {
        format!(
            "@group(0) @binding(0) var<storage, read_write> y: array<f32>;\n\
             @compute @workgroup_size(1) fn planted() {{ {body} }}\n"
        )
    };
    let cases = [
        (
            "let p = y[0] * y[1]; y[2] = y[2] + p;",
            vec!["planted: Multiply", "planted: Add"],
        ),
        ("y[0] = sqrt(y[1]);", vec!["planted: Sqrt"]),
        ("y[0] = y[1] / y[2];", vec!["planted: Divide"]),
        ("y[0] = round(y[1]);", vec![]),
        ("y[1u + 2u] = 1.0;", vec![]),
    ];
    for (body, want) in cases {
        assert_eq!(raw_f32_operations(&shader(body)).0, want, "{body}");
    }
}

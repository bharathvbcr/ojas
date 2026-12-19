//! `OP_CONTROL`: pooled control-plane commands (`SetModelRoot`, `SetPluginRoot`,
//! `SetCUDAPlugin`, `ClearCUDAPlugin`).
//!
//! Routing control-plane setters through Gusset's worker pool ensures every
//! call runs inside `callGate`, honors context cancellation and `Close` drain,
//! and returns per-call errors without touching process-global `LAST_ERROR`.

use crate::gate::Check;
use crate::wire::{required, tag, Fields, Kind, Reader};

/// Sub-command: configure the model root directory (`session::set_model_root`).
pub const CONTROL_SET_MODEL_ROOT: u32 = 1;
/// Sub-command: configure the trusted plugin root directory (`plugin::set_plugin_root`).
pub const CONTROL_SET_PLUGIN_ROOT: u32 = 2;
/// Sub-command: resolve, verify, handshake, and activate a CUDA plugin (`plugin::set_cuda_plugin`).
pub const CONTROL_SET_CUDA_PLUGIN: u32 = 3;
/// Sub-command: deactivate the currently active CUDA plugin (`plugin::clear_cuda_plugin`).
pub const CONTROL_CLEAR_CUDA_PLUGIN: u32 = 4;

const PATH_FIELDS: [(u32, &str, Kind); 1] = [(tag::PATH, "path", Kind::Str)];

/// Dispatch one `OP_CONTROL` request: `subcmd: u32`, followed by a TLV record
/// for path-taking commands or empty for `CONTROL_CLEAR_CUDA_PLUGIN`.
pub fn control_request(input: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(input);
    let subcmd = r.u32()?;
    match subcmd {
        CONTROL_SET_MODEL_ROOT => {
            let f = Fields::read(&mut r, &PATH_FIELDS)?;
            r.finish()?;
            let path = required(f.str(tag::PATH), tag::PATH)?;
            crate::session::set_model_root(path)?;
            Ok(Vec::new())
        }
        CONTROL_SET_PLUGIN_ROOT => {
            let f = Fields::read(&mut r, &PATH_FIELDS)?;
            r.finish()?;
            let path = required(f.str(tag::PATH), tag::PATH)?;
            crate::plugin::set_plugin_root(path)?;
            Ok(Vec::new())
        }
        CONTROL_SET_CUDA_PLUGIN => {
            let f = Fields::read(&mut r, &PATH_FIELDS)?;
            r.finish()?;
            let path = required(f.str(tag::PATH), tag::PATH)?;
            crate::plugin::set_cuda_plugin(path)?;
            Ok(Vec::new())
        }
        CONTROL_CLEAR_CUDA_PLUGIN => {
            r.finish()?;
            crate::plugin::clear_cuda_plugin();
            Ok(Vec::new())
        }
        other => Err(format!("control: unknown subcommand {other}")),
    }
}

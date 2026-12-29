//! The clock of the engines: the standard library's, and JavaScript's in browsers, where the
//! standard library has none and its `Instant::now` panics.

#[cfg(not(all(target_family = "wasm", target_os = "unknown", feature = "wasm_js")))]
pub(crate) use std::time::Instant;
#[cfg(all(target_family = "wasm", target_os = "unknown", feature = "wasm_js"))]
pub(crate) use web_time::Instant;

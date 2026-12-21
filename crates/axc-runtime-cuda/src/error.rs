//! Errors of the CUDA runtime.

use crate::nvml::IdleReport;

/// Why the launch check refused (E1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum IndexBaseRefusal {
    /// A divisor of the bound evaluated to 0.
    #[error("a divisor of the bound is 0")]
    DivByZero,
    /// An intermediate value of the bound overflowed u64.
    #[error("the bound overflows u64")]
    Overflow,
    /// The bound exceeds 2^32.
    #[error("the bound is {value}, above 2^32 = 4294967296")]
    BoundAbove2p32 { value: u64 },
}

/// Everything that can go wrong loading, compiling, binding or launching.
#[derive(Debug, Clone, thiserror::Error, miette::Diagnostic)]
pub enum CudaError {
    // ── loading ─────────────────────────────────────────────────────────────
    /// A shared library could not be opened under any of the tried names.
    #[error("cannot load `{lib}`; tried {tried:?}")]
    LibraryNotFound { lib: String, tried: Vec<String> },
    /// A library opened but lacks a symbol.
    #[error("`{lib}` has no symbol `{symbol}`")]
    SymbolMissing { lib: String, symbol: String },
    /// Every NVRTC found is newer than the installed driver can run.
    #[error("every NVRTC found is newer than the driver's CUDA version {driver}: {candidates:?}")]
    NvrtcNewerThanDriver { candidates: Vec<String>, driver: u32 },

    // ── device ──────────────────────────────────────────────────────────────
    /// A CUDA driver call failed.
    #[error("CUDA driver call `{call}` failed: {name} ({code})")]
    Driver { call: &'static str, code: i32, name: String },
    /// No CUDA device at the requested ordinal.
    #[error("no CUDA device available")]
    NoDevice,
    /// Compute capability below 8.0, or nothing NVRTC lists can run on it.
    #[error("unsupported compute capability {}.{}: {reason}", cc.0, cc.1)]
    UnsupportedComputeCapability { cc: (u32, u32), reason: String },
    /// The warp size is not 32.
    #[error("unsupported warp size {got}; the CUDA backend assumes 32")]
    UnsupportedWarpSize { got: u32 },

    // ── compilation ─────────────────────────────────────────────────────────
    /// NVRTC rejected the source.
    #[error("NVRTC compilation failed:\n{log}")]
    NvrtcCompile { log: String },
    /// An NVRTC call failed for a reason other than the source.
    #[error("NVRTC call `{call}` failed: {message} ({code})")]
    Nvrtc { call: &'static str, code: i32, message: String },
    /// The artifact's sidecar schema is not the CUDA one.
    #[error("kernel metadata schema_version {got}, expected {expected}")]
    MetaSchemaMismatch { got: u32, expected: u32 },

    /// E1 (design 3.9): a schema-1002 sidecar whose `source_hash` is not the hash of the source it is loaded with, refused
    /// before NVRTC.
    #[error("kernel `{kernel}`: the sidecar's source_hash {expected:#018x} is not the hash of the source ({got:#018x})")]
    SourceHashMismatch { kernel: String, expected: u64, got: u64 },

    /// E1: a launch of a `@hoist_index_base` kernel whose bound, evaluated from this launch's arguments, cannot be
    /// trusted to stay within 2^32 (design 3.3). Nothing was launched.
    #[error("kernel `{kernel}`: @hoist_index_base({param}, {bound_text}) refused: {reason}")]
    IndexBasePrecondition { kernel: String, param: String, bound_text: String, reason: IndexBaseRefusal },
    /// E1: a bound names a scalar that is not a u32 push-constant slot (a tampered sidecar).
    #[error("kernel `{kernel}`: the @hoist_index_base bound of `{param}` names scalar member {member_index}, which is not a u32 push-constant slot")]
    IndexBaseBadScalar { kernel: String, param: String, member_index: u32 },

    // ── arguments ───────────────────────────────────────────────────────────
    /// Wrong number of buffer ranges.
    #[error("kernel has {expected} buffer bindings, {got} ranges given")]
    BindingCountMismatch { expected: usize, got: usize },
    /// Push-constant blob has the wrong size.
    #[error("push constants are {got} bytes, the kernel needs {expected}")]
    PushConstantSizeMismatch { expected: u32, got: usize },
    /// A binding offset breaks the alignment the kernel was compiled to assume.
    #[error("binding {binding}: offset {offset} is not a multiple of {required}")]
    MisalignedBindingOffset { binding: u32, offset: u64, required: u64 },
    /// A binding range does not fit its buffer.
    #[error("binding {binding}: range {offset}+{len} exceeds the {buffer_len}-byte buffer")]
    BindingOutOfRange { binding: u32, offset: u64, len: u64, buffer_len: u64 },
    /// A binding length is not a whole number of elements.
    #[error("binding {binding}: length {len} is not a multiple of the {elem}-byte element")]
    BindingElementMisaligned { binding: u32, len: u64, elem: u64 },
    /// A vector-loaded binding must be a multiple of 16 bytes.
    #[error("binding {binding}: length {len} is not a multiple of 16 (vector loads)")]
    VectorBindingLengthNotMultipleOf16 { binding: u32, len: u64 },
    /// Two bindings overlap and at least one is writable.
    #[error("bindings {a} and {b} overlap and at least one is writable")]
    OverlappingWritableBindings { a: u32, b: u32 },
    /// The grid exceeds the device limit.
    #[error("grid dimension {requested:?} exceeds the device limit {max:?}")]
    GridExceedsDeviceLimit { requested: [u32; 3], max: [u32; 3] },
    /// The workgroup (block) size exceeds the device's or the kernel's limit.
    #[error("workgroup size {requested:?} exceeds the limit {max:?}")]
    BlockExceedsDeviceLimit { requested: [u32; 3], max: [u32; 3] },
    /// Something else is wrong with an argument.
    #[error("invalid argument: {what}")]
    InvalidArgument { what: String },

    // ── resources ───────────────────────────────────────────────────────────
    /// The process-wide allocation cap would be exceeded.
    #[error("allocation of {requested} bytes would exceed the process cap {cap} ({live} live)")]
    AllocationCapExceeded { requested: u64, live: u64, cap: u64 },
    /// A buffer with pending work on one stream was used from another.
    #[error("buffer {buffer} has pending work on stream {stream}; synchronise that stream first")]
    BufferBusyOnOtherStream { buffer: u64, stream: u64 },

    // ── state ───────────────────────────────────────────────────────────────
    /// An earlier sticky error corrupted the device's context for this process.
    #[error("the CUDA context is poisoned by an earlier error: {first_error}")]
    ContextPoisoned { first_error: String },
    /// The idle policy gave up waiting for the device.
    #[error("the device is busy: {report:?}")]
    DeviceBusy { report: IdleReport },
    /// The idle policy needs NVML and it is unavailable.
    #[error("idle check required but NVML is unavailable")]
    IdleCheckUnavailable,
}

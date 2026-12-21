//! NVRTC: loading, version and architecture selection, and compilation to cubin or PTX.

use crate::error::CudaError;
use libloading::Library;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};

/// What the compiler produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompiledImage {
    /// Machine code for exactly this architecture (`sm_XY`).
    Cubin { arch: (u32, u32) },
    /// PTX for this virtual architecture (`compute_XY`), JIT-compiled by the driver at load.
    Ptx { virtual_arch: (u32, u32) },
}

/// Structured NVRTC options (there are no free-form strings).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaCompileOptions {
    /// Allow fused multiply-add contraction (`--fmad`). Default true.
    pub fmad: bool,
    /// Compile for this architecture instead of the device's.
    pub arch_override: Option<(u32, u32)>,
}

impl Default for CudaCompileOptions {
    fn default() -> Self {
        CudaCompileOptions { fmad: true, arch_override: None }
    }
}

/// Pick the image to build for a device of compute capability `cc`, given the architectures
/// (as `major * 10 + minor`, for example 120) the NVRTC in use can generate code for.
///
/// A listed architecture gets a cubin; otherwise the highest listed architecture not above
/// the device gets PTX. Compute capability below 8.0 is refused (`__reduce_*_sync`).
pub fn select_image(cc: (u32, u32), supported: &[u32]) -> Result<CompiledImage, CudaError> {
    if cc < (8, 0) {
        return Err(CudaError::UnsupportedComputeCapability {
            cc,
            reason: "the CUDA backend needs compute capability 8.0 or newer".to_owned(),
        });
    }
    let code: u32 = cc.0 * 10 + cc.1;
    if supported.contains(&code) {
        return Ok(CompiledImage::Cubin { arch: cc });
    }
    match supported.iter().copied().filter(|&a| a <= code && a >= 80).max() {
        Some(a) => Ok(CompiledImage::Ptx { virtual_arch: (a / 10, a % 10) }),
        None => Err(CudaError::UnsupportedComputeCapability {
            cc,
            reason: "NVRTC lists no architecture this device can run".to_owned(),
        }),
    }
}

/// Choose among opened NVRTC candidates `(label, (major, minor))` the newest whose version is
/// not above `driver_version` (the driver's CUDA version, for example 12080). Returns its index.
pub fn choose_nvrtc(candidates: &[(String, (u32, u32))], driver_version: u32) -> Result<usize, CudaError> {
    let ok = |v: (u32, u32)| v.0 * 1000 + v.1 * 10 <= driver_version;
    // Iterating in reverse makes `max_by_key` (which keeps the last maximum) prefer the earlier
    // name on a tie, so `libnvrtc.so.12` wins over `libnvrtc.so`.
    candidates
        .iter()
        .enumerate()
        .rev()
        .filter(|(_, (_, v))| ok(*v))
        .max_by_key(|(_, (_, v))| *v)
        .map(|(i, _)| i)
        .ok_or_else(|| CudaError::NvrtcNewerThanDriver {
            candidates: candidates.iter().map(|(l, v)| format!("{l} ({}.{})", v.0, v.1)).collect(),
            driver: driver_version,
        })
}

/// The runtime's options followed by the validated `extra` ones. Only `--include-path=DIR` and the exact string
/// `-lineinfo` are accepted (R5 Addendum B: `-lineinfo` lets the static tool map SASS offsets to source lines; NVRTC's
/// long form `--generate-line-info` is not accepted). The runtime itself never passes extras.
pub fn all_options(image: CompiledImage, opts: &CudaCompileOptions, extra: &[String]) -> Result<Vec<String>, CudaError> {
    let allowed = |o: &String| -> bool {
        o == "-lineinfo" || (o.starts_with("--include-path=") && o.len() > "--include-path=".len() && !o.contains(char::is_whitespace))
    };
    if let Some(bad) = extra.iter().find(|o| !allowed(o)) {
        return Err(CudaError::InvalidArgument { what: format!("extra NVRTC option `{bad}`: only --include-path=DIR and -lineinfo are accepted") });
    }
    let mut v = nvrtc_options(image, opts);
    v.extend(extra.iter().cloned());
    Ok(v)
}

/// The option strings NVRTC is given for `image`.
pub fn nvrtc_options(image: CompiledImage, opts: &CudaCompileOptions) -> Vec<String> {
    let arch: String = match image {
        CompiledImage::Cubin { arch } => format!("--gpu-architecture=sm_{}{}", arch.0, arch.1),
        CompiledImage::Ptx { virtual_arch } => {
            format!("--gpu-architecture=compute_{}{}", virtual_arch.0, virtual_arch.1)
        }
    };
    vec![
        "--std=c++17".to_owned(),
        "-default-device".to_owned(),
        arch,
        "--ftz=false".to_owned(),
        "--prec-div=true".to_owned(),
        "--prec-sqrt=true".to_owned(),
        format!("--fmad={}", opts.fmad),
    ]
}

type NvrtcResult = c_int;

/// An opened libnvrtc.
pub struct Nvrtc {
    path: PathBuf,
    version: (u32, u32),
    version_fn: unsafe extern "C" fn(*mut c_int, *mut c_int) -> NvrtcResult,
    num_archs: unsafe extern "C" fn(*mut c_int) -> NvrtcResult,
    archs: unsafe extern "C" fn(*mut c_int) -> NvrtcResult,
    create: unsafe extern "C" fn(*mut *mut c_void, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> NvrtcResult,
    compile: unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> NvrtcResult,
    log_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> NvrtcResult,
    log: unsafe extern "C" fn(*mut c_void, *mut c_char) -> NvrtcResult,
    cubin_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> NvrtcResult,
    cubin: unsafe extern "C" fn(*mut c_void, *mut c_char) -> NvrtcResult,
    ptx_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> NvrtcResult,
    ptx: unsafe extern "C" fn(*mut c_void, *mut c_char) -> NvrtcResult,
    destroy: unsafe extern "C" fn(*mut *mut c_void) -> NvrtcResult,
    error_string: unsafe extern "C" fn(NvrtcResult) -> *const c_char,
    _lib: Library,
}

// SAFETY: plain function pointers plus the library that keeps them valid.
unsafe impl Send for Nvrtc {}
// SAFETY: as above; NVRTC programs are created and destroyed per call, so no state is shared.
unsafe impl Sync for Nvrtc {}

macro_rules! sym {
    ($lib:expr, $label:expr, $name:literal, $ty:ty) => {{
        // SAFETY: the declared type is the documented C signature of `$name`.
        let s = unsafe { $lib.get::<$ty>(concat!($name, "\0").as_bytes()) }
            .map_err(|_| CudaError::SymbolMissing { lib: $label.to_owned(), symbol: $name.to_owned() })?;
        *s
    }};
}

impl Nvrtc {
    /// Open `path` (a file path or a bare soname) and resolve what we need.
    pub fn open(path: &str) -> Result<Nvrtc, CudaError> {
        // SAFETY: loading a shared library runs its initialisers.
        let lib = unsafe { Library::new(path) }
            .map_err(|_| CudaError::LibraryNotFound { lib: "libnvrtc".to_owned(), tried: vec![path.to_owned()] })?;
        let version_fn = sym!(lib, path, "nvrtcVersion", unsafe extern "C" fn(*mut c_int, *mut c_int) -> NvrtcResult);
        let mut n = Nvrtc {
            path: PathBuf::from(path),
            version: (0, 0),
            version_fn,
            num_archs: sym!(lib, path, "nvrtcGetNumSupportedArchs", unsafe extern "C" fn(*mut c_int) -> NvrtcResult),
            archs: sym!(lib, path, "nvrtcGetSupportedArchs", unsafe extern "C" fn(*mut c_int) -> NvrtcResult),
            create: sym!(lib, path, "nvrtcCreateProgram", unsafe extern "C" fn(*mut *mut c_void, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> NvrtcResult),
            compile: sym!(lib, path, "nvrtcCompileProgram", unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> NvrtcResult),
            log_size: sym!(lib, path, "nvrtcGetProgramLogSize", unsafe extern "C" fn(*mut c_void, *mut usize) -> NvrtcResult),
            log: sym!(lib, path, "nvrtcGetProgramLog", unsafe extern "C" fn(*mut c_void, *mut c_char) -> NvrtcResult),
            cubin_size: sym!(lib, path, "nvrtcGetCUBINSize", unsafe extern "C" fn(*mut c_void, *mut usize) -> NvrtcResult),
            cubin: sym!(lib, path, "nvrtcGetCUBIN", unsafe extern "C" fn(*mut c_void, *mut c_char) -> NvrtcResult),
            ptx_size: sym!(lib, path, "nvrtcGetPTXSize", unsafe extern "C" fn(*mut c_void, *mut usize) -> NvrtcResult),
            ptx: sym!(lib, path, "nvrtcGetPTX", unsafe extern "C" fn(*mut c_void, *mut c_char) -> NvrtcResult),
            destroy: sym!(lib, path, "nvrtcDestroyProgram", unsafe extern "C" fn(*mut *mut c_void) -> NvrtcResult),
            error_string: sym!(lib, path, "nvrtcGetErrorString", unsafe extern "C" fn(NvrtcResult) -> *const c_char),
            _lib: lib,
        };
        let (mut major, mut minor): (c_int, c_int) = (0, 0);
        // SAFETY: valid out-pointers.
        let rc = unsafe { (n.version_fn)(&mut major, &mut minor) };
        n.check("nvrtcVersion", rc)?;
        n.version = (major as u32, minor as u32);
        Ok(n)
    }

    /// Where this library was loaded from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The NVRTC version.
    pub fn version(&self) -> (u32, u32) {
        self.version
    }

    fn check(&self, call: &'static str, rc: NvrtcResult) -> Result<(), CudaError> {
        if rc == 0 {
            return Ok(());
        }
        // SAFETY: returns a static NUL-terminated string.
        let p = unsafe { (self.error_string)(rc) };
        let message: String = if p.is_null() {
            format!("error {rc}")
        } else {
            // SAFETY: non-null static C string.
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        };
        Err(CudaError::Nvrtc { call, code: rc, message })
    }

    /// Architectures this NVRTC can generate code for, as `major * 10 + minor`.
    pub fn supported_archs(&self) -> Result<Vec<u32>, CudaError> {
        let mut n: c_int = 0;
        // SAFETY: valid out-pointer.
        self.check("nvrtcGetNumSupportedArchs", unsafe { (self.num_archs)(&mut n) })?;
        let mut v: Vec<c_int> = vec![0; n.max(0) as usize];
        // SAFETY: `v` holds `n` ints.
        self.check("nvrtcGetSupportedArchs", unsafe { (self.archs)(v.as_mut_ptr()) })?;
        Ok(v.into_iter().map(|a| a as u32).collect())
    }

    /// Compile `source` for `image`. Returns the image bytes (PTX includes its trailing NUL)
    /// and the compiler log.
    pub fn compile(
        &self,
        source: &str,
        image: CompiledImage,
        opts: &CudaCompileOptions,
    ) -> Result<(Vec<u8>, String), CudaError> {
        self.compile_with_extra(source, image, opts, &[])
    }

    /// As [`Nvrtc::compile`], with `extra` options appended after the runtime's own. Only `--include-path=DIR`
    /// options are accepted (R5: the static tool passes one for the source that includes `<cuda_fp16.h>`; the
    /// runtime itself never does); anything else could contradict the architecture or math options and is refused.
    pub fn compile_with_extra(
        &self,
        source: &str,
        image: CompiledImage,
        opts: &CudaCompileOptions,
        extra: &[String],
    ) -> Result<(Vec<u8>, String), CudaError> {
        let src = CString::new(source).map_err(|_| CudaError::InvalidArgument { what: "source contains a NUL byte".to_owned() })?;
        let name = CString::new("axk.cu").map_err(|_| CudaError::InvalidArgument { what: "program name".to_owned() })?;
        let mut prog: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid C strings, no headers.
        self.check("nvrtcCreateProgram", unsafe {
            (self.create)(&mut prog, src.as_ptr(), name.as_ptr(), 0, std::ptr::null(), std::ptr::null())
        })?;
        let result = self.compile_created(prog, image, opts, extra);
        // SAFETY: `prog` came from nvrtcCreateProgram and is destroyed exactly once.
        unsafe { (self.destroy)(&mut prog) };
        result
    }

    fn compile_created(
        &self,
        prog: *mut c_void,
        image: CompiledImage,
        opts: &CudaCompileOptions,
        extra: &[String],
    ) -> Result<(Vec<u8>, String), CudaError> {
        let strings: Vec<CString> = all_options(image, opts, extra)?
            .into_iter()
            .map(|s| CString::new(s).map_err(|_| CudaError::InvalidArgument { what: "option".to_owned() }))
            .collect::<Result<_, _>>()?;
        let ptrs: Vec<*const c_char> = strings.iter().map(|s| s.as_ptr()).collect();
        // SAFETY: `ptrs` holds `len` valid C strings that outlive the call.
        let rc = unsafe { (self.compile)(prog, ptrs.len() as c_int, ptrs.as_ptr()) };
        let log: String = self.read_log(prog)?;
        if rc != 0 {
            return Err(CudaError::NvrtcCompile { log });
        }
        let (size_fn, get_fn, what) = match image {
            CompiledImage::Cubin { .. } => (self.cubin_size, self.cubin, "nvrtcGetCUBIN"),
            CompiledImage::Ptx { .. } => (self.ptx_size, self.ptx, "nvrtcGetPTX"),
        };
        let mut size: usize = 0;
        // SAFETY: valid out-pointer.
        self.check(what, unsafe { size_fn(prog, &mut size) })?;
        let mut buf: Vec<u8> = vec![0; size];
        // SAFETY: `buf` has `size` bytes.
        self.check(what, unsafe { get_fn(prog, buf.as_mut_ptr() as *mut c_char) })?;
        Ok((buf, log))
    }

    fn read_log(&self, prog: *mut c_void) -> Result<String, CudaError> {
        let mut size: usize = 0;
        // SAFETY: valid out-pointer.
        self.check("nvrtcGetProgramLogSize", unsafe { (self.log_size)(prog, &mut size) })?;
        let mut buf: Vec<u8> = vec![0; size.max(1)];
        // SAFETY: `buf` has at least `size` bytes.
        self.check("nvrtcGetProgramLog", unsafe { (self.log)(prog, buf.as_mut_ptr() as *mut c_char) })?;
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        Ok(String::from_utf8_lossy(&buf[..end]).into_owned())
    }
}

/// The candidate library names for NVRTC: an explicit path, else `AXC_NVRTC_LIB`, else the
/// sonames in newest-first order.
pub fn nvrtc_candidates(explicit: Option<&Path>) -> Vec<String> {
    if let Some(p) = explicit {
        return vec![p.to_string_lossy().into_owned()];
    }
    if let Ok(p) = std::env::var("AXC_NVRTC_LIB") {
        if !p.is_empty() {
            return vec![p];
        }
    }
    vec!["libnvrtc.so.13".to_owned(), "libnvrtc.so.12".to_owned(), "libnvrtc.so".to_owned()]
}

/// Open every candidate that loads, then choose the newest one the driver can run.
pub fn open_best(explicit: Option<&Path>, driver_version: u32) -> Result<Nvrtc, CudaError> {
    let names: Vec<String> = nvrtc_candidates(explicit);
    let mut opened: Vec<(String, Nvrtc)> = Vec::new();
    let mut last_err: Option<CudaError> = None;
    for n in &names {
        match Nvrtc::open(n) {
            Ok(lib) => opened.push((n.clone(), lib)),
            Err(e) => last_err = Some(e),
        }
    }
    if opened.is_empty() {
        return Err(last_err.unwrap_or(CudaError::LibraryNotFound { lib: "libnvrtc".to_owned(), tried: names }));
    }
    let labels: Vec<(String, (u32, u32))> = opened.iter().map(|(n, l)| (n.clone(), l.version())).collect();
    let i: usize = choose_nvrtc(&labels, driver_version)?;
    Ok(opened.swap_remove(i).1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn archs(max: u32) -> Vec<u32> {
        [75, 80, 86, 87, 89, 90, 100, 101, 103, 110, 120, 121].into_iter().filter(|&a| a <= max).collect()
    }

    // R5 (W8): `compile_with_extra` accepts include paths only; the option list is the runtime's plus them.
    #[test]
    fn r5_extra_options_allow_list() {
        let img = CompiledImage::Cubin { arch: (12, 1) };
        let o = CudaCompileOptions::default();
        assert_eq!(all_options(img, &o, &[]).unwrap(), nvrtc_options(img, &o));
        let with = all_options(img, &o, &["--include-path=/x/include".to_owned()]).unwrap();
        assert_eq!(with.last().unwrap(), "--include-path=/x/include");
        assert_eq!(&with[..with.len() - 1], nvrtc_options(img, &o).as_slice());
        // `-lineinfo`, alone and with an include path.
        let li = all_options(img, &o, &["-lineinfo".to_owned()]).unwrap();
        assert_eq!(li.last().unwrap(), "-lineinfo");
        let both = all_options(img, &o, &["--include-path=/x/include".to_owned(), "-lineinfo".to_owned()]).unwrap();
        assert_eq!(&both[both.len() - 2..], ["--include-path=/x/include", "-lineinfo"]);
        for bad in ["-lineinfo=1", "--generate-line-info", "-G", "-lineinfo --fmad=false", " -lineinfo", "-lineinfo\n-w"] {
            assert!(all_options(img, &o, &[bad.to_owned()]).is_err(), "{bad}");
        }
        let msg = all_options(img, &o, &["-G".to_owned()]).unwrap_err().to_string();
        assert!(msg.contains("only --include-path=DIR and -lineinfo are accepted"), "{msg}");
        for bad in ["--gpu-architecture=sm_75", "--fmad=false", "-I/x", "--include-path=", "include", "--include-path=/x --fmad=false", "--include-path=/x\t-w"] {
            assert!(all_options(img, &o, &[bad.to_owned()]).is_err(), "{bad}");
        }
    }

    // AT-3060: architecture selection from injected lists.
    #[test]
    fn at_3060_arch_121_listed_gives_cubin_sm_121() {
        assert_eq!(select_image((12, 1), &archs(121)).unwrap(), CompiledImage::Cubin { arch: (12, 1) });
    }

    #[test]
    fn at_3060_max_120_gives_ptx_compute_120_for_a_121_device() {
        assert_eq!(select_image((12, 1), &archs(120)).unwrap(), CompiledImage::Ptx { virtual_arch: (12, 0) });
    }

    #[test]
    fn at_3060_cc_7_5_is_an_error() {
        assert!(matches!(select_image((7, 5), &archs(121)), Err(CudaError::UnsupportedComputeCapability { .. })));
    }

    #[test]
    fn at_3060_listed_architecture_is_a_cubin_for_that_device() {
        assert_eq!(select_image((12, 0), &archs(121)).unwrap(), CompiledImage::Cubin { arch: (12, 0) });
        assert_eq!(select_image((8, 0), &archs(121)).unwrap(), CompiledImage::Cubin { arch: (8, 0) });
    }

    fn cands(v: &[(&str, (u32, u32))]) -> Vec<(String, (u32, u32))> {
        v.iter().map(|(n, c)| (n.to_string(), *c)).collect()
    }

    #[test]
    fn at_3060_nvrtc_13_and_12_with_driver_12_8_picks_12() {
        let c = cands(&[("libnvrtc.so.13", (13, 0)), ("libnvrtc.so.12", (12, 9))]);
        // 12.9 is also above a 12.8 driver, so with a 12.8 driver only a 12.x <= 12.8 qualifies.
        let c2 = cands(&[("libnvrtc.so.13", (13, 0)), ("libnvrtc.so.12", (12, 8))]);
        assert_eq!(choose_nvrtc(&c2, 12080).unwrap(), 1);
        assert!(matches!(choose_nvrtc(&c, 12080), Err(CudaError::NvrtcNewerThanDriver { .. })));
        // A newer driver takes the newest.
        assert_eq!(choose_nvrtc(&c, 13000).unwrap(), 0);
        assert_eq!(choose_nvrtc(&c, 12090).unwrap(), 1);
    }

    #[test]
    fn at_3060_only_nvrtc_13_with_driver_12_8_is_newer_than_driver() {
        let c = cands(&[("libnvrtc.so.13", (13, 0))]);
        match choose_nvrtc(&c, 12080) {
            Err(CudaError::NvrtcNewerThanDriver { driver, .. }) => assert_eq!(driver, 12080),
            other => panic!("expected NvrtcNewerThanDriver, got {other:?}"),
        }
    }

    #[test]
    fn at_3060_options_are_the_fixed_structured_set() {
        let o = nvrtc_options(CompiledImage::Cubin { arch: (12, 0) }, &CudaCompileOptions::default());
        assert_eq!(
            o,
            ["--std=c++17", "-default-device", "--gpu-architecture=sm_120", "--ftz=false", "--prec-div=true", "--prec-sqrt=true", "--fmad=true"]
        );
        let p = nvrtc_options(CompiledImage::Ptx { virtual_arch: (12, 0) }, &CudaCompileOptions { fmad: false, arch_override: None });
        assert_eq!(p[2], "--gpu-architecture=compute_120");
        assert_eq!(p[6], "--fmad=false");
        assert!(!o.iter().any(|s| s.contains("fast_math")));
    }
}

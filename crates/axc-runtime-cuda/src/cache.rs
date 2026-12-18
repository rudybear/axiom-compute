//! The on-disk cubin/PTX cache.
//!
//! Key = xxh3-128 of (source, compile options, image kind and architecture, NVRTC version,
//! driver version). An entry is `magic | kind | length | payload | xxh3-64(payload)`, written
//! to a temporary file and renamed into place, so a reader sees a whole entry or none. A
//! truncated or corrupt entry is treated as absent and recompiled.

use crate::nvrtc::{CompiledImage, CudaCompileOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use xxhash_rust::xxh3::{xxh3_128, xxh3_64};

const MAGIC: &[u8; 4] = b"AXCC";

/// Every input the compiled image depends on.
pub fn cache_key(
    source: &str,
    opts: &CudaCompileOptions,
    image: CompiledImage,
    nvrtc_version: (u32, u32),
    driver_version: u32,
) -> u128 {
    let mut buf: Vec<u8> = Vec::with_capacity(source.len() + 64);
    buf.extend_from_slice(&(source.len() as u64).to_le_bytes());
    buf.extend_from_slice(source.as_bytes());
    buf.push(u8::from(opts.fmad));
    match image {
        CompiledImage::Cubin { arch } => {
            buf.push(0);
            buf.extend_from_slice(&arch.0.to_le_bytes());
            buf.extend_from_slice(&arch.1.to_le_bytes());
        }
        CompiledImage::Ptx { virtual_arch } => {
            buf.push(1);
            buf.extend_from_slice(&virtual_arch.0.to_le_bytes());
            buf.extend_from_slice(&virtual_arch.1.to_le_bytes());
        }
    }
    buf.extend_from_slice(&nvrtc_version.0.to_le_bytes());
    buf.extend_from_slice(&nvrtc_version.1.to_le_bytes());
    buf.extend_from_slice(&driver_version.to_le_bytes());
    xxh3_128(&buf)
}

/// The default cache directory: `$XDG_CACHE_HOME/axc/cuda`, else `$HOME/.cache/axc/cuda`.
pub fn default_cache_dir() -> Option<PathBuf> {
    if let Ok(x) = std::env::var("XDG_CACHE_HOME") {
        if !x.is_empty() {
            return Some(PathBuf::from(x).join("axc").join("cuda"));
        }
    }
    let home = std::env::var("HOME").ok().filter(|h| !h.is_empty())?;
    Some(PathBuf::from(home).join(".cache").join("axc").join("cuda"))
}

fn entry_path(dir: &Path, key: u128) -> PathBuf {
    dir.join(format!("{key:032x}.axcc"))
}

/// Read the entry for `key`. Any problem (absent, truncated, bad checksum) gives `None`.
pub fn cache_load(dir: &Path, key: u128) -> Option<Vec<u8>> {
    let raw: Vec<u8> = std::fs::read(entry_path(dir, key)).ok()?;
    if raw.len() < 4 + 8 + 8 || &raw[..4] != MAGIC {
        return None;
    }
    let len = u64::from_le_bytes(raw[4..12].try_into().ok()?) as usize;
    let end = 12usize.checked_add(len)?;
    if raw.len() != end.checked_add(8)? {
        return None;
    }
    let payload = &raw[12..end];
    let sum = u64::from_le_bytes(raw[end..end + 8].try_into().ok()?);
    (xxh3_64(payload) == sum).then(|| payload.to_vec())
}

/// Write the entry for `key` atomically. Failures are returned, and callers ignore them: the
/// cache is an optimisation.
pub fn cache_store(dir: &Path, key: u128, payload: &[u8]) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut raw: Vec<u8> = Vec::with_capacity(payload.len() + 20);
    raw.extend_from_slice(MAGIC);
    raw.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    raw.extend_from_slice(payload);
    raw.extend_from_slice(&xxh3_64(payload).to_le_bytes());
    let final_path: PathBuf = entry_path(dir, key);
    // Unique per process, thread and call, so two writers of one key never share a temporary file.
    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
    let tmp: PathBuf = dir.join(format!(
        "{key:032x}.axcc.tmp.{}.{:?}.{}",
        std::process::id(),
        std::thread::current().id(),
        TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&tmp, &raw)?;
    match std::fs::rename(&tmp, &final_path) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> u128 {
        cache_key("src", &CudaCompileOptions::default(), CompiledImage::Cubin { arch: (12, 0) }, (12, 9), 13000)
    }

    // AT-3061: the key depends on every input.
    #[test]
    fn at_3061_key_changes_with_each_input() {
        let b = base();
        assert_ne!(b, cache_key("src2", &CudaCompileOptions::default(), CompiledImage::Cubin { arch: (12, 0) }, (12, 9), 13000));
        assert_ne!(b, cache_key("src", &CudaCompileOptions { fmad: false, arch_override: None }, CompiledImage::Cubin { arch: (12, 0) }, (12, 9), 13000));
        assert_ne!(b, cache_key("src", &CudaCompileOptions::default(), CompiledImage::Cubin { arch: (12, 1) }, (12, 9), 13000));
        assert_ne!(b, cache_key("src", &CudaCompileOptions::default(), CompiledImage::Ptx { virtual_arch: (12, 0) }, (12, 9), 13000));
        assert_ne!(b, cache_key("src", &CudaCompileOptions::default(), CompiledImage::Cubin { arch: (12, 0) }, (12, 8), 13000));
        assert_ne!(b, cache_key("src", &CudaCompileOptions::default(), CompiledImage::Cubin { arch: (12, 0) }, (12, 9), 12090));
        assert_eq!(b, base());
    }

    #[test]
    fn at_3061_round_trip_and_truncated_entry_is_a_miss() {
        let d = tempfile::tempdir().unwrap();
        let k = base();
        assert!(cache_load(d.path(), k).is_none());
        cache_store(d.path(), k, b"cubin bytes").unwrap();
        assert_eq!(cache_load(d.path(), k).as_deref(), Some(&b"cubin bytes"[..]));
        // Truncate the file at every length short of the whole: always a miss, never a panic.
        let p = entry_path(d.path(), k);
        let whole = std::fs::read(&p).unwrap();
        for n in 0..whole.len() {
            std::fs::write(&p, &whole[..n]).unwrap();
            assert!(cache_load(d.path(), k).is_none(), "{n} bytes must be a miss");
        }
        // A flipped payload byte is a miss too, and a rewrite repairs it.
        let mut bad = whole.clone();
        bad[13] ^= 0xff;
        std::fs::write(&p, &bad).unwrap();
        assert!(cache_load(d.path(), k).is_none());
        cache_store(d.path(), k, b"cubin bytes").unwrap();
        assert_eq!(cache_load(d.path(), k).as_deref(), Some(&b"cubin bytes"[..]));
        // No temporary file is left behind.
        let names: Vec<String> = std::fs::read_dir(d.path()).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(names.len(), 1, "{names:?}");
    }
}

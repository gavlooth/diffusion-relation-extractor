//! Driver JIT diagnostics. Successful loads neither format nor persist kernel payloads.

use cudarc::driver::{DriverError, sys};
use std::ffi::{c_char, c_void};
use std::mem::MaybeUninit;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

const JIT_LOG_BYTES: usize = 16 * 1024;
static FAILURE_SEQUENCE: AtomicU64 = AtomicU64::new(0);

pub(super) struct ModuleLoadFailure {
    pub error: DriverError,
    pub jit_log: String,
}

/// The caller supplies the same null-terminated PTX image accepted by cuModuleLoadData.
/// Only error-log options are supplied: target and optimization retain the driver's defaults.
pub(super) unsafe fn load_module(
    ptx: &[c_char],
) -> Result<sys::CUmodule, ModuleLoadFailure> {
    let mut module = MaybeUninit::uninit();
    // A stack buffer avoids a heap allocation on every successful module load. The driver
    // writes a C string; zero initialization also handles errors which provide no JIT log.
    let mut error_log = [0u8; JIT_LOG_BYTES];
    let mut options = [
        sys::CUjit_option::CU_JIT_ERROR_LOG_BUFFER,
        sys::CUjit_option::CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
    ];
    // CUDA encodes integer JIT option values in the pointer value, not behind a pointer.
    let mut values = [
        error_log.as_mut_ptr().cast::<c_void>(),
        JIT_LOG_BYTES as *mut c_void,
    ];
    // SAFETY: The caller guarantees the image. All output storage and option arrays
    // remain live through this synchronous call, and the buffer size matches its capacity.
    let result = unsafe {
        sys::cuModuleLoadDataEx(
            module.as_mut_ptr(),
            ptx.as_ptr().cast(),
            options.len() as u32,
            options.as_mut_ptr(),
            values.as_mut_ptr(),
        )
    };
    match result.result() {
        // SAFETY: A successful load initialized the module handle.
        Ok(()) => Ok(unsafe { module.assume_init() }),
        Err(error) => Err(ModuleLoadFailure {
            error,
            jit_log: log_text(&error_log),
        }),
    }
}

fn log_text(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&byte| byte == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// Called only after the driver rejected a module. The returned description is included
/// in the compilation error even when no output directory was requested or writing failed.
pub(super) fn capture_failure(
    ptx: &[c_char],
    metadata: &str,
    source: Option<(&str, &str)>,
) -> String {
    let Some(directory) = std::env::var_os("CUBECL_PTX_FAILURE_DIR") else {
        return "PTX artifact not saved (CUBECL_PTX_FAILURE_DIR is unset)".into();
    };
    let sequence = FAILURE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let stem = format!("rejected-ptx-{}-{sequence}", std::process::id());
    match persist_failure(Path::new(&directory), &stem, ptx, metadata, source) {
        Ok(()) => format!("PTX artifact: {}", Path::new(&directory).join(stem).display()),
        Err(error) => format!("Unable to save PTX artifact in {directory:?}: {error}"),
    }
}

fn persist_failure(
    directory: &Path,
    stem: &str,
    ptx: &[c_char],
    metadata: &str,
    source: Option<(&str, &str)>,
) -> std::io::Result<()> {
    use std::io::Write;
    std::fs::create_dir_all(directory)?;
    let save = |extension: &str, bytes: &[u8]| -> std::io::Result<()> {
        // Never overwrite evidence, even when a later process reuses a PID.
        let path = directory.join(format!("{stem}.{extension}"));
        let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(path)?;
        file.write_all(bytes)
    };
    // Preserve every byte, including NVRTC/LLVM's trailing NUL, rather than decoding PTX.
    save("ptx", bytemuck::cast_slice(ptx))?;
    save("metadata.txt", metadata.as_bytes())?;
    if let Some((extension, text)) = source {
        save(extension, text.as_bytes())?;
    }
    Ok(())
}

/// Extract directives for the failure report without losing the original image.
pub(super) fn ptx_header(ptx: &[c_char]) -> String {
    let bytes: &[u8] = bytemuck::cast_slice(ptx);
    String::from_utf8_lossy(bytes)
        .lines()
        .filter(|line| {
            let line = line.trim_start();
            line.starts_with(".version ") || line.starts_with(".target ")
                || line.starts_with(".address_size ")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jit_log_handles_absent_terminated_and_full_logs() {
        assert_eq!(log_text(&[0; 8]), "");
        assert_eq!(log_text(b"invalid instruction\0unused"), "invalid instruction");
        assert_eq!(log_text(b"truncated"), "truncated");
    }

    #[test]
    fn failure_artifact_preserves_exact_image_and_source() {
        let sequence = FAILURE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "cubecl-ptx-failure-test-{}-{sequence}", std::process::id()
        ));
        let image = b".version 9.0\n.target sm_121a\n.address_size 64\n\xff\0";
        let ptx: &[c_char] = bytemuck::cast_slice(image);
        persist_failure(&directory, "fixture", ptx, "origin=fresh-llvm\n", Some(("ll", "source")))
            .unwrap();
        assert_eq!(std::fs::read(directory.join("fixture.ptx")).unwrap(), image);
        assert_eq!(std::fs::read_to_string(directory.join("fixture.metadata.txt")).unwrap(),
            "origin=fresh-llvm\n");
        assert_eq!(std::fs::read_to_string(directory.join("fixture.ll")).unwrap(), "source");
        assert_eq!(ptx_header(ptx), ".version 9.0\n.target sm_121a\n.address_size 64");
        assert_eq!(persist_failure(&directory, "fixture", ptx, "changed", None)
            .unwrap_err().kind(), std::io::ErrorKind::AlreadyExists);
        std::fs::remove_dir_all(directory).unwrap();
    }
}

//! Whole-file writes that a reader, a crash, or a concurrent writer never sees half done.

use std::fs::{self, File, OpenOptions, Permissions};
use std::io::{self, ErrorKind, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Replaces the contents of `path` with `bytes` in one step, creating parent directories.
///
/// The bytes go to `<temp_prefix>_<pid>_<counter>.tmp` in the same directory, are synced, and are
/// then renamed over `path`. If any step fails, `path` is untouched and the temporary is removed.
///
/// As with [`fs::write`], a symlink is followed, a write-protected file is an error, an existing
/// file keeps its permissions, and a target that cannot be replaced (`/dev/null`, a pipe) is written
/// to directly.
pub(crate) fn write_atomic(path: &Path, temp_prefix: &str, bytes: &[u8]) -> io::Result<()> {
    let target = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    #[cfg(not(windows))]
    let permissions = match OpenOptions::new().write(true).open(&target) {
        Ok(mut existing) => {
            let meta = existing.metadata()?;
            if !meta.is_file() {
                return existing.write_all(bytes);
            }
            Some(meta.permissions())
        }
        Err(e) if e.kind() == ErrorKind::NotFound => None,
        Err(e) => return Err(e),
    };
    #[cfg(windows)]
    let permissions = match probe_windows_target(&target)? {
        WindowsTarget::Missing => None,
        WindowsTarget::Regular(perms) => Some(perms),
        WindowsTarget::Direct => {
            let mut existing = OpenOptions::new().write(true).open(&target)?;
            return existing.write_all(bytes);
        }
    };
    replace(&target, permissions, temp_prefix, bytes)
}

#[cfg(windows)]
enum WindowsTarget {
    Missing,
    Regular(Permissions),
    Direct,
}

#[cfg(windows)]
fn is_transient_windows_lock(err: &io::Error) -> bool {
    const ERROR_ACCESS_DENIED: i32 = 5;
    const ERROR_SHARING_VIOLATION: i32 = 32;
    matches!(
        err.raw_os_error(),
        Some(ERROR_ACCESS_DENIED | ERROR_SHARING_VIOLATION)
    )
}

#[cfg(windows)]
fn probe_windows_target(target: &Path) -> io::Result<WindowsTarget> {
    // Avoid opening an extra write handle on a regular file before `fs::rename`, which on
    // Windows NTFS races with concurrent readers/renamers and yields `ERROR_ACCESS_DENIED`.
    for attempt in 0..30_u32 {
        match fs::metadata(target) {
            Ok(meta) => {
                if meta.is_dir() || meta.permissions().readonly() {
                    return Err(io::Error::new(
                        ErrorKind::PermissionDenied,
                        "target is a directory or read-only",
                    ));
                }
                if !meta.is_file() {
                    return Ok(WindowsTarget::Direct);
                }
                return Ok(WindowsTarget::Regular(meta.permissions()));
            }
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(WindowsTarget::Missing),
            Err(e) if is_transient_windows_lock(&e) && attempt + 1 < 30 => {
                std::thread::sleep(std::time::Duration::from_millis(u64::from(
                    (attempt + 1).min(10),
                )));
            }
            Err(e) => return Err(e),
        }
    }
    unreachable!()
}

fn rename_replacing(temp: &Path, target: &Path) -> io::Result<()> {
    #[cfg(not(windows))]
    {
        fs::rename(temp, target)
    }
    #[cfg(windows)]
    {
        // On Windows, `MoveFileExW` / `SetFileInformationByHandle` transiently fails with
        // `ERROR_ACCESS_DENIED` (5) or `ERROR_SHARING_VIOLATION` (32) while another thread or
        // process holds an open handle on `target`. Fail fast if `target` is a directory or
        // read-only; otherwise retry with short bounded backoff.
        for attempt in 0..30_u32 {
            match fs::rename(temp, target) {
                Ok(()) => return Ok(()),
                Err(e) if is_transient_windows_lock(&e) && attempt + 1 < 30 => {
                    if let Ok(meta) = fs::metadata(target)
                        && (meta.is_dir() || meta.permissions().readonly())
                    {
                        return Err(e);
                    }
                    std::thread::sleep(std::time::Duration::from_millis(u64::from(
                        (attempt + 1).min(10),
                    )));
                }
                Err(e) => return Err(e),
            }
        }
        unreachable!()
    }
}

fn parent_dir(target: &Path) -> &Path {
    match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

fn replace(
    target: &Path,
    permissions: Option<Permissions>,
    temp_prefix: &str,
    bytes: &[u8],
) -> io::Result<()> {
    let dir = parent_dir(target);
    fs::create_dir_all(dir)?;
    let (temp, mut file) = create_temp(dir, temp_prefix)?;
    let written = (|| {
        file.write_all(bytes)?;
        if let Some(permissions) = permissions {
            file.set_permissions(permissions)?;
        }
        file.sync_all()?;
        drop(file);
        rename_replacing(&temp, target)
    })();
    if written.is_err() {
        let _ = fs::remove_file(&temp);
    }
    written
}

/// Creates a temporary file that no other writer holds, even one with the same process id in
/// another container.
fn create_temp(dir: &Path, prefix: &str) -> io::Result<(PathBuf, File)> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let pid = std::process::id();
    loop {
        let counter = COUNTER.fetch_add(1, Ordering::Relaxed);
        let temp = dir.join(format!("{prefix}_{pid}_{counter}.tmp"));
        match OpenOptions::new().write(true).create_new(true).open(&temp) {
            Ok(file) => return Ok((temp, file)),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "numenomics_atomic_write_{label}_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir)
            .expect("read dir")
            .map(|e| e.expect("entry").file_name().into_string().expect("utf8"))
            .collect();
        names.sort();
        names
    }

    #[test]
    fn bare_relative_filename_resolves_parent_dir_to_current_directory() {
        assert_eq!(parent_dir(Path::new("bare.num")), Path::new("."));
        assert_eq!(parent_dir(Path::new("sub/bare.num")), Path::new("sub"));
        assert_eq!(parent_dir(Path::new("/tmp/bare.num")), Path::new("/tmp"));
    }

    #[test]
    fn creates_parents_replaces_contents_and_leaves_no_temporary() {
        let root = temp_dir("replace");
        let path = root.join("a/b/out.json");
        write_atomic(&path, "out", b"a longer first version").expect("create");
        write_atomic(&path, "out", b"second").expect("replace");
        assert_eq!(fs::read(&path).expect("read"), b"second");
        assert_eq!(names(&root.join("a/b")), ["out.json"]);
        fs::remove_dir_all(&root).expect("clean up");
    }

    #[test]
    fn failed_rename_removes_the_temporary() {
        let root = temp_dir("fail");
        // A file cannot be renamed over a directory.
        let target = root.join("occupied");
        fs::create_dir_all(target.join("child")).expect("create dir");
        assert!(replace(&target, None, "out", b"x").is_err());
        assert_eq!(names(&root), ["occupied"]);
        assert!(write_atomic(&target, "out", b"x").is_err());
        assert_eq!(names(&root), ["occupied"]);
        fs::remove_dir_all(&root).expect("clean up");
    }

    fn read_under_race(path: &Path) -> io::Result<Vec<u8>> {
        #[cfg(not(windows))]
        {
            fs::read(path)
        }
        #[cfg(windows)]
        {
            for attempt in 0..30_u32 {
                match fs::read(path) {
                    Ok(bytes) => return Ok(bytes),
                    Err(e) if is_transient_windows_lock(&e) && attempt + 1 < 30 => {
                        std::thread::sleep(std::time::Duration::from_millis(u64::from(
                            (attempt + 1).min(10),
                        )));
                    }
                    Err(e) => return Err(e),
                }
            }
            unreachable!()
        }
    }

    #[test]
    fn concurrent_writers_never_mix_their_bytes() {
        let root = temp_dir("race");
        let path = root.join("out");
        std::thread::scope(|scope| {
            for byte in b'a'..=b'h' {
                let path = &path;
                scope.spawn(move || {
                    for _ in 0..8 {
                        write_atomic(path, "out", &[byte; 4096]).expect("write");
                        let seen = read_under_race(path).expect("read");
                        assert_eq!(seen.len(), 4096);
                        assert!(seen.iter().all(|&b| b == seen[0]));
                    }
                });
            }
        });
        assert_eq!(names(&root), ["out"]);
        fs::remove_dir_all(&root).expect("clean up");
    }

    #[cfg(unix)]
    #[test]
    fn follows_symlinks_keeps_permissions_and_writes_devices_directly() {
        use std::os::unix::fs::{PermissionsExt as _, symlink};
        let root = temp_dir("unix");
        fs::create_dir_all(&root).expect("create dir");
        let (real, link) = (root.join("real"), root.join("link"));
        fs::write(&real, b"old").expect("write");
        fs::set_permissions(&real, fs::Permissions::from_mode(0o600)).expect("chmod");
        symlink(&real, &link).expect("symlink");
        write_atomic(&link, "out", b"new").expect("write through link");
        assert!(fs::symlink_metadata(&link).expect("meta").is_symlink());
        assert_eq!(fs::read(&real).expect("read"), b"new");
        let mode = fs::metadata(&real).expect("meta").permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        write_atomic(Path::new("/dev/null"), "out", b"gone").expect("device");
        assert!(!fs::metadata("/dev/null").expect("meta").is_file());
        fs::remove_dir_all(&root).expect("clean up");
    }
}

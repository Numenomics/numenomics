//! White-box lift of a Stan program for Cascade, shared by `numenomics-worker` and the language
//! bindings.
//!
//! [`lift_stan_model`] hides everything between a `.stan` file and a [`ModelGraph`]: finding a
//! `stanc`, compiling to its intermediate representation (MIR), a private on-disk cache of that
//! text, and the lift itself. Each failure is an `Err` with a readable reason, never a panic, so a
//! caller can always sample the model as a black box instead.
//!
//! The lift is not trusted here. `run_cascade_v06_with_model` compares the lifted density with the
//! compiled model before a run and at released draws after it.

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use numenomics_ir::ModelGraph;
use numenomics_stan::sha256::sha256_hex;

/// Where the program comes from.
#[derive(Clone, Copy, Debug)]
pub enum StanSource<'a> {
    /// A Stan program, compiled with `stanc --debug-mir`.
    Stan {
        /// The `.stan` file.
        file: &'a Path,
        /// The compiler to use. If it is `None` or missing, `NUMENOMICS_STANC`, the `BRIDGESTAN`
        /// and `CMDSTAN` installations, `PATH`, `~/.bridgestan` and `~/.cmdstan` are searched.
        stanc: Option<&'a Path>,
        /// Directory for cached MIR; `None` is the user's cache directory. It is made private to
        /// the user, and not used if that is impossible.
        cache_dir: Option<&'a Path>,
    },
    /// Output of an earlier `stanc --debug-mir`, with that of `stanc --info` if there is any.
    Mir {
        /// The MIR text file.
        file: &'a Path,
        /// The `--info` JSON file.
        info: Option<&'a Path>,
    },
}

/// A lifted Stan program.
#[derive(Debug)]
pub struct StanLift {
    /// The model, for `run_cascade_v06_with_model`.
    pub model: ModelGraph,
    /// True if the whole density compiles. Cascade then samples on the compiled density, which
    /// needs no lock, unless its comparison with the shared library refuses it. A caller can read
    /// this before it decides whether chains run in parallel.
    pub compiles: bool,
}

/// Lift a Stan program with its data, given as JSON text or as the path of a JSON file. `None`
/// means that the program has no data.
///
/// # Errors
/// Returns why the program cannot be lifted, for example that there is no `stanc` or that the
/// program calls an unsupported function.
pub fn lift_stan_model(source: StanSource<'_>, data: Option<&str>) -> Result<StanLift, String> {
    let data_json = match data.map(str::trim) {
        None | Some("") => "{}".to_owned(),
        Some(text) if text.starts_with('{') => text.to_owned(),
        Some(path) => read(Path::new(path))?,
    };
    let (mir, info) = match source {
        StanSource::Stan {
            file,
            stanc,
            cache_dir,
        } => (compile_to_mir(file, stanc, cache_dir)?, None),
        StanSource::Mir { file, info } => (read(file)?, info.and_then(|p| read(p).ok())),
    };
    catch_unwind(AssertUnwindSafe(|| {
        ModelGraph::from_stan_mir(&mir, info.as_deref(), &data_json).map(|model| StanLift {
            compiles: matches!(model.compile_peeled_density(), Some(Ok(_)))
                || model.compile_density().is_ok(),
            model,
        })
    }))
    .map_err(|_| "the lift panicked".to_owned())?
    .map_err(|e| e.to_string())
}

fn read(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))
}

/// `stanc --info` only annotates the lift report, never the [`ModelGraph`], so nobody pays for a
/// second compiler process.
fn compile_to_mir(
    file: &Path,
    stanc: Option<&Path>,
    cache_dir: Option<&Path>,
) -> Result<String, String> {
    let program = fs::read(file).map_err(|e| format!("cannot read {}: {e}", file.display()))?;
    let stanc = find_stanc(stanc).ok_or("no stanc found")?;
    let cached = cache_key(&program, &stanc)
        .and_then(|key| Some(private_cache_dir(cache_dir)?.join(format!("{key}.mir"))));
    if let Some(path) = &cached
        && fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_file())
        && let Ok(mir) = fs::read_to_string(path)
        && !mir.is_empty()
    {
        return Ok(mir);
    }
    let out = Command::new(&stanc)
        .arg("--debug-mir")
        .arg(file)
        .output()
        .map_err(|e| format!("cannot run {}: {e}", stanc.display()))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let first = stderr.lines().find(|l| !l.trim().is_empty());
        return Err(format!("stanc failed: {}", first.unwrap_or("no message")));
    }
    let mir = String::from_utf8(out.stdout).map_err(|_| "stanc wrote invalid UTF-8".to_owned())?;
    if !mir.is_empty()
        && let Some(path) = &cached
    {
        store(path, &mir);
    }
    Ok(mir)
}

/// Write by renaming, so that concurrent runs never read half a file.
fn store(path: &Path, text: &str) {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("mir.{}.{seq}.tmp", std::process::id()));
    if fs::write(&tmp, text).is_err() || fs::rename(&tmp, path).is_err() {
        let _ = fs::remove_file(&tmp);
    }
}

fn find_stanc(explicit: Option<&Path>) -> Option<PathBuf> {
    let stanc = |dir: PathBuf| dir.join(format!("stanc{}", env::consts::EXE_SUFFIX));
    let var = |name: &str| env::var_os(name).filter(|v| !v.is_empty());
    let mut candidates: Vec<PathBuf> = explicit.map(Path::to_path_buf).into_iter().collect();
    candidates.extend(var("NUMENOMICS_STANC").map(PathBuf::from));
    for name in ["BRIDGESTAN", "CMDSTAN"] {
        candidates.extend(var(name).map(|v| stanc(PathBuf::from(v).join("bin"))));
    }
    if let Some(path) = var("PATH") {
        for dir in env::split_paths(&path) {
            candidates.push(dir.join(format!("stanc3{}", env::consts::EXE_SUFFIX)));
            candidates.push(stanc(dir));
        }
    }
    // `~/.bridgestan/bridgestan-<version>` and `~/.cmdstan/cmdstan-<version>`, latest first.
    // R on Windows sets `HOME` and calls it `~`, but it is not the profile directory.
    if let Some(home) = var("HOME").map(PathBuf::from).or_else(env::home_dir) {
        for base in [".bridgestan", ".cmdstan"] {
            let mut installed: Vec<PathBuf> = fs::read_dir(home.join(base))
                .into_iter()
                .flatten()
                .filter_map(Result::ok)
                .map(|e| e.path())
                .collect();
            installed.sort_by_cached_key(|p| std::cmp::Reverse(version(p.file_name())));
            candidates.extend(installed.into_iter().map(|p| stanc(p.join("bin"))));
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

/// The numbers in a directory name, so that `2.10.0` is later than `2.9.0`.
fn version(name: Option<&OsStr>) -> Vec<u64> {
    name.unwrap_or_default()
        .to_string_lossy()
        .split(|c: char| !c.is_ascii_digit())
        .filter_map(|n| n.parse().ok())
        .collect()
}

/// The program and the identity of the compiler; `None` for a program with `#include`, because the
/// included files are not hashed.
fn cache_key(program: &[u8], stanc: &Path) -> Option<String> {
    if program.windows(8).any(|w| w == b"#include") {
        return None;
    }
    let meta = fs::metadata(stanc).ok();
    let mtime_ns = meta
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    let size = meta.as_ref().map_or(0, fs::Metadata::len);
    let compiler = sha256_hex(format!("{}:{mtime_ns}:{size}", stanc.display()).as_bytes());
    Some(format!("{}-{}", sha256_hex(program), &compiler[..16]))
}

fn user_cache_dir() -> Option<PathBuf> {
    let absolute = |name: &str| {
        env::var_os(name)
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
    };
    absolute("XDG_CACHE_HOME")
        .or_else(|| absolute("HOME").map(|home| home.join(".cache")))
        .map(|p| p.join("numenomics").join("mir"))
}

/// Create `dir` (default: the user's cache directory) for this user alone. Returns `None` if it is
/// a symlink, belongs to somebody else or stays open to others.
#[cfg(unix)]
fn private_cache_dir(dir: Option<&Path>) -> Option<PathBuf> {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
    let uid = fs::metadata("/proc/self")
        .ok()
        .map(|m| m.uid())
        .or_else(|| env::var("UID").ok().and_then(|s| s.parse::<u32>().ok()));
    let dir = dir
        .map(Path::to_path_buf)
        .or_else(user_cache_dir)
        .or_else(|| uid.map(|u| env::temp_dir().join(format!("numenomics-mir-cache-{u}"))))?;
    if fs::symlink_metadata(&dir).is_err() {
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true).mode(0o700).create(&dir).ok()?;
    }
    let meta = fs::symlink_metadata(&dir).ok()?;
    let ours = meta.file_type().is_dir() && uid.is_none_or(|u| meta.uid() == u);
    let open_to_others = (meta.mode() & 0o077) != 0;
    let private = ours
        && (!open_to_others
            || fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).is_ok());
    private.then_some(dir)
}

#[cfg(not(unix))]
fn private_cache_dir(dir: Option<&Path>) -> Option<PathBuf> {
    let dir = dir.map(Path::to_path_buf).or_else(user_cache_dir)?;
    fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

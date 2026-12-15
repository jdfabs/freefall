//! The on-disk episode store: private files, listing, and deletion that never follows symlinks.
use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

pub const ENV_DIR: &str = "FREEFALL_EPISODES_DIR";

/// `$FREEFALL_EPISODES_DIR`, else `$XDG_DATA_HOME/freefall/episodes`, else `~/.local/share/...`.
pub fn episodes_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os(ENV_DIR).filter(|d| !d.is_empty()) {
        return PathBuf::from(dir);
    }
    let base = std::env::var_os("XDG_DATA_HOME")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("freefall").join("episodes")
}

/// Creates `path` and missing parents with mode 0700.
pub fn create_private_dir(path: &Path) -> Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder
        .create(path)
        .with_context(|| format!("Creating {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // Tighten a directory that already existed with looser permissions.
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

fn private_options(append: bool) -> OpenOptions {
    let mut options = OpenOptions::new();
    options.create(true).write(true);
    if append {
        options.append(true);
    } else {
        options.truncate(true);
    }
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options
}

pub fn open_private(path: &Path, append: bool) -> Result<File> {
    private_options(append)
        .open(path)
        .with_context(|| format!("Opening {}", path.display()))
}

pub fn write_private(path: &Path, data: &[u8]) -> Result<()> {
    open_private(path, false)?
        .write_all(data)
        .with_context(|| format!("Writing {}", path.display()))
}

/// A session id is a single plain path component.
pub fn check_id(id: &str) -> Result<()> {
    ensure!(
        !id.is_empty()
            && !id.starts_with('.')
            && id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_')),
        "Invalid episode id {id:?}"
    );
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    pub id: String,
    pub started_unix_ms: u64,
    pub brain: String,
    pub model: Option<String>,
    pub steps: usize,
    pub requests: usize,
}

pub fn read_jsonl(path: &Path) -> Vec<Value> {
    fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect()
}

pub fn meta(root: &Path, id: &str) -> Result<Value> {
    check_id(id)?;
    let path = root.join(id).join("meta.json");
    serde_json::from_slice(&fs::read(&path).with_context(|| format!("Reading {}", path.display()))?)
        .with_context(|| format!("Parsing {}", path.display()))
}

pub fn summarize(root: &Path, id: &str) -> Result<Summary> {
    let meta = meta(root, id)?;
    let lines = read_jsonl(&root.join(id).join("steps.jsonl"));
    let steps: Vec<&Value> = lines.iter().filter(|l| l["kind"] == "step").collect();
    let mut requests: Vec<u64> = steps
        .iter()
        .filter_map(|s| s["request_id"].as_u64())
        .collect();
    requests.sort_unstable();
    requests.dedup();
    Ok(Summary {
        id: id.to_owned(),
        started_unix_ms: meta["started_unix_ms"].as_u64().unwrap_or(0),
        brain: meta["brain"].as_str().unwrap_or("?").to_owned(),
        model: meta["model"].as_str().map(str::to_owned),
        steps: steps.len(),
        requests: requests.len(),
    })
}

/// Episodes, oldest first. Entries that are symlinks or lack a readable meta.json are skipped.
pub fn list(root: &Path) -> Result<Vec<Summary>> {
    let mut out = Vec::new();
    let entries = match fs::read_dir(root) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(out),
        Err(e) => return Err(e).with_context(|| format!("Reading {}", root.display())),
    };
    for entry in entries.flatten() {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        let Some(id) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if kind.is_dir()
            && let Ok(summary) = summarize(root, &id)
        {
            out.push(summary);
        }
    }
    out.sort_by(|a, b| (a.started_unix_ms, &a.id).cmp(&(b.started_unix_ms, &b.id)));
    Ok(out)
}

/// Removes one episode. A symlink at the id is unlinked, never followed.
pub fn delete(root: &Path, id: &str) -> Result<()> {
    check_id(id)?;
    let path = root.join(id);
    let meta = fs::symlink_metadata(&path).with_context(|| format!("No episode {id}"))?;
    if meta.file_type().is_symlink() {
        fs::remove_file(&path)?;
    } else if meta.is_dir() {
        // remove_dir_all unlinks symlinks inside the tree instead of following them.
        fs::remove_dir_all(&path)?;
    } else {
        bail!("{} is not an episode directory", path.display());
    }
    Ok(())
}

/// Removes every episode directory (and stray symlink) directly under `root`; returns the count.
/// Regular files in `root` are left alone and `root` itself is kept.
pub fn purge(root: &Path) -> Result<usize> {
    let entries = match fs::read_dir(root) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e).with_context(|| format!("Reading {}", root.display())),
    };
    let mut count = 0;
    for entry in entries.flatten() {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_symlink() {
            fs::remove_file(entry.path())?;
        } else if kind.is_dir() {
            fs::remove_dir_all(entry.path())?;
        } else {
            continue;
        }
        count += 1;
    }
    Ok(count)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};

    fn episode(root: &Path, id: &str) {
        create_private_dir(&root.join(id)).unwrap();
        write_private(
            &root.join(id).join("meta.json"),
            br#"{"schema":1,"session_id":"x","started_unix_ms":5,"brain":"local","model":null}"#,
        )
        .unwrap();
    }

    #[test]
    fn private_modes() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("a/b");
        create_private_dir(&dir).unwrap();
        assert_eq!(fs::metadata(&dir).unwrap().mode() & 0o777, 0o700);
        let file = dir.join("f");
        write_private(&file, b"x").unwrap();
        assert_eq!(fs::metadata(&file).unwrap().mode() & 0o777, 0o600);
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        create_private_dir(&dir).unwrap();
        assert_eq!(fs::metadata(&dir).unwrap().mode() & 0o777, 0o700);
    }

    #[test]
    fn ids_must_be_plain_components() {
        for bad in ["", ".", "..", "../x", "a/b", ".hidden", "a b"] {
            assert!(check_id(bad).is_err(), "{bad}");
        }
        assert!(check_id("1700000-ab12cd34").is_ok());
    }

    #[test]
    fn delete_unlinks_symlinks_without_following() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("eps");
        let outside = tmp.path().join("outside");
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("keep"), b"1").unwrap();
        episode(&root, "real");
        symlink(&outside, root.join("link")).unwrap();
        // A symlink nested inside an episode must not be followed either.
        symlink(&outside, root.join("real").join("nested")).unwrap();
        delete(&root, "link").unwrap();
        assert!(outside.join("keep").exists());
        assert!(fs::symlink_metadata(root.join("link")).is_err());
        delete(&root, "real").unwrap();
        assert!(outside.join("keep").exists());
        assert!(!root.join("real").exists());
        assert!(delete(&root, "../outside").is_err());
        assert!(outside.exists());
    }

    #[test]
    fn purge_removes_episodes_only_inside_root() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("eps");
        let outside = tmp.path().join("outside");
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("keep"), b"1").unwrap();
        episode(&root, "a");
        episode(&root, "b");
        symlink(&outside, root.join("c")).unwrap();
        symlink(outside.join("keep"), root.join("d")).unwrap();
        symlink(&outside, root.join("a").join("shots")).unwrap();
        fs::write(root.join("notes.txt"), b"x").unwrap();
        assert_eq!(purge(&root).unwrap(), 4);
        assert!(outside.join("keep").exists());
        assert!(root.join("notes.txt").exists());
        assert!(root.exists());
        assert_eq!(purge(&tmp.path().join("missing")).unwrap(), 0);
    }

    #[test]
    fn list_skips_symlinks_and_orders_by_start() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("eps");
        episode(&root, "b");
        episode(&root, "a");
        let outside = tmp.path().join("outside");
        episode(tmp.path(), "outside");
        symlink(&outside, root.join("c")).unwrap();
        let ids: Vec<_> = list(&root).unwrap().into_iter().map(|s| s.id).collect();
        assert_eq!(ids, ["a", "b"]);
    }
}

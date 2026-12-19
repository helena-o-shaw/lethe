//! Atomic writes for OAuth token files.
//!
//! Token files hold bearer credentials, so they must never be truncated in
//! place and must not be readable by other users on Unix. Each write creates
//! a uniquely named temporary file in the destination directory with mode
//! 0600 at creation, writes the complete payload, and renames it over the
//! destination. On failure before the rename, the old file stays intact and
//! the temporary file is removed.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use uuid::Uuid;

struct TempFile {
    file: File,
    path: PathBuf,
}

/// Write `bytes` to `path` atomically. Error messages include only paths,
/// never the file contents.
pub(crate) fn write_private_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let Some(parent) = path.parent() else {
        bail!("token path has no parent: {}", path.display());
    };
    fs::create_dir_all(parent)
        .with_context(|| format!("creating token directory {}", parent.display()))?;

    #[cfg(test)]
    let fail_before_rename = take_fail_before_rename();

    let temp = create_temp_file(path, parent)?;
    let result = (|| -> Result<()> {
        {
            let mut file = temp.file;
            file.write_all(bytes)
                .with_context(|| format!("writing {}", temp.path.display()))?;
            file.sync_all()
                .with_context(|| format!("syncing {}", temp.path.display()))?;
        }
        #[cfg(test)]
        if fail_before_rename {
            bail!("simulated pre-rename failure for {}", temp.path.display());
        }
        fs::rename(&temp.path, path)
            .with_context(|| format!("renaming {} to {}", temp.path.display(), path.display()))?;
        Ok(())
    })();

    if let Err(error) = result {
        let _ = fs::remove_file(&temp.path);
        return Err(error);
    }
    Ok(())
}

fn create_temp_file(path: &Path, parent: &Path) -> Result<TempFile> {
    let file_name = path
        .file_name()
        .ok_or_else(|| anyhow!("token path has no file name: {}", path.display()))?
        .to_string_lossy();

    for _ in 0..16 {
        let temp_path = parent.join(format!(
            ".{file_name}.tmp-{}-{}",
            std::process::id(),
            Uuid::new_v4()
        ));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&temp_path) {
            Ok(file) => {
                return Ok(TempFile {
                    file,
                    path: temp_path,
                });
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(error).with_context(|| {
                    format!("creating temporary token file in {}", parent.display())
                });
            }
        }
    }
    bail!(
        "could not create a unique temporary token file in {}",
        parent.display()
    )
}

#[cfg(test)]
thread_local! {
    static FAIL_BEFORE_RENAME: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn fail_next_write_before_rename() {
    FAIL_BEFORE_RENAME.with(|flag| flag.set(true));
}

#[cfg(test)]
fn take_fail_before_rename() -> bool {
    FAIL_BEFORE_RENAME.with(|flag| flag.replace(false))
}

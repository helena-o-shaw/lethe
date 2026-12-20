//! Atomic writes for OAuth token files.
//!
//! Token files hold bearer credentials, so they must never be truncated in
//! place and must not be readable by other users on Unix. Each write creates
//! a uniquely named temporary file in the destination directory with mode
//! 0600 at creation, writes the complete payload, and renames it over the
//! destination. On failure before the rename, the old file stays intact and
//! the temporary file is removed.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, Weak};

use anyhow::{Context, Result, anyhow, bail};
use tokio::sync::Mutex as AsyncMutex;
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

/// Process-wide refresh lock for one token file path.
///
/// Different client instances in the same process that point at the same
/// token file share this lock, so only one task refreshes at a time.
pub(crate) fn refresh_lock_for(path: &Path) -> Arc<AsyncMutex<()>> {
    static REFRESH_LOCKS: OnceLock<std::sync::Mutex<HashMap<PathBuf, Weak<AsyncMutex<()>>>>> =
        OnceLock::new();

    let registry = REFRESH_LOCKS.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    let key = refresh_lock_key(path);
    let mut guard = registry.lock().unwrap_or_else(|error| error.into_inner());
    guard.retain(|_, lock| lock.strong_count() > 0);
    if let Some(lock) = guard.get(&key).and_then(Weak::upgrade) {
        return lock;
    }
    let lock = Arc::new(AsyncMutex::new(()));
    guard.insert(key, Arc::downgrade(&lock));
    lock
}

fn refresh_lock_key(path: &Path) -> PathBuf {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if let Ok(parent) = fs::canonicalize(parent)
        && let Some(name) = path.file_name()
    {
        return parent.join(name);
    }
    if path.is_absolute() {
        return path.to_path_buf();
    }
    std::env::current_dir()
        .map(|cwd| cwd.join(path))
        .unwrap_or_else(|_| path.to_path_buf())
}

fn refresh_lock_path(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "tokens.json".to_string());
    path.with_file_name(format!(".{name}.lock"))
}

/// Cross-process refresh lock guard. The sidecar lock file is never renamed
/// with the token file, so every process locks the same inode even while the
/// token file is replaced atomically.
pub(crate) struct TokenFileLock {
    file: File,
}

impl Drop for TokenFileLock {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// Acquire the cross-process refresh lock for `path`. Blocking file lock
/// waits run on the blocking pool so async worker threads stay free.
pub(crate) async fn lock_token_file(path: &Path) -> Result<TokenFileLock> {
    let lock_path = refresh_lock_path(path);
    let Some(parent) = lock_path.parent().map(Path::to_path_buf) else {
        bail!("token lock path has no parent: {}", lock_path.display());
    };
    tokio::task::spawn_blocking(move || -> Result<TokenFileLock> {
        fs::create_dir_all(&parent)
            .with_context(|| format!("creating token directory {}", parent.display()))?;
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let file = options
            .open(&lock_path)
            .with_context(|| format!("opening token lock {}", lock_path.display()))?;
        file.lock()
            .with_context(|| format!("locking token lock {}", lock_path.display()))?;
        Ok(TokenFileLock { file })
    })
    .await
    .map_err(|error| anyhow!("token file lock task failed: {error}"))?
}

#[cfg(test)]
thread_local! {
    static FAIL_BEFORE_RENAME: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::collections::VecDeque;
    use std::path::{Path, PathBuf};
    use std::process::Stdio;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use serde_json::Value;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::process::{Child, Command};
    use tokio::task::JoinHandle;

    #[derive(Clone)]
    pub(crate) struct MockResponse {
        pub(crate) status: u16,
        pub(crate) body: String,
        pub(crate) delay: Duration,
    }

    impl MockResponse {
        pub(crate) fn json(status: u16, body: Value) -> Self {
            Self {
                status,
                body: body.to_string(),
                delay: Duration::ZERO,
            }
        }

        pub(crate) fn with_delay(mut self, delay: Duration) -> Self {
            self.delay = delay;
            self
        }
    }

    pub(crate) struct MockServer {
        pub(crate) url: String,
        requests: Arc<Mutex<Vec<String>>>,
        task: JoinHandle<()>,
    }

    impl Drop for MockServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    impl MockServer {
        pub(crate) async fn start(responses: Vec<MockResponse>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind mock token server");
            let addr = listener.local_addr().expect("mock server address");
            let requests = Arc::new(Mutex::new(Vec::new()));
            let requests_for_task = Arc::clone(&requests);
            let responses = Arc::new(Mutex::new(VecDeque::from(responses)));
            let task = tokio::spawn(async move {
                while let Ok((mut socket, _)) = listener.accept().await {
                    let requests = Arc::clone(&requests_for_task);
                    let responses = Arc::clone(&responses);
                    tokio::spawn(async move {
                        let Ok(body) = read_request_body(&mut socket).await else {
                            return;
                        };
                        requests.lock().unwrap().push(body);
                        let response = responses.lock().unwrap().pop_front().unwrap_or_else(|| {
                            MockResponse::json(
                                500,
                                serde_json::json!({"error": "unexpected refresh request"}),
                            )
                        });
                        if !response.delay.is_zero() {
                            tokio::time::sleep(response.delay).await;
                        }
                        let reason = match response.status {
                            200 => "OK",
                            400 => "Bad Request",
                            401 => "Unauthorized",
                            500 => "Internal Server Error",
                            _ => "Error",
                        };
                        let head = format!(
                            "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            response.status,
                            reason,
                            response.body.len()
                        );
                        let _ = socket.write_all(head.as_bytes()).await;
                        let _ = socket.write_all(response.body.as_bytes()).await;
                        let _ = socket.shutdown().await;
                    });
                }
            });
            Self {
                url: format!("http://{addr}/oauth/token"),
                requests,
                task,
            }
        }

        pub(crate) fn request_count(&self) -> usize {
            self.requests.lock().unwrap().len()
        }

        pub(crate) fn requests(&self) -> Vec<String> {
            self.requests.lock().unwrap().clone()
        }
    }

    const REFRESH_CHILD_TOKEN_FILE: &str = "LETHE_TEST_REFRESH_CHILD_TOKEN_FILE";
    const REFRESH_CHILD_TOKEN_URL: &str = "LETHE_TEST_REFRESH_CHILD_TOKEN_URL";
    const REFRESH_CHILD_READY: &str = "LETHE_TEST_REFRESH_CHILD_READY";
    const REFRESH_CHILD_GO: &str = "LETHE_TEST_REFRESH_CHILD_GO";
    const REFRESH_CHILD_RESULT: &str = "LETHE_TEST_REFRESH_CHILD_RESULT";

    /// Coordinates a test client in a child process with a test client in the
    /// parent process so both call `ensure_access` at the same time.
    pub(crate) struct RefreshChildGate {
        pub(crate) token_file: PathBuf,
        pub(crate) token_url: String,
        ready: PathBuf,
        go: PathBuf,
        result: PathBuf,
    }

    impl RefreshChildGate {
        pub(crate) fn from_env() -> Option<Self> {
            let token_file = std::env::var_os(REFRESH_CHILD_TOKEN_FILE)?;
            let token_url = std::env::var(REFRESH_CHILD_TOKEN_URL).ok()?;
            let ready = std::env::var_os(REFRESH_CHILD_READY)?;
            let go = std::env::var_os(REFRESH_CHILD_GO)?;
            let result = std::env::var_os(REFRESH_CHILD_RESULT)?;
            Some(Self {
                token_file: PathBuf::from(token_file),
                token_url,
                ready: PathBuf::from(ready),
                go: PathBuf::from(go),
                result: PathBuf::from(result),
            })
        }

        pub(crate) fn new(dir: &Path, token_file: &Path, token_url: &str) -> Self {
            Self {
                token_file: token_file.to_path_buf(),
                token_url: token_url.to_string(),
                ready: dir.join("refresh-child-ready"),
                go: dir.join("refresh-child-go"),
                result: dir.join("refresh-child-result.json"),
            }
        }

        pub(crate) fn spawn_child(&self, test_name: &str) -> Child {
            let exe = std::env::current_exe().expect("current test executable");
            let mut command = Command::new(exe);
            command
                .arg("--exact")
                .arg(test_name)
                .arg("--nocapture")
                .env(REFRESH_CHILD_TOKEN_FILE, &self.token_file)
                .env(REFRESH_CHILD_TOKEN_URL, &self.token_url)
                .env(REFRESH_CHILD_READY, &self.ready)
                .env(REFRESH_CHILD_GO, &self.go)
                .env(REFRESH_CHILD_RESULT, &self.result)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            command.spawn().expect("spawn refresh child process")
        }

        pub(crate) fn signal_ready(&self) {
            std::fs::write(&self.ready, b"ready").expect("write child ready signal");
        }

        pub(crate) async fn wait_for_ready(&self) {
            wait_for_path(&self.ready, "child ready signal").await;
        }

        pub(crate) fn signal_go(&self) {
            std::fs::write(&self.go, b"go").expect("write go signal");
        }

        pub(crate) async fn wait_until_go(&self) {
            wait_for_path(&self.go, "go signal").await;
        }

        pub(crate) fn write_result(
            &self,
            result: &std::result::Result<(), String>,
            access_token: Option<&str>,
            refresh_token: Option<&str>,
        ) {
            let payload = serde_json::json!({
                "ok": result.is_ok(),
                "error": result.as_ref().err(),
                "access_token": access_token,
                "refresh_token": refresh_token,
            });
            std::fs::write(&self.result, serde_json::to_vec(&payload).unwrap())
                .expect("write child refresh result");
        }

        pub(crate) fn read_result(&self) -> Value {
            let raw = std::fs::read(&self.result).expect("read child refresh result");
            serde_json::from_slice(&raw).expect("parse child refresh result")
        }

        pub(crate) async fn wait_for_child(&self, child: Child) {
            let output = tokio::time::timeout(Duration::from_secs(30), child.wait_with_output())
                .await
                .expect("refresh child process timed out")
                .expect("wait for refresh child process");
            assert!(
                output.status.success(),
                "refresh child process failed with {}\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
        }
    }

    async fn wait_for_path(path: &Path, what: &str) {
        tokio::time::timeout(Duration::from_secs(30), async {
            while !path.exists() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {what}: {}", path.display()));
    }

    async fn read_request_body(socket: &mut tokio::net::TcpStream) -> std::io::Result<String> {
        let mut buffer = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end = loop {
            if let Some(index) = buffer.windows(4).position(|window| window == b"\r\n\r\n") {
                break index;
            }
            let read = socket.read(&mut chunk).await?;
            if read == 0 {
                return Ok(String::new());
            }
            buffer.extend_from_slice(&chunk[..read]);
        };
        let headers = String::from_utf8_lossy(&buffer[..header_end]);
        let content_length = headers
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().ok())
                    .flatten()
            })
            .unwrap_or(0);
        let body_start = header_end + 4;
        while buffer.len() < body_start + content_length {
            let read = socket.read(&mut chunk).await?;
            if read == 0 {
                break;
            }
            buffer.extend_from_slice(&chunk[..read]);
        }
        let body_end = buffer.len().min(body_start + content_length);
        Ok(String::from_utf8_lossy(&buffer[body_start..body_end]).into_owned())
    }
}

#[cfg(test)]
pub(crate) fn fail_next_write_before_rename() {
    FAIL_BEFORE_RENAME.with(|flag| flag.set(true));
}

#[cfg(test)]
fn take_fail_before_rename() -> bool {
    FAIL_BEFORE_RENAME.with(|flag| flag.replace(false))
}

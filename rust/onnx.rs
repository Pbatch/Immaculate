//! Shared ONNX Runtime environment and pooled session loading for ONNX-backed checks.

use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex, PoisonError};

use ort::environment::Environment;
use ort::session::Session;

/// Maximum number of concurrent single-threaded ONNX Runtime sessions per model.
///
/// Benchmarks on multi-core CPUs show that running up to 8 independent 1-thread sessions in
/// parallel across Rayon workers is 1.7x–5x faster than sharing a single multi-threaded session
/// behind a mutex, while keeping memory usage bounded on high-core-count machines.
const MAX_SESSIONS: usize = 8;

/// The ONNX Runtime environment, made on first use. ONNX Runtime allows one per process, even
/// after it is dropped, so every model shares it.
static ENVIRONMENT: Mutex<Option<Environment>> = Mutex::new(None);

/// A bounded pool of single-threaded ONNX Runtime sessions for one model.
///
/// The first session is loaded eagerly in [`SessionPool::new`] so missing or corrupt models fail
/// immediately. Additional sessions (up to `capacity`) are created lazily on demand only when
/// multiple worker threads run inference concurrently, so small folders pay no extra load cost.
pub struct SessionPool {
    environment: Environment,
    model: PathBuf,
    capacity: usize,
    intra_threads: usize,
    state: Mutex<PoolState>,
    available: Condvar,
}

struct PoolState {
    idle: Vec<Session>,
    created: usize,
}

/// Exclusive lease on a [`Session`] from a [`SessionPool`], returned to the pool on drop.
pub struct SessionLease<'a> {
    pool: &'a SessionPool,
    session: Option<Session>,
}

impl Deref for SessionLease<'_> {
    type Target = Session;

    fn deref(&self) -> &Self::Target {
        // `session` is only taken in `Drop`
        #[expect(clippy::unwrap_used, reason = "session is always Some until Drop")]
        self.session.as_ref().unwrap()
    }
}

impl DerefMut for SessionLease<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        // `session` is only taken in `Drop`
        #[expect(clippy::unwrap_used, reason = "session is always Some until Drop")]
        self.session.as_mut().unwrap()
    }
}

impl Drop for SessionLease<'_> {
    fn drop(&mut self) {
        if let Some(session) = self.session.take() {
            let mut state = self
                .pool
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            state.idle.push(session);
            drop(state);
            self.pool.available.notify_one();
        }
    }
}

impl SessionPool {
    /// Loads ONNX Runtime from `library` (if not already loaded) and creates a pool for `model`
    /// sized for `threads` worker threads, eagerly loading the first session to validate `model`.
    pub fn new(library: &Path, model: &Path, threads: usize) -> Result<Self, String> {
        let environment = environment(library)?;
        let capacity = threads.clamp(1, MAX_SESSIONS);
        let intra_threads = 1;
        let first =
            build_session(&environment, model, intra_threads).map_err(|err| err.to_string())?;
        let mut idle = Vec::with_capacity(capacity);
        idle.push(first);
        Ok(Self {
            environment,
            model: model.to_path_buf(),
            capacity,
            intra_threads,
            state: Mutex::new(PoolState { idle, created: 1 }),
            available: Condvar::new(),
        })
    }

    /// Checks out a [`Session`] from the pool, lazily creating one if below capacity or waiting
    /// until another worker returns one.
    pub fn checkout(&self) -> Result<SessionLease<'_>, ort::Error> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(session) = state.idle.pop() {
                drop(state);
                return Ok(SessionLease {
                    pool: self,
                    session: Some(session),
                });
            }
            if state.created < self.capacity {
                state.created += 1;
                drop(state);
                match build_session(&self.environment, &self.model, self.intra_threads) {
                    Ok(session) => {
                        return Ok(SessionLease {
                            pool: self,
                            session: Some(session),
                        });
                    }
                    Err(err) => {
                        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                        state.created -= 1;
                        drop(state);
                        self.available.notify_one();
                        return Err(err);
                    }
                }
            }
            state = self
                .available
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Builds a single ONNX Runtime session for `model` using `intra_threads` intra-op threads and
/// sequential inter-op execution, without busy-spinning.
fn build_session(
    environment: &Environment,
    model: &Path,
    intra_threads: usize,
) -> Result<Session, ort::Error> {
    Session::builder(environment)?
        .with_intra_threads(intra_threads)?
        .with_inter_threads(1)?
        // Idle threads would otherwise busy-wait for the next run, taking CPU from the
        // threads decoding images
        .with_intra_op_spinning(false)?
        .commit_from_file(model)
}

/// The process's ONNX Runtime environment, loading ONNX Runtime from `library` and making the
/// environment if this is the first call to succeed.
fn environment(library: &Path) -> Result<Environment, String> {
    // Held while the environment is made, so two threads can't both try to make one
    let mut shared = ENVIRONMENT.lock().unwrap_or_else(PoisonError::into_inner);
    let environment = if let Some(environment) = &*shared {
        environment.clone()
    } else {
        let created = ort::init_from(library)
            .map_err(|err| err.to_string())?
            .with_name("immaculate")
            .build()
            .map_err(|err| err.to_string())?;
        *shared = Some(created.clone());
        created
    };
    drop(shared);
    Ok(environment)
}

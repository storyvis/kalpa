//! Provider traits that all AI backends must implement.
//!
//! These traits define the contract for interacting with AI services.
//! Each provider (Gemini, Vertex AI, Fal, etc.) implements the relevant
//! traits to provide a unified interface.

use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::error::{KalpaError, KalpaResult, RateLimit};
use crate::generation::{
    GenerationRequest, GenerationResponse, SpeechRequest, TranscriptionRequest,
};
use crate::types::{
    CompletionRequest, CompletionResponse, EmbeddingRequest, EmbeddingResponse,
    ImageGenerationRequest, ImageGenerationResponse, VideoGenerationRequest,
    VideoGenerationResponse,
};

/// Opaque handle to an in-flight async/queue-based generation, used to poll.
/// Serializable, so a caller can persist it and resume or cancel later.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobHandle {
    /// Provider-side request/operation id (for logging + provenance): a fal
    /// request id, a Vertex operation name, a Gemini interaction id.
    pub provider_request_id: String,
    /// URL to poll for status, when the provider uses one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub poll_url: Option<String>,
    /// URL to fetch the final result, when distinct from `poll_url`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_url: Option<String>,
}

/// A job a provider has accepted, with the binding that runs it: what
/// [`crate::Dispatcher::resume`] and [`crate::Dispatcher::cancel`] take.
/// Serializable, so it can be stored (e.g. on a generation row) the moment
/// the provider accepts the job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcceptedJob {
    /// Provider name (the key of the dispatcher's provider map).
    pub provider: String,
    /// The provider-specific model slug the job runs on.
    pub provider_slug: String,
    /// The binding's region, when it has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    /// The provider's handle to the job.
    pub handle: JobHandle,
}

/// Result of submitting a generation. A synchronous provider finishes inline;
/// a queue-based provider returns a handle to poll.
pub enum SubmitOutcome {
    /// Work completed synchronously (HTTP response carried the result).
    Sync(GenerationResponse),
    /// Work completed synchronously, and the provider named it (e.g. a
    /// Gemini interaction id), for audit.
    SyncWithId {
        response: GenerationResponse,
        provider_request_id: String,
    },
    /// Work enqueued; poll `handle` to terminal state.
    Async(JobHandle),
}

/// Why a provider says a job failed, read from the provider's own error
/// code where it gives one (Google's canonical codes), so a caller can tell
/// a safety refusal from a bad argument from an outage without parsing text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureKind {
    /// The safety system withheld the output or refused the prompt.
    ContentPolicy,
    /// The request was invalid (Google code 3, HTTP 400/422).
    InvalidArgument,
    /// Quota or capacity was exhausted (Google code 8).
    ResourceExhausted,
    /// The service was unavailable (Google code 14).
    Unavailable,
    /// The provider's own deadline passed (Google code 4).
    DeadlineExceeded,
    /// An internal provider error (Google code 13).
    Internal,
    /// The job was cancelled (Google code 1).
    Cancelled,
    /// Anything else.
    Unknown,
}

/// A terminal job failure the provider reported: its kind and its message
/// (scrubbed of keys and resource paths).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobFailure {
    pub kind: FailureKind,
    pub message: String,
    /// How long the provider asked to be left alone, when it said.
    pub retry_after: Option<Duration>,
}

impl JobFailure {
    /// A failure of `kind`; the message is scrubbed.
    pub fn new(kind: FailureKind, message: impl AsRef<str>) -> Self {
        Self {
            kind,
            message: scrub_failure(message.as_ref()),
            retry_after: None,
        }
    }

    /// A failure from a Google canonical (`google.rpc.Code`) error code.
    pub fn from_google_code(code: i64, message: impl AsRef<str>) -> Self {
        let kind = match code {
            1 => FailureKind::Cancelled,
            3 | 9 | 11 => FailureKind::InvalidArgument,
            4 => FailureKind::DeadlineExceeded,
            8 => FailureKind::ResourceExhausted,
            13 => FailureKind::Internal,
            14 => FailureKind::Unavailable,
            _ => FailureKind::Unknown,
        };
        Self::new(kind, message)
    }

    /// The error a caller gets for this failure:
    ///
    /// | kind | error |
    /// |---|---|
    /// | `ContentPolicy` | [`KalpaError::ContentPolicy`] |
    /// | `InvalidArgument` | `ProviderError { status: 400 }` |
    /// | `ResourceExhausted` | [`KalpaError::RateLimited`] (with `retry_after`) |
    /// | `Unavailable` | `ProviderError { status: 503 }` |
    /// | `DeadlineExceeded` | `ProviderError { status: 504 }` |
    /// | `Internal` | `ProviderError { status: 500 }` |
    /// | `Cancelled` | `ProviderError { status: 409 }` |
    /// | `Unknown` | `ProviderError { status: 502 }` |
    ///
    /// The job is over in every case, so resubmitting does not duplicate it.
    pub fn into_error(self, provider: &str) -> KalpaError {
        let message = format!("{provider}: {}", self.message);
        let status = match self.kind {
            FailureKind::ContentPolicy => return KalpaError::ContentPolicy(message),
            FailureKind::ResourceExhausted => {
                return KalpaError::RateLimited(RateLimit {
                    message,
                    retry_after: self.retry_after,
                })
            }
            FailureKind::InvalidArgument => 400,
            FailureKind::Unavailable => 503,
            FailureKind::DeadlineExceeded => 504,
            FailureKind::Internal => 500,
            FailureKind::Cancelled => 409,
            FailureKind::Unknown => 502,
        };
        KalpaError::ProviderError { status, message }
    }
}

/// An `Unknown` failure: eases porting `PollStatus::Failed(message)`.
impl From<String> for JobFailure {
    fn from(message: String) -> Self {
        Self::new(FailureKind::Unknown, message)
    }
}

impl From<&str> for JobFailure {
    fn from(message: &str) -> Self {
        Self::new(FailureKind::Unknown, message)
    }
}

impl std::fmt::Display for JobFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)
    }
}

/// A provider message made safe to pass on: keys redacted (see
/// [`crate::http::scrub`]) and resource paths (`projects/123/locations/…`,
/// `gs://bucket/…`) replaced.
fn scrub_failure(message: &str) -> String {
    let words: Vec<&str> = message
        .split_whitespace()
        .map(|w| {
            if w.contains("projects/") || w.contains("gs://") {
                "[resource]"
            } else {
                w
            }
        })
        .collect();
    crate::http::scrub(&words.join(" "))
}

/// Status returned while polling an async generation.
pub enum PollStatus {
    /// Waiting in the provider queue.
    InQueue { position: Option<u32> },
    /// Actively running.
    InProgress,
    /// Done — carries the result.
    Completed(GenerationResponse),
    /// Failed for good — carries the provider's classified reason.
    Failed(JobFailure),
}

/// Unified multimodal generation provider. Every modality endpoint is a thin
/// wrapper over this; `submit`/`poll` cover both the synchronous and the
/// queue-based provider lifecycles (see the design doc's AIMD section).
#[async_trait]
pub trait GenerationProvider: Send + Sync {
    /// Provider name (e.g. "fal", "openai").
    fn name(&self) -> &str;

    /// Submit a generation. Returns inline result or a handle to poll.
    /// On rate limiting, return `KalpaError::RateLimited` so the limiter backs off.
    async fn submit(&self, request: &GenerationRequest) -> KalpaResult<SubmitOutcome>;

    /// Poll an async generation for its current status.
    async fn poll(&self, handle: &JobHandle) -> KalpaResult<PollStatus>;

    /// Ask the provider to stop an accepted job (best effort: a job already
    /// running may still finish, and be billed). A provider that cannot
    /// cancel keeps this default, which says so rather than pretending.
    async fn cancel(&self, _handle: &JobHandle) -> KalpaResult<()> {
        Err(KalpaError::Other(format!(
            "{}: cancelling a job is not supported",
            self.name()
        )))
    }
}

/// Provider that supports text-to-speech.
#[async_trait]
pub trait SpeechProvider: Send + Sync {
    fn name(&self) -> &str;
    async fn synthesize(&self, request: &SpeechRequest) -> KalpaResult<GenerationResponse>;
}

/// Provider that supports speech-to-text transcription.
#[async_trait]
pub trait TranscriptionProvider: Send + Sync {
    fn name(&self) -> &str;
    async fn transcribe(&self, request: &TranscriptionRequest) -> KalpaResult<GenerationResponse>;
}

/// Trait for providers that support text completion / chat.
#[async_trait]
pub trait CompletionProvider: Send + Sync {
    /// Returns the provider name (e.g., "gemini", "vertex", "openai").
    fn name(&self) -> &str;

    /// Returns the list of models supported by this provider.
    fn supported_models(&self) -> &[&str];

    /// Perform a text completion / chat request.
    async fn complete(&self, request: &CompletionRequest) -> KalpaResult<CompletionResponse>;

    /// Check if the provider is properly configured and reachable.
    async fn health_check(&self) -> KalpaResult<()>;
}

/// Trait for providers that support text embeddings.
#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    /// Returns the provider name.
    fn name(&self) -> &str;

    /// Returns the list of embedding models supported.
    fn supported_models(&self) -> &[&str];

    /// Generate embeddings for the given input texts.
    async fn embed(&self, request: &EmbeddingRequest) -> KalpaResult<EmbeddingResponse>;
}

/// Trait for providers that support image generation.
#[async_trait]
pub trait ImageGenerationProvider: Send + Sync {
    /// Returns the provider name.
    fn name(&self) -> &str;

    /// Returns the list of image generation models supported.
    fn supported_models(&self) -> &[&str];

    /// Generate images from a text prompt.
    async fn generate_image(
        &self,
        request: &ImageGenerationRequest,
    ) -> KalpaResult<ImageGenerationResponse>;
}

/// Trait for providers that support video generation.
#[async_trait]
pub trait VideoGenerationProvider: Send + Sync {
    /// Returns the provider name.
    fn name(&self) -> &str;

    /// Returns the list of video generation models supported.
    fn supported_models(&self) -> &[&str];

    /// Generate videos from a text prompt or image.
    async fn generate_video(
        &self,
        request: &VideoGenerationRequest,
    ) -> KalpaResult<VideoGenerationResponse>;
}

pub(crate) struct CancelOnDrop {
    pub(crate) provider: std::sync::Arc<dyn GenerationProvider>,
    pub(crate) handle: Option<JobHandle>,
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let provider = std::sync::Arc::clone(&self.provider);
            if let Ok(runtime) = tokio::runtime::Handle::try_current() {
                runtime.spawn(async move {
                    if !matches!(
                        tokio::time::timeout(
                            std::time::Duration::from_secs(10),
                            provider.cancel(&handle)
                        )
                        .await,
                        Ok(Ok(()))
                    ) {
                        tracing::warn!("Provider job cancellation did not complete successfully");
                    }
                });
            }
        }
    }
}

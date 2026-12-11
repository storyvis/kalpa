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

/// The media parameters a provider will send for a request, as it maps
/// them: an `aspect_ratio` or `resolution` from a `size` hint shows here as
/// the value used. `None` when the request did not set it and the provider
/// does not report its default, or the provider does not report at all.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppliedParams {
    /// The aspect ratio sent (`"16:9"`).
    pub aspect_ratio: Option<String>,
    /// The resolution or output size sent (`"1080p"`, `"2K"`).
    pub resolution: Option<String>,
    /// How many outputs one request makes, when the provider honours `n`
    /// (fal `num_images`, Imagen `sampleCount`, Gemini image calls); `None`
    /// for a provider that makes one whatever `n` says.
    pub outputs: Option<u32>,
}

impl AppliedParams {
    /// Whether nothing is reported.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// From the body a provider will send: the first of the dotted paths in
    /// `ratio` / `resolution` that holds a string.
    pub(crate) fn read(
        body: &serde_json::Value,
        ratio: &[&str],
        resolution: &[&str],
        outputs: Option<u32>,
    ) -> Self {
        let at = |path: &[&str]| {
            path.iter()
                .map(|p| {
                    p.split('.')
                        .try_fold(body, |v, k| v.get(k))
                        .and_then(serde_json::Value::as_str)
                })
                .find_map(|v| v.map(str::to_string))
        };
        Self {
            aspect_ratio: at(ratio),
            resolution: at(resolution),
            outputs,
        }
    }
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
    /// How many outputs (images) the provider will make, when more than one
    /// and it honours `n`: a result with fewer is [`KalpaError::Partial`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_outputs: Option<u32>,
    /// What the provider was sent (see [`AppliedParams`]), so a stored job
    /// says what it is making, and [`crate::Dispatcher::resume`] reports it.
    /// Absent in jobs stored before it existed.
    #[serde(default, skip_serializing_if = "AppliedParams::is_empty")]
    pub applied: AppliedParams,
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
    /// The credentials may not do this (Google code 7, HTTP 403): a
    /// statement about the binding's account, not the request.
    PermissionDenied,
    /// The credentials were not accepted (Google code 16, HTTP 401).
    Unauthenticated,
    /// The model, operation or resource does not exist (Google code 5, 404).
    NotFound,
    /// The provider does not offer this (Google code 12, HTTP 501).
    Unimplemented,
    /// Anything else.
    Unknown,
}

impl FailureKind {
    /// The kind a Google canonical code (`google.rpc.Code`) means. A code of
    /// 100 or more is read as an HTTP status (some APIs put one there).
    pub fn from_google_code(code: i64) -> Self {
        match code {
            1 => Self::Cancelled,
            // FAILED_PRECONDITION (9) is often about the binding (a model
            // not served in a location), but the request as sent fails.
            3 | 9 | 11 => Self::InvalidArgument,
            4 => Self::DeadlineExceeded,
            5 => Self::NotFound,
            7 => Self::PermissionDenied,
            8 => Self::ResourceExhausted,
            12 => Self::Unimplemented,
            13 => Self::Internal,
            14 => Self::Unavailable,
            16 => Self::Unauthenticated,
            100.. => Self::from_http_status(code),
            _ => Self::Unknown,
        }
    }

    /// The kind a Google canonical status name (`"RESOURCE_EXHAUSTED"`) means.
    pub fn from_google_status(status: &str) -> Option<Self> {
        let code = match status {
            "CANCELLED" => 1,
            "INVALID_ARGUMENT" => 3,
            "DEADLINE_EXCEEDED" => 4,
            "NOT_FOUND" => 5,
            "PERMISSION_DENIED" => 7,
            "RESOURCE_EXHAUSTED" => 8,
            "FAILED_PRECONDITION" => 9,
            "OUT_OF_RANGE" => 11,
            "UNIMPLEMENTED" => 12,
            "INTERNAL" => 13,
            "UNAVAILABLE" => 14,
            "UNAUTHENTICATED" => 16,
            "UNKNOWN" | "ABORTED" | "ALREADY_EXISTS" | "DATA_LOSS" => 2,
            _ => return None,
        };
        Some(Self::from_google_code(code))
    }

    /// The kind an HTTP status means.
    pub fn from_http_status(status: i64) -> Self {
        match status {
            400 | 422 => Self::InvalidArgument,
            401 => Self::Unauthenticated,
            403 => Self::PermissionDenied,
            404 => Self::NotFound,
            408 | 504 => Self::DeadlineExceeded,
            429 => Self::ResourceExhausted,
            500 => Self::Internal,
            501 => Self::Unimplemented,
            503 => Self::Unavailable,
            _ => Self::Unknown,
        }
    }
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

    /// A failure from a Google canonical (`google.rpc.Code`) error code (or
    /// an HTTP status, when 100 or more).
    pub fn from_google_code(code: i64, message: impl AsRef<str>) -> Self {
        Self::new(FailureKind::from_google_code(code), message)
    }

    /// The error a caller gets for this failure:
    ///
    /// | kind | error |
    /// |---|---|
    /// | `ContentPolicy` | [`KalpaError::ContentPolicy`] |
    /// | `InvalidArgument` | `ProviderError { status: 400 }` |
    /// | `ResourceExhausted` | [`KalpaError::RateLimited`] (with `retry_after`) |
    /// | `Unauthenticated` | [`KalpaError::Auth`] |
    /// | `PermissionDenied` | `ProviderError { status: 403 }` |
    /// | `NotFound` | `ProviderError { status: 404 }` |
    /// | `Unimplemented` | `ProviderError { status: 501 }` |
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
            FailureKind::Unauthenticated => return KalpaError::Auth(message),
            FailureKind::InvalidArgument => 400,
            FailureKind::PermissionDenied => 403,
            FailureKind::NotFound => 404,
            FailureKind::Unimplemented => 501,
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

/// A provider message made safe to pass on (see [`crate::http::scrub`]).
fn scrub_failure(message: &str) -> String {
    crate::http::scrub(message)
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

    /// Check a request without sending it: refuse what this provider would
    /// refuse at submit (an unsupported parameter, an unserved model), so a
    /// caller is not queued for admission only to be refused, and say what
    /// it will send ([`AppliedParams`]: what a `size` hint became, how many
    /// outputs to expect). The default accepts everything and reports
    /// nothing.
    fn validate(&self, _request: &GenerationRequest) -> KalpaResult<AppliedParams> {
        Ok(AppliedParams::default())
    }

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

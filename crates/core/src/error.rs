//! Unified error types for kalpa.

use std::time::Duration;
use thiserror::Error;

use crate::generation::GenerationResponse;
use crate::provider::AcceptedJob;

/// The main error type used across all kalpa crates.
#[derive(Debug, Error)]
pub enum KalpaError {
    /// HTTP/network-level error from the underlying client.
    /// Its text is scrubbed of resource paths (`projects/…`) and key-like
    /// words.
    #[error("HTTP error: {}", crate::http::scrub(&.0.to_string()))]
    Http(reqwest::Error),

    /// Serialization/deserialization error.
    #[error("Serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    /// The provider returned an error response.
    #[error("Provider error ({status}): {message}")]
    ProviderError { status: u16, message: String },

    /// Authentication error (missing or invalid credentials).
    #[error("Authentication error: {0}")]
    Auth(String),

    /// Rate limiting or quota exceeded.
    #[error("Rate limited: {0}")]
    RateLimited(RateLimit),

    /// Invalid configuration or parameters.
    #[error("Configuration error: {0}")]
    Config(String),

    /// The provider's safety system refused the prompt or withheld the
    /// output. Sending the same input again gets the same answer; nothing
    /// is left running.
    #[error("content_policy: {0}")]
    ContentPolicy(String),

    /// A request parameter this binding cannot honour as given (an aspect
    /// ratio it does not make, more images than it allows, an input it does
    /// not take). Refused before anything was sent, so nothing was billed.
    /// Not retryable on this binding; another binding may take it.
    #[error("unsupported parameter `{param}`: {reason}")]
    UnsupportedParameter {
        /// The request parameter (`aspect_ratio`, `n`, `seconds`, `image`, ...).
        param: String,
        /// Why it was refused.
        reason: String,
        /// The values this binding does take, when they are a short list.
        supported: Vec<String>,
    },

    /// The provider **accepted** the job (it is running, or ran, and may be
    /// billed), but kalpa could not deliver its result: polling failed past
    /// its budget, the deadline passed while polling, or the finished output
    /// could not be fetched.
    ///
    /// **Do not resubmit**: that starts (and bills) a second generation.
    /// Resume with [`crate::Dispatcher::resume`] or stop it with
    /// [`crate::Dispatcher::cancel`], using `job`.
    ///
    /// The text names the job by the last segment of its id only, never a
    /// project path; the full handle is in `job`.
    #[error(
        "{} accepted job {} but its result was not delivered (do not resubmit; resume or cancel it): {source}",
        job.provider,
        short_id(&job.handle.provider_request_id)
    )]
    AfterAcceptance {
        /// Everything needed to resume or cancel the job; serializable.
        job: Box<AcceptedJob>,
        /// Whether kalpa already asked the provider to cancel the job.
        cancel_requested: bool,
        /// What went wrong after acceptance.
        source: Box<KalpaError>,
    },

    /// The request reached the provider, but whether the provider accepted
    /// (started, and may bill) the work is unknown, and there is no handle
    /// to find out: the deadline passed while the submit was in flight, the
    /// connection failed after the request was sent, or a successful reply
    /// could not be read. Or the work was accepted but cannot be resumed
    /// (an Omni interaction on Vertex still running).
    ///
    /// **Do not resubmit blindly**: if the first one ran, a second one is
    /// billed too.
    #[error("{provider} may have accepted the request for {provider_slug}; its outcome is unknown (do not resubmit blindly): {source}")]
    SubmitOutcomeUnknown {
        provider: String,
        provider_slug: String,
        source: Box<KalpaError>,
    },

    /// Only part of a multi-output request was produced (e.g. 2 of 4
    /// images). The outputs that were made, and billed, are in `response`.
    /// Resubmitting the whole request bills them again: ask only for what
    /// is missing, if anything.
    #[error("only {delivered} of {requested} outputs were produced: {reason}")]
    Partial {
        response: Box<GenerationResponse>,
        requested: u32,
        delivered: u32,
        /// Why the rest failed (the first failure).
        reason: String,
    },

    /// No admission permit became free within the dispatcher's
    /// `acquire_timeout`. Nothing was sent; another binding may serve the
    /// request now.
    #[error("no capacity for {provider}:{provider_slug} within {waited:?}")]
    AdmissionTimeout {
        provider: String,
        provider_slug: String,
        waited: Duration,
    },

    /// Any other error.
    #[error("{0}")]
    Other(String),
}

/// A rate-limit refusal: what the provider said, and how long it asked to be
/// left alone (`Retry-After`, or Google's `RetryInfo.retryDelay`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RateLimit {
    pub message: String,
    pub retry_after: Option<Duration>,
}

impl std::fmt::Display for RateLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl From<String> for RateLimit {
    fn from(message: String) -> Self {
        Self {
            message,
            retry_after: None,
        }
    }
}

impl From<&str> for RateLimit {
    fn from(message: &str) -> Self {
        message.to_string().into()
    }
}

impl KalpaError {
    /// How long the provider asked to be left alone, when it said.
    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::RateLimited(limit) => limit.retry_after,
            _ => None,
        }
    }

    /// Whether sending the same request again cannot start a *second*
    /// generation of work that already ran, or may have.
    ///
    /// False for [`KalpaError::AfterAcceptance`] (the job was accepted:
    /// resume or cancel it), [`KalpaError::Partial`] (some outputs were made
    /// and billed), [`KalpaError::SubmitOutcomeUnknown`], and a transport
    /// error other than a failure to connect (the request may have arrived).
    /// This says nothing about whether a retry would succeed: a
    /// content-policy refusal is "safe" and pointless.
    pub fn is_safe_to_resubmit(&self) -> bool {
        match self {
            Self::AfterAcceptance { .. }
            | Self::Partial { .. }
            | Self::SubmitOutcomeUnknown { .. } => false,
            Self::Http(error) => !sent(error),
            _ => true,
        }
    }

    /// Whether this error came after the request may have been taken up by
    /// the provider: a transport failure once the request could have been
    /// sent, or a successful reply that could not be read.
    pub(crate) fn may_have_been_accepted(&self) -> bool {
        match self {
            Self::Http(error) => sent(error),
            Self::ProviderError {
                status: 502,
                message,
            } => message.starts_with(crate::http::UNREADABLE_RESPONSE),
            _ => false,
        }
    }

    /// The accepted job this error is about, when the provider had accepted
    /// one: persist it to resume or cancel later.
    pub fn accepted_job(&self) -> Option<&AcceptedJob> {
        match self {
            Self::AfterAcceptance { job, .. } => Some(job),
            _ => None,
        }
    }

    /// The HTTP status this error reads as, for callers that answer over
    /// HTTP: the provider's own for [`KalpaError::ProviderError`], 400 for a
    /// refusal of the request, 429 for capacity, the underlying error's for
    /// [`KalpaError::AfterAcceptance`]. `None` when there is no natural one.
    pub fn status(&self) -> Option<u16> {
        match self {
            Self::ProviderError { status, .. } => Some(*status),
            Self::ContentPolicy(_) | Self::UnsupportedParameter { .. } => Some(400),
            Self::RateLimited(_) | Self::AdmissionTimeout { .. } => Some(429),
            Self::Auth(_) => Some(401),
            Self::AfterAcceptance { source, .. } | Self::SubmitOutcomeUnknown { source, .. } => {
                source.status()
            }
            _ => None,
        }
    }

    /// This error from a long synchronous generation (an Omni video: one
    /// call that runs for minutes), as the caller should read it: a 500,
    /// 502 or 504 may come while the video is being made or after (a
    /// gateway timing out on a generation that goes on), so it is
    /// [`KalpaError::SubmitOutcomeUnknown`], as is a transport failure once
    /// sent. A 503 or 429 is a refusal before anything ran, and stays as it
    /// is. Short calls (an image, a Veo or fal enqueue) do not use this: a
    /// 5xx there is an ordinary failure (not billed; no operation or queue
    /// entry exists).
    pub(crate) fn after_long_generation(
        self,
        provider: impl Into<String>,
        provider_slug: impl Into<String>,
    ) -> Self {
        match self {
            Self::ProviderError {
                status: 500 | 502 | 504,
                ..
            } => Self::submit_outcome_unknown(provider, provider_slug, self),
            error if error.may_have_been_accepted() => {
                Self::submit_outcome_unknown(provider, provider_slug, error)
            }
            other => other,
        }
    }

    /// A [`KalpaError::SubmitOutcomeUnknown`].
    pub fn submit_outcome_unknown(
        provider: impl Into<String>,
        provider_slug: impl Into<String>,
        source: KalpaError,
    ) -> Self {
        Self::SubmitOutcomeUnknown {
            provider: provider.into(),
            provider_slug: provider_slug.into(),
            source: Box::new(source),
        }
    }

    /// An [`KalpaError::AfterAcceptance`] for `job` (not cancelled).
    pub fn after_acceptance(job: AcceptedJob, source: KalpaError) -> Self {
        Self::AfterAcceptance {
            job: Box::new(job),
            cancel_requested: false,
            source: Box::new(source),
        }
    }

    /// An [`KalpaError::UnsupportedParameter`].
    pub fn unsupported(
        param: impl Into<String>,
        reason: impl Into<String>,
        supported: &[&str],
    ) -> Self {
        Self::UnsupportedParameter {
            param: param.into(),
            reason: reason.into(),
            supported: supported.iter().map(|s| s.to_string()).collect(),
        }
    }
}

/// The last segment of a job id (`…/operations/abc` is `abc`): enough to
/// name it in a message without a project path.
/// Whether a transport error may have come after the request reached the
/// provider: not when it could not be built or the connection was never
/// made.
fn sent(error: &reqwest::Error) -> bool {
    !(error.is_connect() || error.is_builder())
}

fn short_id(id: &str) -> &str {
    id.rsplit('/').next().unwrap_or(id)
}

/// A convenience Result type for kalpa operations.
pub type KalpaResult<T> = Result<T, KalpaError>;

impl From<reqwest::Error> for KalpaError {
    fn from(error: reqwest::Error) -> Self {
        Self::Http(error.without_url())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_that_could_not_be_built_was_never_sent() {
        let error = reqwest::Client::new().get("not a url").build().unwrap_err();
        assert!(error.is_builder());
        let error = KalpaError::Http(error);
        assert!(!error.may_have_been_accepted());
        assert!(error.is_safe_to_resubmit());
    }

    #[tokio::test]
    async fn transport_errors_do_not_show_resource_paths() {
        // A local port nothing listens on: the connection is refused.
        let error = reqwest::Client::new()
            .post("http://127.0.0.1:9/v1/projects/secret-project/locations/x:predict")
            .send()
            .await
            .unwrap_err();
        let text = KalpaError::Http(error).to_string();
        assert!(!text.contains("secret-project"), "{text}");
        let wrapped = KalpaError::submit_outcome_unknown(
            "vertex",
            "veo",
            KalpaError::ProviderError {
                status: 500,
                message: crate::http::scrub("at projects/secret-project/operations/1"),
            },
        );
        assert!(!wrapped.to_string().contains("secret-project"), "{wrapped}");
    }

    #[test]
    fn a_long_generation_5xx_is_an_unknown_outcome_but_overload_is_not() {
        let error = |status| KalpaError::ProviderError {
            status,
            message: "x".into(),
        };
        for status in [500, 502, 504] {
            let e = error(status).after_long_generation("gemini", "omni");
            assert!(
                matches!(e, KalpaError::SubmitOutcomeUnknown { .. }),
                "{status}"
            );
            assert!(!e.is_safe_to_resubmit());
        }
        for status in [503, 429, 400] {
            let e = error(status).after_long_generation("gemini", "omni");
            assert!(matches!(e, KalpaError::ProviderError { .. }), "{status}");
            assert!(e.is_safe_to_resubmit());
        }
    }
}

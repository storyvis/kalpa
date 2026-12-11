//! Generation dispatcher: resolve a model ref → AIMD-gate → drive the provider
//! lifecycle (sync inline, or async submit→poll) → return a unified response.
//!
//! Admission is two-level: a per-binding limiter nested under a per-provider
//! parent (the account ceiling). A synchronous call holds both for its whole
//! life. An accepted async job holds its binding permit while it is polled,
//! but gives the provider permit back the moment the provider accepts it, so
//! a long video cannot hold the account's capacity away from short calls.
//! So once accepted, the async jobs in flight are bounded by the sum of the
//! per-binding limits, not by the provider ceiling, which bounds submits.
//!
//! Once a provider has accepted a job, a failure to deliver its result is
//! [`KalpaError::AfterAcceptance`], carrying the job, never a plain error a
//! caller might answer by submitting (and paying for) the work again. See
//! [`Dispatcher::generate_with`], [`Dispatcher::resume`] and
//! [`Dispatcher::cancel`].

use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::error::{KalpaError, KalpaResult};
use crate::generation::{
    GenerationRequest, GenerationResponse, ModelRef, SpeechRequest, TranscriptionRequest,
};
use crate::provider::{
    AcceptedJob, AppliedParams, CancelOnDrop, FailureKind, GenerationProvider, PollStatus,
    SpeechProvider, SubmitOutcome, TranscriptionProvider,
};
use crate::ratelimit::{AimdLimiter, LimiterRegistry, Permit};
use crate::registry::{Binding, Registry};
use crate::retry::{is_rate_limit_rejection, retry_if, RetryConfig};

/// A finished generation and where it ran.
#[derive(Debug, Clone)]
pub struct GenerationOutput {
    /// The result.
    pub response: GenerationResponse,
    /// The provider that ran it (the dispatcher's provider key).
    pub provider: String,
    /// The provider-specific model slug it ran on.
    pub provider_slug: String,
    /// The binding's region, when it has one.
    pub region: Option<String>,
    /// The provider's id for the work (fal request id, Vertex operation
    /// name, Gemini interaction id), when it gave one: for audit.
    pub provider_request_id: Option<String>,
    /// What the provider was sent for the media parameters: the ratio and
    /// resolution a `size` hint became, the outputs asked for. From
    /// [`Dispatcher::resume`], what the stored job recorded
    /// ([`AcceptedJob::applied`]). Empty for providers that do not report it.
    pub applied: AppliedParams,
}

/// Routes generation requests to providers, gated by per-binding AIMD limiters
/// (each nested under a per-provider parent ceiling).
pub struct Dispatcher {
    registry: Registry,
    providers: HashMap<String, Arc<dyn GenerationProvider>>,
    speech: HashMap<String, Arc<dyn SpeechProvider>>,
    transcription: HashMap<String, Arc<dyn TranscriptionProvider>>,
    limiters: Arc<LimiterRegistry>,
    poll_interval: Duration,
    generation_timeout: Duration,
    retry: RetryConfig,
    acquire_timeout: Option<Duration>,
    poll_failure_budget: u32,
    cancel_abandoned_jobs: bool,
}

/// How long [`Dispatcher::cancel`] waits for the provider.
const CANCEL_TIMEOUT: Duration = Duration::from_secs(10);

/// The longest wait between polls after failed polls.
const MAX_POLL_BACKOFF: Duration = Duration::from_secs(30);

impl Dispatcher {
    /// Build a dispatcher from a registry, provider instances (keyed by provider
    /// name), and the limiter registry.
    pub fn new(
        registry: Registry,
        providers: HashMap<String, Arc<dyn GenerationProvider>>,
        limiters: Arc<LimiterRegistry>,
    ) -> Self {
        Self {
            registry,
            providers,
            speech: HashMap::new(),
            transcription: HashMap::new(),
            limiters,
            poll_interval: Duration::from_secs(2),
            generation_timeout: Duration::from_secs(900),
            retry: RetryConfig::default(),
            acquire_timeout: None,
            poll_failure_budget: 8,
            cancel_abandoned_jobs: true,
        }
    }

    /// Register text-to-speech providers (keyed by provider name).
    pub fn with_speech_providers(
        mut self,
        speech: HashMap<String, Arc<dyn SpeechProvider>>,
    ) -> Self {
        self.speech = speech;
        self
    }

    /// Register transcription providers (keyed by provider name).
    pub fn with_transcription_providers(
        mut self,
        transcription: HashMap<String, Arc<dyn TranscriptionProvider>>,
    ) -> Self {
        self.transcription = transcription;
        self
    }

    /// Override the async poll interval.
    pub fn with_poll_interval(mut self, interval: Duration) -> Self {
        self.poll_interval = interval.max(Duration::from_millis(10));
        self
    }

    /// Override the overall generation deadline (including admission and polling).
    pub fn with_generation_timeout(mut self, timeout: Duration) -> Self {
        self.generation_timeout = timeout;
        self
    }

    /// Bound how long a call waits for admission (binding and provider
    /// permits together). When it passes, the call fails with
    /// [`KalpaError::AdmissionTimeout`] having sent nothing, so the caller
    /// can try another binding instead of queueing. Unbounded by default
    /// (within the generation deadline).
    pub fn with_acquire_timeout(mut self, timeout: Duration) -> Self {
        self.acquire_timeout = Some(timeout);
        self
    }

    /// How many failed polls in a row (5xx, a dropped connection, a
    /// timeout) an accepted job survives before the dispatcher gives up
    /// with [`KalpaError::AfterAcceptance`]. They back off from the poll
    /// interval to 30 s. A rate-limited poll does not count; it waits as
    /// long as the deadline allows. Default 8.
    pub fn with_poll_failure_budget(mut self, failures: u32) -> Self {
        self.poll_failure_budget = failures;
        self
    }

    /// Whether a job is cancelled at the provider, best effort, when the
    /// dispatcher stops waiting for it because the generation deadline
    /// passed or the caller dropped the call. Default true. Turn it off when
    /// the caller persists jobs (see [`Self::generate_with`]) and resumes
    /// them with [`Self::resume`].
    ///
    /// A job whose polls keep failing is never cancelled: it is running and
    /// billed, so it is handed back as [`KalpaError::AfterAcceptance`] to be
    /// resumed later.
    pub fn with_cancel_abandoned_jobs(mut self, cancel: bool) -> Self {
        self.cancel_abandoned_jobs = cancel;
        self
    }

    /// Override the submit-retry policy.
    ///
    /// Budget note: the default is 3 attempts with 500ms initial backoff and a
    /// 2.0 multiplier, so the *added* latency is at most 500ms + 1000ms = 1.5s
    /// (`max_backoff` never binds at 3 attempts). That fits well inside
    /// svstudio's 120s `MAX_SYNC_WAIT` and its ~120s poll budget. Raising
    /// `max_attempts` re-opens that question, and for a *synchronous* provider
    /// each attempt re-runs the whole generation, not just a submit.
    pub fn with_retry_config(mut self, retry: RetryConfig) -> Self {
        self.retry = retry;
        self
    }

    /// The model catalog backing this dispatcher (for `/v1/models`).
    pub fn registry(&self) -> &Registry {
        &self.registry
    }

    /// Run a billable provider call, retrying only rate-limit rejections and
    /// feeding every rejection to the AIMD limiter.
    ///
    /// Backpressure and retry are complementary rather than alternatives: the
    /// limiter narrows the concurrency window for *subsequent* work, while the
    /// retry re-issues *this* request after a backoff. Without the retry a 429
    /// is a hard failure for the caller even though the limiter has already
    /// adapted.
    ///
    /// Both permits stay held across the backoff sleeps. That is deliberate —
    /// releasing them would let a queued request take the slot we are about to
    /// reuse, defeating the backoff.
    async fn submit_with_retry<T, F, Fut>(
        &self,
        parent: &Arc<AimdLimiter>,
        binding: &Arc<AimdLimiter>,
        op: F,
    ) -> KalpaResult<T>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = KalpaResult<T>>,
    {
        retry_if(self.retry.clone(), is_rate_limit_rejection, || {
            let binding = Arc::clone(binding);
            let fut = op();
            async move {
                let result = fut.await;
                if let Err(e) = &result {
                    if capacity_error(e) {
                        parent.on_submit_rejected(None);
                        binding.on_submit_rejected(None); // fast-loop MD
                    }
                }
                result
            }
        })
        .await
    }

    /// Wait for one permit, within what is left of the acquire timeout.
    async fn acquire(
        &self,
        limiter: &Arc<AimdLimiter>,
        binding: &Binding,
        started: Instant,
    ) -> KalpaResult<Permit> {
        let Some(limit) = self.acquire_timeout else {
            return Ok(limiter.acquire().await);
        };
        limiter
            .acquire_timeout(limit.saturating_sub(started.elapsed()))
            .await
            .ok_or_else(|| KalpaError::AdmissionTimeout {
                provider: binding.provider.clone(),
                provider_slug: binding.provider_slug.clone(),
                waited: started.elapsed(),
            })
    }

    /// Binding capacity first, then the provider's: so one busy binding
    /// cannot reserve every provider permit while queued.
    async fn admit(
        &self,
        binding: &Binding,
    ) -> KalpaResult<(Arc<AimdLimiter>, Arc<AimdLimiter>, Permit, Permit)> {
        let (parent, limiter) = self.limiters.limiter_for(
            &binding.provider,
            &binding.provider_slug,
            binding.region.as_deref(),
        );
        let started = Instant::now();
        let permit = self.acquire(&limiter, binding, started).await?;
        let parent_permit = self.acquire(&parent, binding, started).await?;
        Ok((parent, limiter, permit, parent_permit))
    }

    /// Resolve, gate, and run a single generation to a terminal result.
    pub async fn generate(&self, request: &GenerationRequest) -> KalpaResult<GenerationResponse> {
        self.generate_with(request, |_| async {})
            .await
            .map(|output| output.response)
    }

    /// [`Self::generate`], with where it ran and the provider's id for it,
    /// and `on_accepted` awaited the moment an async provider accepts the job
    /// and before any polling, so the caller can persist the
    /// [`AcceptedJob`] (to a database, say) and later [`Self::resume`] or
    /// [`Self::cancel`] it. Not called for work a provider finishes
    /// synchronously. The job's cancellation is armed before the hook runs:
    /// a deadline that passes, or a caller that drops the call, while it
    /// runs cancels the job (when [`Self::with_cancel_abandoned_jobs`] is
    /// on). A hook that panics is caught: the job is left running and
    /// returned as [`KalpaError::AfterAcceptance`] (`cancel_requested:
    /// false`), so it is never orphaned. The hook's time counts toward the
    /// deadline.
    pub async fn generate_with<F, Fut>(
        &self,
        request: &GenerationRequest,
        on_accepted: F,
    ) -> KalpaResult<GenerationOutput>
    where
        F: FnOnce(AcceptedJob) -> Fut + Send,
        Fut: Future<Output = ()> + Send,
    {
        self.generate_with_hooks(request, || async { Ok(()) }, on_accepted)
            .await
    }

    /// [`Self::generate_with`], with `on_sending` awaited once the request
    /// is admitted (its binding and provider permits held), right before it
    /// is first sent: the last moment at which nothing has left for the
    /// provider. A caller that must never send twice records there that it
    /// is about to send (so a crash after it is known as "maybe sent", one
    /// before it as "not sent"). An `Err` from it sends nothing and is the
    /// result. Not called for a request refused before admission (an
    /// unknown model, an unsupported parameter, no permit in time).
    pub async fn generate_with_hooks<S, SFut, F, Fut>(
        &self,
        request: &GenerationRequest,
        on_sending: S,
        on_accepted: F,
    ) -> KalpaResult<GenerationOutput>
    where
        S: FnOnce() -> SFut + Send,
        SFut: Future<Output = KalpaResult<()>> + Send,
        F: FnOnce(AcceptedJob) -> Fut + Send,
        Fut: Future<Output = ()> + Send,
    {
        let stage = std::sync::Mutex::new(Stage::Waiting);
        let result = tokio::time::timeout(
            self.generation_timeout,
            self.generate_inner(request, &stage, on_sending, on_accepted),
        )
        .await;
        match result {
            Ok(result) => result,
            Err(_) => {
                let stage = std::mem::replace(
                    &mut *stage.lock().unwrap_or_else(|e| e.into_inner()),
                    Stage::Waiting,
                );
                Err(self.deadline_error(stage, "Generation deadline exceeded"))
            }
        }
    }

    /// A deadline that passed. While a submit was in flight, whether the
    /// provider took it is unknown; after acceptance, the job is the answer.
    fn deadline_error(&self, stage: Stage, what: &str) -> KalpaError {
        let timeout = KalpaError::ProviderError {
            status: 504,
            message: what.into(),
        };
        match stage {
            Stage::Waiting => timeout,
            Stage::Submitting {
                provider,
                provider_slug,
            } => KalpaError::submit_outcome_unknown(provider, provider_slug, timeout),
            Stage::Accepted(job) => KalpaError::AfterAcceptance {
                job: Box::new(job),
                cancel_requested: self.cancel_abandoned_jobs,
                source: Box::new(timeout),
            },
        }
    }

    /// Check a request as [`Self::generate`] would before sending it: the
    /// model resolves to a binding with a provider, and that provider takes
    /// its parameters. Takes no permit and sends nothing, so it can run when
    /// a job is created and fail it at once (an `UnsupportedParameter`, an
    /// unknown model) rather than when the job runs.
    pub fn validate(&self, request: &GenerationRequest) -> KalpaResult<()> {
        self.prepare(request).map(|_| ())
    }

    /// The binding, its provider, the request as the provider is sent it,
    /// and what the provider makes of its parameters.
    fn prepare(
        &self,
        request: &GenerationRequest,
    ) -> KalpaResult<(
        Binding,
        &Arc<dyn GenerationProvider>,
        GenerationRequest,
        AppliedParams,
    )> {
        let resolved = self.registry.resolve(&request.model)?;
        let bound = resolved.binding;
        let provider = self.providers.get(&bound.provider).ok_or_else(|| {
            KalpaError::Config(format!("No provider instance for '{}'", bound.provider))
        })?;
        // Pass the provider-specific slug down as the model id.
        let mut preq = request.clone();
        preq.model = ModelRef(bound.provider_slug.clone());
        let applied = provider.validate(&preq)?;
        Ok((bound, provider, preq, applied))
    }

    async fn generate_inner<S, SFut, F, Fut>(
        &self,
        request: &GenerationRequest,
        stage: &std::sync::Mutex<Stage>,
        on_sending: S,
        on_accepted: F,
    ) -> KalpaResult<GenerationOutput>
    where
        S: FnOnce() -> SFut + Send,
        SFut: Future<Output = KalpaResult<()>> + Send,
        F: FnOnce(AcceptedJob) -> Fut + Send,
        Fut: Future<Output = ()> + Send,
    {
        let set_stage = |next: Stage| *stage.lock().unwrap_or_else(|e| e.into_inner()) = next;
        // Refused before queueing for admission, not after.
        let (bound, provider, preq, applied) = self.prepare(request)?;
        let bound = &bound;

        let (parent, binding, permit, parent_permit) = self.admit(bound).await?;
        // Admitted: nothing has been sent yet (the stage is still Waiting).
        on_sending().await?;
        let start = Instant::now();

        let output = |response, provider_request_id| GenerationOutput {
            response,
            provider: bound.provider.clone(),
            provider_slug: bound.provider_slug.clone(),
            region: bound.region.clone(),
            provider_request_id,
            applied: applied.clone(),
        };
        let outcome = self
            .submit_with_retry(&parent, &binding, || {
                let (set_stage, preq) = (&set_stage, &preq);
                async move {
                    // While the request is out, the deadline cannot say it
                    // was not taken; once refused (429), it can again.
                    set_stage(Stage::Submitting {
                        provider: bound.provider.clone(),
                        provider_slug: bound.provider_slug.clone(),
                    });
                    let result = provider.submit(preq).await;
                    if result.is_err() {
                        set_stage(Stage::Waiting);
                    }
                    result
                }
            })
            .await
            .map_err(|error| on_submit_error(error, bound, &applied))?;

        match outcome {
            SubmitOutcome::Sync(response) => {
                parent.on_completed(&parent_permit, start.elapsed());
                binding.on_completed(&permit, start.elapsed());
                Ok(output(response, None))
            }
            SubmitOutcome::SyncWithId {
                response,
                provider_request_id,
            } => {
                parent.on_completed(&parent_permit, start.elapsed());
                binding.on_completed(&permit, start.elapsed());
                Ok(output(response, Some(provider_request_id)))
            }
            SubmitOutcome::Async(handle) => {
                // Accepted: a successful submit, which is what lets the
                // account limit grow back after back-pressure (its latency,
                // a submit's, is no sample of a generation's, so it is not
                // fed to the latency gradient). The account slot is then
                // free for other work while this job is polled; its binding
                // slot stays held.
                parent.on_accepted(&parent_permit);
                drop(parent_permit);
                let job = AcceptedJob {
                    provider: bound.provider.clone(),
                    provider_slug: bound.provider_slug.clone(),
                    region: bound.region.clone(),
                    handle,
                    // Only when the provider honours `n` (Sora, say, makes
                    // one whatever it says).
                    expected_outputs: applied.outputs.filter(|n| *n > 1),
                    applied: applied.clone(),
                };
                set_stage(Stage::Accepted(job.clone()));
                let mut cancellation = self.cancellation(provider, &job);
                // A hook that panics (say, before it persisted the job) must
                // not lose the job: it is the error, to persist or resume.
                let hooked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    on_accepted(job.clone())
                }));
                let finished = match hooked {
                    Ok(hook) => {
                        use futures_util::FutureExt;
                        std::panic::AssertUnwindSafe(hook).catch_unwind().await
                    }
                    Err(panic) => Err(panic),
                };
                if let Err(panic) = finished {
                    // Left running: nothing was abandoned, and the caller
                    // gets the job.
                    cancellation.handle = None;
                    let what = panic
                        .downcast_ref::<&str>()
                        .map(|s| s.to_string())
                        .or_else(|| panic.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "a non-string payload".into());
                    return Err(KalpaError::AfterAcceptance {
                        job: Box::new(job),
                        cancel_requested: false,
                        source: Box::new(KalpaError::Other(crate::http::scrub(&format!(
                            "the on_accepted hook panicked: {what}"
                        )))),
                    });
                }
                let response = self
                    .drive(provider, &job, &binding, &permit, start, &mut cancellation)
                    .await?;
                Ok(output(response, Some(job.handle.provider_request_id)))
            }
        }
    }

    /// The guard that cancels `job` if the dispatcher is dropped while it
    /// runs (deadline, caller gone), when set to.
    fn cancellation(
        &self,
        provider: &Arc<dyn GenerationProvider>,
        job: &AcceptedJob,
    ) -> CancelOnDrop {
        CancelOnDrop {
            provider: Arc::clone(provider),
            handle: self.cancel_abandoned_jobs.then(|| job.handle.clone()),
        }
    }

    /// Poll an accepted job to its end. Failed polls that may pass (5xx, a
    /// dropped connection, a timeout) are tried again with backoff, within
    /// [`Self::with_poll_failure_budget`]; rate-limited polls wait as long
    /// as the provider asks (the deadline bounds them). A provider-reported
    /// failure is its classified error; anything else is
    /// [`KalpaError::AfterAcceptance`], and the job is left running.
    async fn drive(
        &self,
        provider: &Arc<dyn GenerationProvider>,
        job: &AcceptedJob,
        binding: &Arc<AimdLimiter>,
        permit: &Permit,
        start: Instant,
        cancellation: &mut CancelOnDrop,
    ) -> KalpaResult<GenerationResponse> {
        let mut backoff = self.poll_interval;
        let mut failures = 0u32;
        loop {
            let wait = match provider.poll(&job.handle).await {
                Ok(PollStatus::InQueue { position }) => {
                    binding.observe_queue(position, start.elapsed());
                    (failures, backoff) = (0, self.poll_interval);
                    self.poll_interval
                }
                Ok(PollStatus::InProgress) => {
                    (failures, backoff) = (0, self.poll_interval);
                    self.poll_interval
                }
                Ok(PollStatus::Completed(mut response)) => {
                    cancellation.handle = None;
                    if response.model.is_empty() {
                        response.model = job.provider_slug.clone();
                    }
                    binding.on_completed(permit, start.elapsed());
                    return complete(job, response);
                }
                Ok(PollStatus::Failed(failure)) => {
                    cancellation.handle = None;
                    binding.on_failed(failure.kind == FailureKind::ResourceExhausted);
                    return Err(failure.into_error(&job.provider));
                }
                Err(error) if capacity_error(&error) => {
                    let wait = rate_limited_wait(error.retry_after(), backoff);
                    backoff = backoff.saturating_mul(2).min(MAX_POLL_BACKOFF);
                    wait
                }
                Err(error)
                    if transient_poll_error(&error) && failures < self.poll_failure_budget =>
                {
                    failures += 1;
                    tracing::warn!(
                        failures,
                        budget = self.poll_failure_budget,
                        "poll of an accepted job failed; trying again"
                    );
                    let wait = backoff;
                    backoff = backoff.saturating_mul(2).min(MAX_POLL_BACKOFF);
                    wait
                }
                Err(error) => {
                    // The job is running, or done, and billed: left as it
                    // is, for the caller to resume.
                    cancellation.handle = None;
                    return Err(KalpaError::AfterAcceptance {
                        job: Box::new(job.clone()),
                        cancel_requested: false,
                        source: Box::new(error),
                    });
                }
            };
            tokio::time::sleep(wait).await;
        }
    }

    /// Resume polling a job a provider accepted earlier (from
    /// [`Self::generate_with`]'s `on_accepted`, or a
    /// [`KalpaError::AfterAcceptance`]), without submitting anything. Takes
    /// the binding's permit, not the provider's, and runs within the
    /// generation deadline.
    pub async fn resume(&self, job: &AcceptedJob) -> KalpaResult<GenerationOutput> {
        let provider = self.providers.get(&job.provider).ok_or_else(|| {
            KalpaError::Config(format!("No provider instance for '{}'", job.provider))
        })?;
        let bound = Binding {
            provider: job.provider.clone(),
            provider_slug: job.provider_slug.clone(),
            region: job.region.clone(),
            async_only: true,
            priority: 0,
        };
        let run = async {
            let (_, binding) =
                self.limiters
                    .limiter_for(&job.provider, &job.provider_slug, job.region.as_deref());
            let permit = self.acquire(&binding, &bound, Instant::now()).await?;
            let mut cancellation = self.cancellation(provider, job);
            let response = self
                .drive(
                    provider,
                    job,
                    &binding,
                    &permit,
                    Instant::now(),
                    &mut cancellation,
                )
                .await?;
            Ok(GenerationOutput {
                response,
                provider: job.provider.clone(),
                provider_slug: job.provider_slug.clone(),
                region: job.region.clone(),
                provider_request_id: Some(job.handle.provider_request_id.clone()),
                applied: job.applied.clone(),
            })
        };
        tokio::time::timeout(self.generation_timeout, run)
            .await
            .unwrap_or_else(|_| {
                Err(self
                    .deadline_error(Stage::Accepted(job.clone()), "Generation deadline exceeded"))
            })
    }

    /// Ask the provider to stop an accepted job. An error says the provider
    /// refused, cannot cancel, or did not answer within 10 s; success means
    /// the provider took the request (a job already rendering may still
    /// finish, and be billed).
    pub async fn cancel(&self, job: &AcceptedJob) -> KalpaResult<()> {
        let provider = self.providers.get(&job.provider).ok_or_else(|| {
            KalpaError::Config(format!("No provider instance for '{}'", job.provider))
        })?;
        tokio::time::timeout(CANCEL_TIMEOUT, provider.cancel(&job.handle))
            .await
            .map_err(|_| KalpaError::ProviderError {
                status: 504,
                message: format!("{}: cancelling the job timed out", job.provider),
            })?
    }

    /// Text-to-speech, AIMD-gated like `generate` (synchronous provider).
    pub async fn synthesize(&self, request: &SpeechRequest) -> KalpaResult<GenerationResponse> {
        tokio::time::timeout(self.generation_timeout, self.synthesize_inner(request))
            .await
            .map_err(|_| KalpaError::ProviderError {
                status: 504,
                message: "Speech deadline exceeded".into(),
            })?
    }
    async fn synthesize_inner(&self, request: &SpeechRequest) -> KalpaResult<GenerationResponse> {
        let resolved = self.registry.resolve(&request.model)?;
        let provider = self.speech.get(&resolved.binding.provider).ok_or_else(|| {
            KalpaError::Config(format!(
                "No speech provider for '{}'",
                resolved.binding.provider
            ))
        })?;
        let mut req = request.clone();
        req.model = ModelRef(resolved.binding.provider_slug.clone());

        let (parent, binding, permit, parent_permit) = self.admit(&resolved.binding).await?;
        let start = Instant::now();
        let resp = self
            .submit_with_retry(&parent, &binding, || provider.synthesize(&req))
            .await?;
        parent.on_completed(&parent_permit, start.elapsed());
        binding.on_completed(&permit, start.elapsed());
        Ok(resp)
    }

    /// Speech-to-text transcription, AIMD-gated.
    pub async fn transcribe(
        &self,
        request: &TranscriptionRequest,
    ) -> KalpaResult<GenerationResponse> {
        tokio::time::timeout(self.generation_timeout, self.transcribe_inner(request))
            .await
            .map_err(|_| KalpaError::ProviderError {
                status: 504,
                message: "Transcription deadline exceeded".into(),
            })?
    }
    async fn transcribe_inner(
        &self,
        request: &TranscriptionRequest,
    ) -> KalpaResult<GenerationResponse> {
        let resolved = self.registry.resolve(&request.model)?;
        let provider = self
            .transcription
            .get(&resolved.binding.provider)
            .ok_or_else(|| {
                KalpaError::Config(format!(
                    "No transcription provider for '{}'",
                    resolved.binding.provider
                ))
            })?;
        let mut req = request.clone();
        req.model = ModelRef(resolved.binding.provider_slug.clone());

        let (parent, binding, permit, parent_permit) = self.admit(&resolved.binding).await?;
        let start = Instant::now();
        let resp = self
            .submit_with_retry(&parent, &binding, || provider.transcribe(&req))
            .await?;
        parent.on_completed(&parent_permit, start.elapsed());
        binding.on_completed(&permit, start.elapsed());
        Ok(resp)
    }
}

/// Where a generation is, for what a deadline means.
enum Stage {
    /// Not yet sent (admission, or backing off after a refusal).
    Waiting,
    /// The submit is in flight: the provider may be taking it.
    Submitting {
        provider: String,
        provider_slug: String,
    },
    /// The provider accepted this job.
    Accepted(AcceptedJob),
}

/// A submit's error, as the caller should read it: a post-acceptance error
/// with the binding filled in (the provider knows its slug, not the
/// dispatcher's key or region), and a failure after the request may have
/// been taken up (a broken connection once sent, an unreadable 2xx) as
/// [`KalpaError::SubmitOutcomeUnknown`].
fn on_submit_error(error: KalpaError, bound: &Binding, applied: &AppliedParams) -> KalpaError {
    match error {
        KalpaError::AfterAcceptance {
            mut job,
            cancel_requested,
            source,
        } => {
            job.provider = bound.provider.clone();
            job.provider_slug = bound.provider_slug.clone();
            job.region = bound.region.clone();
            job.applied = applied.clone();
            KalpaError::AfterAcceptance {
                job,
                cancel_requested,
                source,
            }
        }
        KalpaError::SubmitOutcomeUnknown { source, .. } => {
            KalpaError::submit_outcome_unknown(&bound.provider, &bound.provider_slug, *source)
        }
        error if error.may_have_been_accepted() => {
            KalpaError::submit_outcome_unknown(&bound.provider, &bound.provider_slug, error)
        }
        other => other,
    }
}

/// A finished job's result, held to what it was asked for: fewer outputs
/// than `expected_outputs` is [`KalpaError::Partial`] (none at all, a
/// failure).
fn complete(job: &AcceptedJob, response: GenerationResponse) -> KalpaResult<GenerationResponse> {
    let Some(requested) = job.expected_outputs else {
        return Ok(response);
    };
    let delivered = response
        .parts
        .iter()
        .filter(|p| !matches!(p, crate::generation::Part::Text { .. }))
        .count() as u32;
    if delivered >= requested {
        return Ok(response);
    }
    if delivered == 0 {
        return Err(KalpaError::ProviderError {
            status: 502,
            message: format!("{}: the job finished without output", job.provider),
        });
    }
    Err(KalpaError::Partial {
        response: Box::new(response),
        requested,
        delivered,
        reason: format!("{} returned {delivered} of {requested}", job.provider),
    })
}

/// How long a rate-limited poll waits: as long as the provider asks (not
/// capped; the generation deadline bounds it), and never less than the
/// current backoff.
fn rate_limited_wait(retry_after: Option<Duration>, backoff: Duration) -> Duration {
    retry_after.map_or(backoff, |after| after.max(backoff))
}

fn capacity_error(error: &KalpaError) -> bool {
    matches!(
        error,
        KalpaError::RateLimited(_)
            | KalpaError::ProviderError {
                status: 429 | 503,
                ..
            }
    ) || matches!(error, KalpaError::Http(error) if error.is_timeout())
}

/// A failed poll that may pass: reading a job's state is safe to repeat.
fn transient_poll_error(error: &KalpaError) -> bool {
    matches!(
        error,
        KalpaError::Http(_)
            | KalpaError::ProviderError {
                status: 408 | 500 | 502 | 503 | 504,
                ..
            }
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generation::Part;
    use crate::provider::JobHandle;
    use crate::ratelimit::{AimdConfig, LimiterRegistry};
    use async_trait::async_trait;
    use std::collections::HashMap as Map;

    struct MockFal;

    #[async_trait]
    impl GenerationProvider for MockFal {
        fn name(&self) -> &str {
            "fal"
        }
        async fn submit(&self, req: &GenerationRequest) -> KalpaResult<SubmitOutcome> {
            // Echo the provider slug back so the test can assert the rewrite.
            Ok(SubmitOutcome::Sync(GenerationResponse {
                model: req.model.0.clone(),
                parts: vec![Part::image_url("https://example/out.png")],
                usage: None,
            }))
        }
        async fn poll(&self, _h: &JobHandle) -> KalpaResult<PollStatus> {
            unreachable!()
        }
    }

    struct MockTts;

    #[async_trait]
    impl SpeechProvider for MockTts {
        fn name(&self) -> &str {
            "openai"
        }
        async fn synthesize(&self, req: &SpeechRequest) -> KalpaResult<GenerationResponse> {
            Ok(GenerationResponse {
                model: req.model.0.clone(),
                parts: vec![Part::Audio {
                    url: None,
                    b64_data: Some("AAAA".into()),
                    mime: Some("audio/mpeg".into()),
                }],
                usage: None,
            })
        }
    }

    #[tokio::test]
    async fn synthesize_routes_and_gates() {
        let mut speech: Map<String, Arc<dyn SpeechProvider>> = Map::new();
        speech.insert("openai".into(), Arc::new(MockTts));
        let d = Dispatcher::new(
            Registry::with_defaults(),
            Map::new(),
            Arc::new(LimiterRegistry::new(AimdConfig::default(), Map::new())),
        )
        .with_speech_providers(speech);

        let req = SpeechRequest {
            model: "tts-1".into(),
            input: "hello".into(),
            voice: None,
            format: None,
        };
        let resp = d.synthesize(&req).await.unwrap();
        assert_eq!(resp.model, "tts-1"); // rewritten to provider_slug
        assert!(matches!(resp.parts[0], Part::Audio { .. }));
    }

    #[tokio::test]
    async fn resolves_gates_and_runs() {
        let mut providers: HashMap<String, Arc<dyn GenerationProvider>> = HashMap::new();
        providers.insert("fal".into(), Arc::new(MockFal));
        let d = Dispatcher::new(
            Registry::with_defaults(),
            providers,
            Arc::new(LimiterRegistry::new(AimdConfig::default(), Map::new())),
        );

        let resp = d
            .generate(&GenerationRequest::prompt("flux-dev", "a cat"))
            .await
            .unwrap();
        // The dispatcher rewrote the logical slug to the binding's provider_slug.
        assert_eq!(resp.model, "fal-ai/flux/dev");
        assert_eq!(resp.image_urls(), vec!["https://example/out.png"]);
    }
    struct QueuedProvider {
        polled: std::sync::atomic::AtomicUsize,
        complete: bool,
        cancelled: tokio::sync::Notify,
    }
    #[async_trait]
    impl GenerationProvider for QueuedProvider {
        fn name(&self) -> &str {
            "fal"
        }
        async fn submit(&self, _: &GenerationRequest) -> KalpaResult<SubmitOutcome> {
            Ok(SubmitOutcome::Async(JobHandle {
                provider_request_id: "test".into(),
                poll_url: None,
                response_url: None,
            }))
        }
        async fn poll(&self, _: &JobHandle) -> KalpaResult<PollStatus> {
            if self
                .polled
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                == 0
            {
                return Err(KalpaError::RateLimited("poll only".into()));
            }
            if self.complete {
                Ok(PollStatus::Completed(GenerationResponse {
                    model: "fal-ai/flux/dev".into(),
                    parts: Vec::new(),
                    usage: None,
                }))
            } else {
                Ok(PollStatus::InProgress)
            }
        }
        async fn cancel(&self, _: &JobHandle) -> KalpaResult<()> {
            self.cancelled.notify_one();
            Ok(())
        }
    }
    fn queued_dispatcher(
        complete: bool,
    ) -> (Dispatcher, Arc<QueuedProvider>, Arc<LimiterRegistry>) {
        let provider = Arc::new(QueuedProvider {
            polled: Default::default(),
            complete,
            cancelled: Default::default(),
        });
        let mut providers: HashMap<String, Arc<dyn GenerationProvider>> = HashMap::new();
        providers.insert("fal".into(), provider.clone());
        let limiters = Arc::new(LimiterRegistry::new(AimdConfig::default(), HashMap::new()));
        (
            Dispatcher::new(Registry::with_defaults(), providers, limiters.clone())
                .with_poll_interval(Duration::from_millis(10)),
            provider,
            limiters,
        )
    }
    #[tokio::test]
    async fn poll_rate_limit_retries_without_decreasing_admission() {
        let (dispatcher, provider, limiters) = queued_dispatcher(true);
        dispatcher
            .generate(&GenerationRequest::prompt("flux-dev", "test"))
            .await
            .unwrap();
        let (parent, binding) = limiters.limiter_for("fal", "fal-ai/flux/dev", None);
        assert_eq!(parent.limit(), 4);
        assert_eq!(binding.limit(), 4);
        assert_eq!(binding.in_flight(), 0);
        assert_eq!(provider.polled.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert!(
            tokio::time::timeout(Duration::from_millis(10), provider.cancelled.notified())
                .await
                .is_err()
        );
    }
    #[tokio::test]
    async fn generation_deadline_cancels_job_and_releases_permits() {
        let (dispatcher, provider, limiters) = queued_dispatcher(false);
        let error = dispatcher
            .with_generation_timeout(Duration::from_millis(30))
            .generate(&GenerationRequest::prompt("flux-dev", "test"))
            .await
            .unwrap_err();
        // The job was accepted: the deadline is not a plain failure a caller
        // could answer by submitting again.
        let KalpaError::AfterAcceptance {
            job,
            cancel_requested,
            source,
        } = &error
        else {
            panic!("expected AfterAcceptance, got {error:?}")
        };
        assert_eq!(job.handle.provider_request_id, "test");
        assert_eq!(
            (job.provider.as_str(), job.provider_slug.as_str()),
            ("fal", "fal-ai/flux/dev")
        );
        assert!(*cancel_requested);
        assert!(matches!(
            **source,
            KalpaError::ProviderError { status: 504, .. }
        ));
        assert!(!error.is_safe_to_resubmit());
        assert_eq!(error.status(), Some(504));
        tokio::time::timeout(Duration::from_secs(1), provider.cancelled.notified())
            .await
            .unwrap();
        let (parent, binding) = limiters.limiter_for("fal", "fal-ai/flux/dev", None);
        assert_eq!(parent.in_flight(), 0);
        assert_eq!(binding.in_flight(), 0);
    }

    #[tokio::test]
    async fn caller_abort_cancels_job_and_releases_permits() {
        let (dispatcher, provider, limiters) = queued_dispatcher(false);
        let task = tokio::spawn(async move {
            dispatcher
                .generate(&GenerationRequest::prompt("flux-dev", "test"))
                .await
        });
        tokio::time::timeout(Duration::from_secs(1), async {
            while provider.polled.load(std::sync::atomic::Ordering::SeqCst) == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        tokio::time::timeout(Duration::from_secs(1), provider.cancelled.notified())
            .await
            .unwrap();
        let (parent, binding) = limiters.limiter_for("fal", "fal-ai/flux/dev", None);
        assert_eq!(parent.in_flight(), 0);
        assert_eq!(binding.in_flight(), 0);
    }
    struct FlakyFal {
        attempts: Arc<std::sync::atomic::AtomicU32>,
        fail_first: u32,
        err: fn() -> KalpaError,
    }

    #[async_trait]
    impl GenerationProvider for FlakyFal {
        fn name(&self) -> &str {
            "fal"
        }
        async fn submit(&self, req: &GenerationRequest) -> KalpaResult<SubmitOutcome> {
            let n = self
                .attempts
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if n < self.fail_first {
                return Err((self.err)());
            }
            Ok(SubmitOutcome::Sync(GenerationResponse {
                model: req.model.0.clone(),
                parts: vec![Part::image_url("https://example/out.png")],
                usage: None,
            }))
        }
        async fn poll(&self, _h: &JobHandle) -> KalpaResult<PollStatus> {
            unreachable!()
        }
    }

    fn dispatcher_for(provider: Arc<dyn GenerationProvider>) -> Dispatcher {
        let mut providers: HashMap<String, Arc<dyn GenerationProvider>> = HashMap::new();
        providers.insert("fal".into(), provider);
        Dispatcher::new(
            Registry::with_defaults(),
            providers,
            Arc::new(LimiterRegistry::new(AimdConfig::default(), Map::new())),
        )
        // Keep the test fast: the policy under test is *which* errors retry,
        // not how long the backoff is.
        .with_retry_config(RetryConfig {
            max_attempts: 3,
            initial_backoff: Duration::from_millis(1),
            max_backoff: Duration::from_millis(4),
            multiplier: 2.0,
        })
    }

    #[tokio::test]
    async fn rate_limited_submit_is_retried_until_it_succeeds() {
        let attempts = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let d = dispatcher_for(Arc::new(FlakyFal {
            attempts: attempts.clone(),
            fail_first: 2,
            err: || KalpaError::RateLimited("slow down".into()),
        }));

        let resp = d
            .generate(&GenerationRequest::prompt("flux-dev", "a cat"))
            .await
            .unwrap();
        assert_eq!(resp.image_urls(), vec!["https://example/out.png"]);
        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn retries_are_capped_by_max_attempts() {
        let attempts = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let d = dispatcher_for(Arc::new(FlakyFal {
            attempts: attempts.clone(),
            fail_first: u32::MAX,
            err: || KalpaError::RateLimited("slow down".into()),
        }));

        assert!(d
            .generate(&GenerationRequest::prompt("flux-dev", "a cat"))
            .await
            .is_err());
        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn server_errors_are_not_retried_at_the_submit_boundary() {
        // A 500 may arrive *after* the provider accepted the job. Retrying it
        // would submit a second billable generation and orphan the first, so
        // the submit path deliberately does not — even though `is_retryable`
        // classifies 500 as transient for read paths.
        let attempts = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let d = dispatcher_for(Arc::new(FlakyFal {
            attempts: attempts.clone(),
            fail_first: 1,
            err: || KalpaError::ProviderError {
                status: 500,
                message: "upstream boom".into(),
            },
        }));

        assert!(d
            .generate(&GenerationRequest::prompt("flux-dev", "a cat"))
            .await
            .is_err());
        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_429_delivered_as_provider_error_also_retries() {
        // Providers report rate limiting either way; only `RateLimited` used to
        // reach the AIMD signal.
        let attempts = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let d = dispatcher_for(Arc::new(FlakyFal {
            attempts: attempts.clone(),
            fail_first: 1,
            err: || KalpaError::ProviderError {
                status: 429,
                message: "quota".into(),
            },
        }));

        d.generate(&GenerationRequest::prompt("flux-dev", "a cat"))
            .await
            .unwrap();
        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn auth_errors_fail_immediately() {
        let attempts = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let d = dispatcher_for(Arc::new(FlakyFal {
            attempts: attempts.clone(),
            fail_first: 1,
            err: || KalpaError::Auth("bad key".into()),
        }));

        assert!(d
            .generate(&GenerationRequest::prompt("flux-dev", "a cat"))
            .await
            .is_err());
        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[async_trait]
    impl TranscriptionProvider for MockTts {
        fn name(&self) -> &str {
            "openai"
        }
        async fn transcribe(&self, _: &TranscriptionRequest) -> KalpaResult<GenerationResponse> {
            panic!("admission must time out first")
        }
    }
    #[tokio::test]
    async fn speech_and_transcription_deadlines_include_admission() {
        let limiters = Arc::new(LimiterRegistry::new(
            AimdConfig {
                initial: 1,
                min: 1,
                max: 1,
                ..Default::default()
            },
            Map::new(),
        ));
        let (parent, _) = limiters.limiter_for("openai", "tts-1", None);
        let _held = parent.acquire().await;
        let mut speech: Map<String, Arc<dyn SpeechProvider>> = Map::new();
        speech.insert("openai".into(), Arc::new(MockTts));
        let mut transcription: Map<String, Arc<dyn TranscriptionProvider>> = Map::new();
        transcription.insert("openai".into(), Arc::new(MockTts));
        let dispatcher = Dispatcher::new(Registry::with_defaults(), Map::new(), limiters.clone())
            .with_speech_providers(speech)
            .with_transcription_providers(transcription)
            .with_generation_timeout(Duration::from_millis(10));
        let speech = SpeechRequest {
            model: "tts-1".into(),
            input: "hello".into(),
            voice: None,
            format: None,
        };
        assert!(matches!(
            dispatcher.synthesize(&speech).await,
            Err(KalpaError::ProviderError { status: 504, .. })
        ));
        let transcription = TranscriptionRequest {
            model: "whisper-1".into(),
            audio_url: "https://example.com/test.wav".into(),
            language: None,
        };
        assert!(matches!(
            dispatcher.transcribe(&transcription).await,
            Err(KalpaError::ProviderError { status: 504, .. })
        ));
        for slug in ["tts-1", "whisper-1"] {
            assert_eq!(limiters.limiter_for("openai", slug, None).1.in_flight(), 0);
        }
    }

    // ── accepted jobs: classified failures, polling robustness, resume, cancel ──

    use crate::provider::{AcceptedJob, FailureKind, JobFailure};
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    /// An async provider whose polls follow a script (then stay in progress).
    #[derive(Default)]
    struct Scripted {
        script: std::sync::Mutex<std::collections::VecDeque<KalpaResult<PollStatus>>>,
        submits: AtomicUsize,
        polls: AtomicUsize,
        cancels: AtomicUsize,
        /// Whether it honours `n` (reports it as its outputs).
        honours_n: bool,
    }

    impl Scripted {
        fn new(script: Vec<KalpaResult<PollStatus>>) -> Arc<Self> {
            let s = Self::default();
            *s.script.lock().unwrap() = script.into();
            Arc::new(s)
        }
    }

    fn done() -> KalpaResult<PollStatus> {
        Ok(PollStatus::Completed(GenerationResponse {
            model: String::new(),
            parts: vec![Part::image_url("https://example/out.png")],
            usage: None,
        }))
    }

    fn failed(status: u16) -> KalpaResult<PollStatus> {
        Err(KalpaError::ProviderError {
            status,
            message: "poll failed".into(),
        })
    }

    #[async_trait]
    impl GenerationProvider for Scripted {
        fn name(&self) -> &str {
            "fal"
        }
        async fn submit(&self, _: &GenerationRequest) -> KalpaResult<SubmitOutcome> {
            self.submits.fetch_add(1, SeqCst);
            Ok(SubmitOutcome::Async(JobHandle {
                provider_request_id: "req-1".into(),
                poll_url: Some("https://queue.example/req-1/status".into()),
                response_url: None,
            }))
        }
        async fn poll(&self, _: &JobHandle) -> KalpaResult<PollStatus> {
            self.polls.fetch_add(1, SeqCst);
            self.script
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(Ok(PollStatus::InProgress))
        }
        async fn cancel(&self, _: &JobHandle) -> KalpaResult<()> {
            self.cancels.fetch_add(1, SeqCst);
            Ok(())
        }
        fn validate(&self, req: &GenerationRequest) -> KalpaResult<AppliedParams> {
            Ok(AppliedParams {
                outputs: self
                    .honours_n
                    .then(|| crate::params::count(req.params.as_ref(), 10))
                    .transpose()?,
                ..Default::default()
            })
        }
    }

    fn scripted(provider: Arc<Scripted>) -> Dispatcher {
        let mut providers: HashMap<String, Arc<dyn GenerationProvider>> = HashMap::new();
        providers.insert("fal".into(), provider);
        Dispatcher::new(
            Registry::with_defaults(),
            providers,
            Arc::new(LimiterRegistry::new(AimdConfig::default(), Map::new())),
        )
        .with_poll_interval(Duration::from_millis(10))
    }

    /// How many cancels reached the provider, once those that were spawned
    /// (when a job is dropped) have run: waits up to a second for
    /// `expected`, then lets any stray one run, with no fixed sleep.
    async fn cancels_settle(provider: &Scripted, expected: usize) -> usize {
        let _ = tokio::time::timeout(Duration::from_secs(1), async {
            while provider.cancels.load(SeqCst) < expected {
                tokio::task::yield_now().await;
            }
        })
        .await;
        for _ in 0..32 {
            tokio::task::yield_now().await;
        }
        provider.cancels.load(SeqCst)
    }

    #[tokio::test]
    async fn transient_poll_failures_are_retried_without_resubmitting() {
        let provider = Scripted::new(vec![failed(500), failed(502), failed(504), done()]);
        let output = scripted(provider.clone())
            .generate_with(&GenerationRequest::prompt("flux-dev", "a cat"), |_| async {
            })
            .await
            .unwrap();
        assert_eq!(
            output.response.image_urls(),
            vec!["https://example/out.png"]
        );
        assert_eq!(output.provider_request_id.as_deref(), Some("req-1"));
        assert_eq!(output.response.model, "fal-ai/flux/dev");
        assert_eq!(provider.submits.load(SeqCst), 1);
        assert_eq!(provider.polls.load(SeqCst), 4);
        assert_eq!(cancels_settle(&provider, 0).await, 0);
    }

    /// A job the dispatcher gave up polling is running and billed: it is
    /// handed back, never cancelled, whatever `cancel_abandoned_jobs` says.
    #[tokio::test]
    async fn a_poll_budget_spent_is_after_acceptance_never_a_resubmit() {
        for cancel in [true, false] {
            let provider = Scripted::new(vec![failed(500), failed(500), failed(500)]);
            let error = scripted(provider.clone())
                .with_poll_failure_budget(2)
                .with_cancel_abandoned_jobs(cancel)
                .generate(&GenerationRequest::prompt("flux-dev", "a cat"))
                .await
                .unwrap_err();
            let KalpaError::AfterAcceptance {
                job,
                cancel_requested,
                source,
            } = &error
            else {
                panic!("expected AfterAcceptance, got {error:?}")
            };
            assert_eq!(job.handle.provider_request_id, "req-1");
            assert!(!*cancel_requested);
            assert!(matches!(
                **source,
                KalpaError::ProviderError { status: 500, .. }
            ));
            assert!(!error.is_safe_to_resubmit());
            assert!(!crate::retry::is_retryable(&error));
            assert!(error.to_string().contains("do not resubmit"), "{error}");
            assert_eq!(provider.submits.load(SeqCst), 1);
            assert_eq!(provider.polls.load(SeqCst), 3);
            assert_eq!(cancels_settle(&provider, 0).await, 0, "cancel={cancel}");
        }
    }

    #[tokio::test]
    async fn a_poll_refused_outright_is_after_acceptance_at_once() {
        let provider = Scripted::new(vec![failed(404)]);
        let error = scripted(provider.clone())
            .generate(&GenerationRequest::prompt("flux-dev", "a cat"))
            .await
            .unwrap_err();
        assert!(error.accepted_job().is_some(), "{error:?}");
        assert_eq!(provider.polls.load(SeqCst), 1);
    }

    #[tokio::test]
    async fn provider_failures_keep_their_kind_and_message() {
        let failure = |kind, message: &str| Ok(PollStatus::Failed(JobFailure::new(kind, message)));
        let run = |script| async move {
            let provider = Scripted::new(vec![script]);
            let error = scripted(provider.clone())
                .generate(&GenerationRequest::prompt("flux-dev", "a cat"))
                .await
                .unwrap_err();
            // A finished failure is final: nothing to cancel, safe to resubmit.
            assert_eq!(cancels_settle(&provider, 0).await, 0);
            assert!(error.is_safe_to_resubmit());
            error
        };
        let policy = run(failure(
            FailureKind::ContentPolicy,
            "the video was withheld: violence",
        ))
        .await;
        assert!(
            matches!(&policy, KalpaError::ContentPolicy(m) if m == "fal: the video was withheld: violence"),
            "{policy:?}"
        );
        assert!(!crate::retry::is_retryable(&policy));
        let invalid = run(failure(
            FailureKind::InvalidArgument,
            "durationSeconds must be 4, 6 or 8",
        ))
        .await;
        assert!(
            matches!(&invalid, KalpaError::ProviderError { status: 400, message } if message.contains("durationSeconds")),
            "{invalid:?}"
        );
        let mut exhausted = JobFailure::new(FailureKind::ResourceExhausted, "quota");
        exhausted.retry_after = Some(Duration::from_secs(7));
        let limited = run(Ok(PollStatus::Failed(exhausted))).await;
        assert_eq!(limited.retry_after(), Some(Duration::from_secs(7)));
        let down = run(failure(FailureKind::Unavailable, "try later")).await;
        assert!(matches!(
            down,
            KalpaError::ProviderError { status: 503, .. }
        ));
        // A legacy string failure is still understood.
        let legacy = run(Ok(PollStatus::Failed("boom".into()))).await;
        assert!(matches!(
            legacy,
            KalpaError::ProviderError { status: 502, .. }
        ));
    }

    #[tokio::test]
    async fn the_job_is_handed_over_before_polling_and_resumes_without_a_submit() {
        let provider = Scripted::new(vec![failed(404)]);
        let dispatcher = scripted(provider.clone()).with_cancel_abandoned_jobs(false);
        let seen = std::sync::Mutex::new(None);
        let error = dispatcher
            .generate_with(&GenerationRequest::prompt("flux-dev", "a cat"), |job| {
                // Called before the first poll, and awaited.
                assert_eq!(provider.polls.load(SeqCst), 0);
                let seen = &seen;
                async move {
                    tokio::task::yield_now().await;
                    *seen.lock().unwrap() = Some(job);
                }
            })
            .await
            .unwrap_err();
        let job = seen.lock().unwrap().clone().unwrap();
        assert_eq!(error.accepted_job(), Some(&job));
        // It survives being stored and read back.
        let stored = serde_json::to_string(&job).unwrap();
        let job: AcceptedJob = serde_json::from_str(&stored).unwrap();

        provider.script.lock().unwrap().push_back(done());
        let output = dispatcher.resume(&job).await.unwrap();
        assert_eq!(
            output.response.image_urls(),
            vec!["https://example/out.png"]
        );
        assert_eq!(output.provider_request_id.as_deref(), Some("req-1"));
        assert_eq!(provider.submits.load(SeqCst), 1);

        dispatcher.cancel(&job).await.unwrap();
        assert_eq!(provider.cancels.load(SeqCst), 1);
    }

    #[tokio::test]
    async fn a_resume_past_the_deadline_is_still_the_job() {
        let provider = Scripted::new(vec![]);
        let dispatcher = scripted(provider.clone())
            .with_cancel_abandoned_jobs(false)
            .with_generation_timeout(Duration::from_millis(40));
        let job = AcceptedJob {
            provider: "fal".into(),
            provider_slug: "fal-ai/flux/dev".into(),
            region: None,
            handle: JobHandle {
                provider_request_id: "req-9".into(),
                poll_url: None,
                response_url: None,
            },
            expected_outputs: None,
            applied: Default::default(),
        };
        let error = dispatcher.resume(&job).await.unwrap_err();
        assert_eq!(error.accepted_job(), Some(&job));
        assert_eq!(provider.submits.load(SeqCst), 0);
        assert_eq!(cancels_settle(&provider, 0).await, 0);
    }

    /// The deadline passing while the hook persists the job cancels it (the
    /// guard is armed before the hook runs), and the error is the job.
    #[tokio::test]
    async fn a_deadline_during_the_hook_cancels_the_job_it_was_given() {
        let provider = Scripted::new(vec![]);
        let error = scripted(provider.clone())
            .with_generation_timeout(Duration::from_millis(30))
            .generate_with(&GenerationRequest::prompt("flux-dev", "a cat"), |_| {
                std::future::pending::<()>()
            })
            .await
            .unwrap_err();
        assert_eq!(
            error
                .accepted_job()
                .map(|j| j.handle.provider_request_id.as_str()),
            Some("req-1")
        );
        assert_eq!(provider.polls.load(SeqCst), 0);
        assert_eq!(cancels_settle(&provider, 1).await, 1);
    }

    /// A provider whose submit never answers.
    struct Hanging;

    #[async_trait]
    impl GenerationProvider for Hanging {
        fn name(&self) -> &str {
            "fal"
        }
        async fn submit(&self, _: &GenerationRequest) -> KalpaResult<SubmitOutcome> {
            std::future::pending().await
        }
        async fn poll(&self, _: &JobHandle) -> KalpaResult<PollStatus> {
            unreachable!()
        }
    }

    #[tokio::test]
    async fn a_deadline_while_submitting_is_an_unknown_outcome_not_safe_to_resubmit() {
        let error = dispatcher_for(Arc::new(Hanging))
            .with_generation_timeout(Duration::from_millis(30))
            .generate(&GenerationRequest::prompt("flux-dev", "a cat"))
            .await
            .unwrap_err();
        assert!(
            matches!(&error, KalpaError::SubmitOutcomeUnknown { provider, provider_slug, source }
                if provider == "fal" && provider_slug == "fal-ai/flux/dev"
                    && matches!(**source, KalpaError::ProviderError { status: 504, .. })),
            "{error:?}"
        );
        assert!(!error.is_safe_to_resubmit());
        assert!(error.accepted_job().is_none());
        assert_eq!(error.status(), Some(504));
    }

    #[tokio::test]
    async fn an_unreadable_submit_reply_is_an_unknown_outcome() {
        let attempts = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let d = dispatcher_for(Arc::new(FlakyFal {
            attempts: attempts.clone(),
            fail_first: 1,
            err: || KalpaError::ProviderError {
                status: 502,
                message: format!("{}: expected value", crate::http::UNREADABLE_RESPONSE),
            },
        }));
        let error = d
            .generate(&GenerationRequest::prompt("flux-dev", "a cat"))
            .await
            .unwrap_err();
        assert!(
            matches!(&error, KalpaError::SubmitOutcomeUnknown { provider_slug, .. } if provider_slug == "fal-ai/flux/dev"),
            "{error:?}"
        );
        assert!(!error.is_safe_to_resubmit());
        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    /// Submits refused with 429 first, then accepted (async).
    struct BurstThenAsync {
        refusals: std::sync::atomic::AtomicU32,
    }

    #[async_trait]
    impl GenerationProvider for BurstThenAsync {
        fn name(&self) -> &str {
            "fal"
        }
        async fn submit(&self, _: &GenerationRequest) -> KalpaResult<SubmitOutcome> {
            if self
                .refusals
                .fetch_update(SeqCst, SeqCst, |n| n.checked_sub(1))
                .is_ok()
            {
                return Err(KalpaError::RateLimited("burst".into()));
            }
            Ok(SubmitOutcome::Async(JobHandle {
                provider_request_id: "req".into(),
                poll_url: None,
                response_url: None,
            }))
        }
        async fn poll(&self, _: &JobHandle) -> KalpaResult<PollStatus> {
            done()
        }
    }

    /// Async acceptances are successes for the account limit: after a 429
    /// burst halves it, accepted jobs at the ceiling grow it back.
    #[tokio::test]
    async fn the_provider_limit_recovers_after_a_burst_through_async_jobs() {
        // The latency gradient is on (the default): acceptances must not
        // feed it.
        let limiters = Arc::new(LimiterRegistry::new(AimdConfig::default(), Map::new()));
        let mut providers: HashMap<String, Arc<dyn GenerationProvider>> = HashMap::new();
        providers.insert(
            "fal".into(),
            Arc::new(BurstThenAsync {
                refusals: std::sync::atomic::AtomicU32::new(1),
            }),
        );
        let d = Dispatcher::new(Registry::with_defaults(), providers, limiters.clone())
            .with_poll_interval(Duration::from_millis(1))
            .with_retry_config(RetryConfig {
                max_attempts: 3,
                initial_backoff: Duration::from_millis(1),
                max_backoff: Duration::from_millis(4),
                multiplier: 2.0,
            });
        let (parent, _) = limiters.limiter_for("fal", "fal-ai/flux/dev", None);
        assert_eq!(parent.limit(), 4);
        let request = GenerationRequest::prompt("flux-dev", "a cat");
        d.generate(&request).await.unwrap();
        assert_eq!(parent.limit(), 2, "the 429 halved it");
        // Run jobs with the account full but one slot, so each is acquired
        // at the ceiling: each accepted one adds one back.
        for want in [3, 4] {
            let mut held = Vec::new();
            while parent.in_flight() + 1 < parent.limit() {
                held.push(parent.acquire().await);
            }
            d.generate(&request).await.unwrap();
            assert_eq!(parent.limit(), want);
        }
    }

    #[tokio::test]
    async fn an_async_job_with_fewer_outputs_than_asked_is_partial() {
        let mut honours = Scripted {
            honours_n: true,
            ..Default::default()
        };
        honours.script = std::sync::Mutex::new(vec![done()].into());
        let mut request = GenerationRequest::prompt("flux-dev", "a cat");
        request.params = Some(serde_json::json!({"n": "3"}));
        let error = scripted(Arc::new(honours))
            .generate(&request)
            .await
            .unwrap_err();
        assert!(
            matches!(&error, KalpaError::Partial { requested: 3, delivered: 1, response, .. } if response.parts.len() == 1),
            "{error:?}"
        );
        assert!(!error.is_safe_to_resubmit());
        // A provider that makes one whatever `n` says (Sora) is not held to it.
        let output = scripted(Scripted::new(vec![done()]))
            .generate_with(&request, |_| async {})
            .await
            .unwrap();
        assert_eq!(output.response.parts.len(), 1);
        assert_eq!(output.applied.outputs, None);
    }

    /// A hook that panics (before it persisted the job, say) does not lose
    /// the job: it is the error, and it is left running.
    #[tokio::test]
    async fn a_panicking_hook_hands_back_the_job() {
        for cancel in [true, false] {
            let provider = Scripted::new(vec![]);
            let error = scripted(provider.clone())
                .with_cancel_abandoned_jobs(cancel)
                .generate_with(&GenerationRequest::prompt("flux-dev", "a cat"), |_| async {
                    panic!("the database is down")
                })
                .await
                .unwrap_err();
            assert!(
                matches!(&error, KalpaError::AfterAcceptance { job, cancel_requested: false, .. }
                    if job.handle.provider_request_id == "req-1"),
                "{error:?}"
            );
            assert!(!error.is_safe_to_resubmit());
            // The panic's message is kept.
            assert!(
                error.to_string().contains("the database is down"),
                "{error}"
            );
            assert_eq!(provider.polls.load(SeqCst), 0);
            assert_eq!(cancels_settle(&provider, 0).await, 0, "cancel={cancel}");
        }
        // A formatted (String) payload too.
        let error = scripted(Scripted::new(vec![]))
            .generate_with(&GenerationRequest::prompt("flux-dev", "a cat"), |_| async {
                panic!("row {} is locked", 7)
            })
            .await
            .unwrap_err();
        assert!(error.to_string().contains("row 7 is locked"), "{error}");
        // Panicking while building the future is caught too.
        let error = scripted(Scripted::new(vec![]))
            .generate_with(
                &GenerationRequest::prompt("flux-dev", "a cat"),
                |_| -> std::future::Ready<()> { panic!("before the future") },
            )
            .await
            .unwrap_err();
        assert!(error.accepted_job().is_some(), "{error:?}");
    }

    #[tokio::test]
    async fn validate_checks_a_request_without_a_permit_or_a_request() {
        // Refused: the parameter error, nothing taken or sent.
        let limiters = Arc::new(LimiterRegistry::new(AimdConfig::default(), Map::new()));
        let mut providers: HashMap<String, Arc<dyn GenerationProvider>> = HashMap::new();
        providers.insert("fal".into(), Arc::new(Refusing));
        let d = Dispatcher::new(Registry::with_defaults(), providers, limiters.clone());
        let error = d
            .validate(&GenerationRequest::prompt("flux-dev", "a cat"))
            .unwrap_err();
        assert!(
            matches!(error, KalpaError::UnsupportedParameter { .. }),
            "{error:?}"
        );
        let (parent, binding) = limiters.limiter_for("fal", "fal-ai/flux/dev", None);
        assert_eq!((parent.in_flight(), binding.in_flight()), (0, 0));
        // Accepted: Ok, still nothing submitted.
        let provider = Scripted::new(vec![]);
        let d = scripted(provider.clone());
        d.validate(&GenerationRequest::prompt("flux-dev", "a cat"))
            .unwrap();
        assert_eq!(provider.submits.load(SeqCst), 0);
        // A model that does not resolve is refused as generate would.
        assert!(d
            .validate(&GenerationRequest::prompt("no-such-model", "a cat"))
            .is_err());
    }

    #[test]
    fn a_rate_limited_poll_waits_as_long_as_the_provider_asks() {
        let backoff = Duration::from_millis(10);
        assert_eq!(
            rate_limited_wait(Some(Duration::from_secs(90)), backoff),
            Duration::from_secs(90)
        );
        assert_eq!(rate_limited_wait(None, backoff), backoff);
        assert_eq!(
            rate_limited_wait(Some(Duration::from_millis(1)), backoff),
            backoff
        );
    }

    struct Refusing;

    #[async_trait]
    impl GenerationProvider for Refusing {
        fn name(&self) -> &str {
            "fal"
        }
        async fn submit(&self, _: &GenerationRequest) -> KalpaResult<SubmitOutcome> {
            unreachable!("validated first")
        }
        async fn poll(&self, _: &JobHandle) -> KalpaResult<PollStatus> {
            unreachable!()
        }
        fn validate(&self, _: &GenerationRequest) -> KalpaResult<AppliedParams> {
            Err(KalpaError::unsupported("n", "too many", &[]))
        }
    }

    #[tokio::test]
    async fn parameters_are_refused_before_admission() {
        let limiters = Arc::new(LimiterRegistry::new(
            AimdConfig {
                initial: 1,
                min: 1,
                max: 1,
                ..Default::default()
            },
            Map::new(),
        ));
        let (parent, _) = limiters.limiter_for("fal", "fal-ai/flux/dev", None);
        let _held = parent.acquire().await;
        let mut providers: HashMap<String, Arc<dyn GenerationProvider>> = HashMap::new();
        providers.insert("fal".into(), Arc::new(Refusing));
        // The account is full: a request that waited for admission would
        // hang here; a refused one comes back at once.
        let error = tokio::time::timeout(
            Duration::from_secs(1),
            Dispatcher::new(Registry::with_defaults(), providers, limiters)
                .generate(&GenerationRequest::prompt("flux-dev", "a cat")),
        )
        .await
        .expect("refused without waiting")
        .unwrap_err();
        assert!(matches!(error, KalpaError::UnsupportedParameter { .. }));
    }

    /// One provider, two bindings: a long async video and a sync image.
    struct Mixed {
        release: tokio::sync::Notify,
    }

    #[async_trait]
    impl GenerationProvider for Mixed {
        fn name(&self) -> &str {
            "fal"
        }
        async fn submit(&self, req: &GenerationRequest) -> KalpaResult<SubmitOutcome> {
            if req.model.0.contains("video") {
                return Ok(SubmitOutcome::Async(JobHandle {
                    provider_request_id: "video".into(),
                    poll_url: None,
                    response_url: None,
                }));
            }
            Ok(SubmitOutcome::Sync(GenerationResponse {
                model: req.model.0.clone(),
                parts: vec![Part::image_url("https://example/img.png")],
                usage: None,
            }))
        }
        async fn poll(&self, _: &JobHandle) -> KalpaResult<PollStatus> {
            self.release.notified().await;
            done()
        }
    }

    fn mixed_registry() -> Registry {
        use crate::generation::Modality;
        use crate::registry::{Binding, ModelInfo};
        let model = |slug: &str, provider_slug: &str| ModelInfo {
            slug: slug.into(),
            display_name: slug.into(),
            supported_gen_types: vec![],
            input_modalities: vec![Modality::Text],
            output_modalities: vec![Modality::Image],
            bindings: vec![Binding {
                provider: "fal".into(),
                provider_slug: provider_slug.into(),
                region: None,
                async_only: false,
                priority: 0,
            }],
        };
        Registry::new(vec![
            model("video", "fal-ai/video-model"),
            model("image", "fal-ai/image-model"),
        ])
    }

    #[tokio::test]
    async fn a_polled_job_gives_the_provider_permit_back() {
        // The provider's account allows one call at a time.
        let one = AimdConfig {
            initial: 1,
            min: 1,
            max: 1,
            ..Default::default()
        };
        let limiters = Arc::new(LimiterRegistry::new(one, Map::new()));
        let provider = Arc::new(Mixed {
            release: tokio::sync::Notify::new(),
        });
        let mut providers: HashMap<String, Arc<dyn GenerationProvider>> = HashMap::new();
        providers.insert("fal".into(), provider.clone());
        let dispatcher = Arc::new(
            Dispatcher::new(mixed_registry(), providers, limiters.clone())
                .with_poll_interval(Duration::from_millis(10))
                .with_acquire_timeout(Duration::from_secs(2)),
        );
        let video = tokio::spawn({
            let dispatcher = dispatcher.clone();
            async move {
                dispatcher
                    .generate(&GenerationRequest::prompt("video", "waves"))
                    .await
            }
        });
        // Wait until the video is being polled.
        let (parent, video_binding) = limiters.limiter_for("fal", "fal-ai/video-model", None);
        tokio::time::timeout(Duration::from_secs(1), async {
            while video_binding.in_flight() == 0 || parent.in_flight() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the video holds its binding, not the provider");
        // An image on the same provider runs while the video polls.
        let image = tokio::time::timeout(
            Duration::from_secs(1),
            dispatcher.generate(&GenerationRequest::prompt("image", "a cat")),
        )
        .await
        .expect("the image was not starved")
        .unwrap();
        assert_eq!(image.image_urls(), vec!["https://example/img.png"]);
        assert_eq!(video_binding.in_flight(), 1);
        provider.release.notify_one();
        video.await.unwrap().unwrap();
        assert_eq!(video_binding.in_flight(), 0);
    }

    #[tokio::test]
    async fn admission_gives_up_after_the_acquire_timeout() {
        let limiters = Arc::new(LimiterRegistry::new(
            AimdConfig {
                initial: 1,
                min: 1,
                max: 1,
                ..Default::default()
            },
            Map::new(),
        ));
        let (parent, _) = limiters.limiter_for("fal", "fal-ai/flux/dev", None);
        let held = parent.acquire().await;
        let provider = Scripted::new(vec![done()]);
        let mut providers: HashMap<String, Arc<dyn GenerationProvider>> = HashMap::new();
        providers.insert("fal".into(), provider.clone());
        let dispatcher = Dispatcher::new(Registry::with_defaults(), providers, limiters.clone())
            .with_acquire_timeout(Duration::from_millis(30));
        let started = Instant::now();
        let error = dispatcher
            .generate(&GenerationRequest::prompt("flux-dev", "a cat"))
            .await
            .unwrap_err();
        assert!(
            matches!(&error, KalpaError::AdmissionTimeout { provider, provider_slug, waited }
                if provider == "fal" && provider_slug == "fal-ai/flux/dev" && *waited >= Duration::from_millis(30)),
            "{error:?}"
        );
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(error.is_safe_to_resubmit());
        assert_eq!(provider.submits.load(SeqCst), 0);
        // Nothing is left held.
        assert_eq!(
            limiters
                .limiter_for("fal", "fal-ai/flux/dev", None)
                .1
                .in_flight(),
            0
        );
        drop(held);
        dispatcher
            .generate(&GenerationRequest::prompt("flux-dev", "a cat"))
            .await
            .unwrap();
    }
}

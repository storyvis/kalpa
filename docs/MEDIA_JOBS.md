# Accepted jobs, errors and media parameters

Media generation is slow and billed per output. Two mistakes cost money: a
job the provider already accepted being *submitted again* because its result
was lost, and a request parameter being quietly dropped or changed so the
caller pays for something it did not ask for. This page describes how kalpa
prevents both, and what a caller does with each outcome.

## Errors

| Error | Means | Safe to resubmit? |
|---|---|---|
| `ContentPolicy(message)` | The provider's safety system refused the prompt or withheld the output. Displays as `content_policy: …`; `status()` is 400. | Yes, but it will be refused again. |
| `UnsupportedParameter { param, reason, supported }` | A parameter this binding cannot honour as given (a ratio it does not make, too many images, an input it does not take). Nothing was sent. | Not to this binding; another may take it. |
| `SubmitOutcomeUnknown { provider, provider_slug, source }` | The submit may have been taken up, but kalpa cannot tell: the deadline passed while it was in flight, the connection broke after it was sent, the provider answered 2xx with a body that could not be read, Vertex answered 200 with an operation name that cannot be used, or an Omni call (minutes long) answered 500, 502 or 504 (see below). There is no job to resume. | **No, not blindly.** Check the provider's console or logs, or accept the risk of a second billed run. |
| `AfterAcceptance { job, cancel_requested, source }` | The provider **accepted** the job (it ran or is running, and may be billed), but the result was not delivered: polling failed past its budget, the deadline passed while polling, or the finished output could not be fetched. `job` is everything needed to resume or cancel it. | **No.** Resume or cancel `job`. |
| `Partial { response, requested, delivered, reason }` | Only some outputs of a multi-output request were made (e.g. 2 of 4 images). `response` carries the ones that were made, and billed. | **No** for the whole request; ask only for what is missing. |
| `AdmissionTimeout { provider, provider_slug, waited }` | No admission permit became free within `with_acquire_timeout`. Nothing was sent. | Yes, preferably on another binding. |

`KalpaError::is_safe_to_resubmit()` answers "could sending this again start a
second copy of work that may already have run?", not "would it succeed". It
is false for `AfterAcceptance`, `Partial` and `SubmitOutcomeUnknown`, and for
an `Http` transport error other than a failure to connect or to build the
request (once a request was sent, the provider may have it).
`KalpaError::accepted_job()` returns the job of an `AfterAcceptance`.
`KalpaError::status()` gives the HTTP status the error reads as (the
source's status for `AfterAcceptance` and `SubmitOutcomeUnknown`).

A Vertex access token that cannot be minted means nothing was sent. The
OAuth server refusing the credentials (400 `invalid_grant`, 401, 403) is
`Auth`; the token server being down, slow, unreachable or rate limited is
`ProviderError { status: 503 }`, which may pass and is safe to fail over.

**A 5xx from an Omni call.** A Gemini or Vertex Omni video is one
synchronous Interactions call that runs for minutes: a 500, 502 or 504 may
come while the video is being made or after (a gateway timing out on a
generation that goes on), so it is `SubmitOutcomeUnknown`. A 503
(overloaded) or 429 is a refusal before anything ran, and stays a plain
error that is safe to resubmit. Every other submit is a short call (a
Gemini image or text call, Nano Banana or Imagen on Vertex, a Veo
`predictLongRunning` or fal enqueue): a 5xx there is an ordinary failure
(a failed request is not billed, and a Veo operation or fal queue entry
exists only on success), safe to fail over; only a broken connection once
sent, or an unreadable 2xx, is unknown. A provider that reports a job as
failed in its reply (an Omni interaction that ended without a video) is a
known outcome, not an unknown one.

The dispatcher retries only explicit 429 rejections at the submit boundary
(see `retry::is_rate_limit_rejection`): those say the request was not taken.

The `Display` text of these errors is for logs: resource paths
(`projects/…`, `gs://…`) and key-like words are scrubbed from provider
messages and from transport errors (whose text can carry the request URL),
and `AfterAcceptance` shows only the last segment of the job's id. The full
id is in `job`.

### Provider-reported job failures

`PollStatus::Failed` carries a `JobFailure { kind, message, retry_after }`.
For Google errors the canonical `status` name (`"RESOURCE_EXHAUSTED"`) is
read first, then the numeric `code`; a `code` of 100 or more is an HTTP
status. `google.rpc.RetryInfo.retryDelay` in `details` becomes
`retry_after`.

| `FailureKind` | From | Error |
|---|---|---|
| `ContentPolicy` | Veo `raiMediaFilteredReasons`; a message that says a safety system refused (usage guidelines, Responsible AI, blocked for safety, safety filter, content policy, prohibited content); a fal or OpenAI moderation refusal. Mentioning safety (`safety_settings is invalid`) is not one. | `ContentPolicy` |
| `InvalidArgument` | code 3, 9, 11; HTTP 400/422; a fal failure whose message says the caller's input was invalid ("validation error", "invalid input", "is not a valid", "must be one of", "field required", …; not a bare "invalid", which a worker error such as "invalid CUDA state" also says) | `ProviderError { status: 400 }` |
| `Unauthenticated` | code 16, HTTP 401 | `Auth` |
| `PermissionDenied` | code 7, HTTP 403 | `ProviderError { status: 403 }` |
| `NotFound` | code 5, HTTP 404 | `ProviderError { status: 404 }` |
| `Unimplemented` | code 12, HTTP 501 | `ProviderError { status: 501 }` |
| `ResourceExhausted` | code 8, HTTP 429 | `RateLimited` (with `retry_after`) |
| `Unavailable` | code 14, HTTP 503 | `ProviderError { status: 503 }` |
| `DeadlineExceeded` | code 4, HTTP 408/504 | `ProviderError { status: 504 }` |
| `Internal` | code 13, HTTP 500 | `ProviderError { status: 500 }` |
| `Cancelled` | code 1 | `ProviderError { status: 409 }` |
| `Unknown` | anything else, including a fal `FAILED` status that does not say why | `ProviderError { status: 502 }` |

FAILED_PRECONDITION (9) is often about the binding rather than the request
(a model not served in a location, a project not set up): it reads as a 400
for this binding, and another binding may take the same request.

A failed job is over, so these errors are safe to resubmit (the binding
limiter is decreased only for `ResourceExhausted`).

## Resume and cancel

```rust
use kalpa_core::{AcceptedJob, Dispatcher, KalpaError};

// 1. Get the job the moment the provider accepts it, before any polling.
let output = dispatcher
    .generate_with(&request, |job: AcceptedJob| async move {
        // Persist it (it is Serialize + Deserialize), e.g. on the generation row.
        store(serde_json::to_string(&job).unwrap()).await;
    })
    .await;

match output {
    Ok(out) => {
        // out.response, out.provider, out.provider_slug, out.region,
        // out.provider_request_id (operation name / interaction id / fal request id)
    }
    Err(KalpaError::AfterAcceptance { job, .. }) => {
        // 2. Later (another process, after a restart): poll again, submit nothing.
        let out = dispatcher.resume(&job).await?;
        // 3. Or stop it.
        dispatcher.cancel(&job).await?;
    }
    Err(e @ KalpaError::SubmitOutcomeUnknown { .. }) => {
        // Maybe running, maybe not, and no handle: do not resubmit blindly.
    }
    Err(other) => { /* not accepted: see the table above */ }
}
```

- `on_accepted` is an async hook (`FnOnce(AcceptedJob) -> impl Future<Output
  = ()>`), awaited before the first poll, so it can write to a database. It
  is called only for async providers (Veo, fal, Sora). Its time counts
  toward the generation deadline. The job's cancellation is armed before the
  hook runs: if the deadline passes or the caller drops the call while the
  hook runs, the job is cancelled (when cancelling is on) and the error is
  `AfterAcceptance`, never an orphaned job. A hook that panics (before it
  persisted the job, say) is caught: the job is left running, whatever the
  cancel setting, and returned as `AfterAcceptance` with `cancel_requested:
  false`, so it can still be persisted from the error. The panic's message
  is kept in the error's source.
- A provider that answers in one call reports its id in
  `GenerationOutput::provider_request_id` (a Gemini interaction id); a
  delivery failure after such a call is still `AfterAcceptance` with a job.
- `AcceptedJob::expected_outputs` is how many outputs the provider said it
  will make for the request (`AppliedParams::outputs`), when above 1. It is
  set only for providers that honour `n` (fal `num_images`; Imagen and
  Gemini images answer in one call). A provider that makes one output
  whatever `n` says (Sora) reports nothing, so its job is not held to `n`.
  A finished job with fewer outputs than expected is `Partial`, from
  `generate` and from `resume`. Jobs stored before the field existed read
  as `None`.
- `GenerationOutput::applied` (`AppliedParams { aspect_ratio, resolution,
  outputs }`) is what the provider was sent: the ratio and resolution a
  `size` hint became. It is empty for providers that do not report it.
- `AcceptedJob::applied` carries the same, so the hook can persist what
  was sent, and `resume` reports the stored job's `applied` in its output.
  It is left out of the JSON when empty, and jobs stored before it existed
  read with it empty.
- `resume` takes the binding's permit (not the provider's) and runs within
  the generation deadline; past it, the error is again `AfterAcceptance`.
- `cancel` is best effort: a job already rendering may still finish and be
  billed. It returns the provider's refusal as an error rather than
  pretending. `GenerationProvider::cancel` defaults to an error saying
  cancelling is not supported.
- `Dispatcher::with_cancel_abandoned_jobs(bool)` (default `true`) decides
  whether a job is cancelled at the provider when the dispatcher stops
  waiting for it because **the generation deadline passed or the caller
  dropped the call**. A job whose polls kept failing is never cancelled: it
  is running and billed, so it is returned as `AfterAcceptance` with
  `cancel_requested: false`, to resume later. Turn cancelling off when jobs
  are persisted and resumed.

| Provider | Handle | Resume | Cancel |
|---|---|---|---|
| Vertex Veo | operation name | `:fetchPredictOperation`, in the location the operation names | `POST v1/{operation}:cancel` on the operation's location host (the generic long-running-operations cancel; Vertex does not document it for Veo, so its answer is passed on) |
| Vertex Omni | interaction id (audit only) | not supported (error) | not supported (error) |
| Gemini Omni | interaction id, and the file URI when its download failed | the file again, else `GET /interactions/{id}` (which carries the video inline) | `POST /interactions/{id}/cancel` |
| fal | request id + status/result URLs | status URL, then result URL | `PUT …/requests/{id}/cancel` |
| OpenAI Sora | video id | `GET /videos/{id}` | `DELETE /videos/{id}` |

An Omni interaction that ended (`completed`, `incomplete`, `failed`,
`cancelled`) without a video is a failure; the job is over. One still
running when its reply came back is `AfterAcceptance` on the Gemini API, and
`SubmitOutcomeUnknown` on Vertex, which offers no way back to it.

A fal job whose result fetch is refused with 400/422 failed (invalid input
or a content check). Any other refusal of the result (401, 403, 404, a 5xx)
is a finished, billed job whose result was not delivered: an
`AfterAcceptance` to fetch again.

### Polling

A failed poll that may pass (a 5xx, 408, a dropped connection, a timeout) is
retried with backoff from the poll interval up to 30 s, up to
`with_poll_failure_budget` failures in a row (default 8). A rate-limited poll
(429/503) does not count: it waits as long as the provider's `Retry-After`
asks (not capped; the generation deadline bounds it), and at least the
current backoff. Anything else, or the budget spent, is `AfterAcceptance`,
and the job is left running.

## Admission

The limiter is two-level: a per-binding limiter under a per-provider parent.
A synchronous call holds both permits until it returns. An async job's
acceptance counts as a success for the provider limiter
(`AimdLimiter::on_accepted`: additive increase, so the account limit grows
back after a 429 burst, but no latency sample, since a submit's fraction of
a second says nothing about how long generations take and would make the
next synchronous image look like a latency spike). It then gives the
provider permit back and holds only its binding permit while it is polled,
so a long video does not hold the account's capacity away from image calls.
Its completion latency is fed only to its own binding's limiter.

So the provider limit bounds submits in flight. Once accepted, the async
jobs in flight are bounded by the sum of the per-binding limits, not by the
provider ceiling.

Parameters are checked (`GenerationProvider::validate`) before admission: a
request a binding would refuse does not wait for a permit first.

`Dispatcher::validate(&request) -> KalpaResult<()>` runs the same check on
its own: it resolves the model to its binding exactly as `generate` does
and asks the provider, taking no permit and sending nothing. Call it when a
job is created (to run later on an executor) to refuse an unsupported
`aspect_ratio`, a far-off `size` or an unknown model at once, instead of
queueing a job that is bound to fail.

`Dispatcher::with_acquire_timeout(d)` bounds the admission wait (both
permits together); `AimdLimiter::acquire_timeout(d)` is the same for one
limiter.

## Media parameters

`GenerationRequest::params` are read by their OpenAI names (`size`, `n`,
`seconds`), snake or camel case for the rest (`aspect_ratio`/`aspectRatio`,
`image_size`/`imageSize`, `negative_prompt`/`negativePrompt`), and
OpenRouter's `image_config.{aspect_ratio,image_size}`. `n` may be a number
or a numeric string (`"2"`).

Two kinds of shape are told apart:

- **An explicit `aspect_ratio` (`W:H`, decimals allowed) or `resolution` is
  a requirement.** It maps to a provider value only when it *is* that value
  (a ratio to within 2%: `1.78:1` is 16:9). Anything else is
  `UnsupportedParameter` naming the parameter and listing what is
  supported. `allow_nearest_aspect_ratio: true` lets an explicit ratio
  become the nearest supported one; it affects the ratio only.
- **An OpenAI-style `size` (`WxH`) alone is a hint**, since OpenAI's sizes
  are a short fixed list made for its own models. It becomes the nearest
  ratio the model makes and, for Veo and Omni, the resolution at or above
  its short side (the largest when larger still). It is a hint, not a
  guess: a size more than about 16% (0.15 in log ratio) from every
  supported ratio, or as near one as another, is refused as
  `UnsupportedParameter { param: "size" }` with the supported ratios. So
  Sora's 1792x1024 is 16:9 (1.6% off) and gpt-image's 1536x1024 is 4:3 on
  Imagen, which has no 3:2 (12% off), but a square size on Veo or Omni
  (exactly between 16:9 and 9:16) and 1000x700 there (22% from 16:9) are
  refused: send an `aspect_ratio`. What a size became is reported in
  `GenerationOutput::applied` and logged at `info` level. A size that is
  not `WxH` (or `auto`, meaning "not specified") is refused.

When both an `aspect_ratio` and a `size` are given they must be the same
shape (to within 2%), or the request is refused with `param: "size"`: which
one was meant is not guessed. This holds for every provider; fal images
then send both.

| | Ratios | Resolution / size | Count (`n`) | Length (`seconds`) | Input |
|---|---|---|---|---|---|
| Gemini image ("Nano Banana", Gemini API and Vertex) | 1:1 1:4 4:1 1:8 8:1 2:3 3:2 3:4 4:3 4:5 5:4 9:16 16:9 21:9 | `image_size` as given; else 2K / 4K from a size over 1536 / 2048 px | 1–10, one call each (Vertex: 4 at a time), returned in request order; some failing is `Partial`, counting images | — | text, images, audio, video inline |
| Imagen (Vertex `:predict`) | 1:1 3:4 4:3 9:16 16:9 | Imagen 4: `image_size` 1K or 2K, else 2K from a size over 1536 px. Imagen 3: 1K only, never sent an output size | 1–4 (`sampleCount`); fewer back is `Partial` | — | text only: reference images are refused |
| Veo (Vertex) | 16:9 9:16 | 720p 1080p 4k by name, or the first at or above the short side of `size` | 1 | passed as asked (Vertex validates per model) | text, one image; `negative_prompt` |
| Omni (Gemini API and Vertex) | 16:9 9:16 | 360p 720p 1080p 4k by name, or the first at or above the short side of `size`; 720p by default | 1 | 3–15, 10 by default | text, images; video, audio and `negative_prompt` are refused |
| fal image | `aspect_ratio` sent as given, plus the matching `image_size` preset when there is one | `size` → `{width,height}` or a preset name; with an `aspect_ratio` it must agree, and both are sent | `num_images` (fal validates per model); fewer back is `Partial` | — | every image: `image_urls` for multi-image models (nano-banana, seedream, flux-2, qwen-image-edit-plus, …/multi), else one `image_url` (more refused) |
| fal video | `aspect_ratio` as given, else the nearest of 16:9 9:16 1:1 4:3 3:4 21:9 to `size` | `resolution` only when given (many fal video models take none) | 1 | `seconds` or `duration` → `duration` | text, one image (selects the image-to-video endpoint) |

On the Gemini API slot, `veo-*` and `imagen-*` models are refused with a 404
naming the reason: both were shut down there (use `gemini-omni-*` or a
Gemini image model, or the Vertex binding).

## Upgrading

Every behaviour change in this release, for code that matches on kalpa types
or depends on what used to happen.

Types and signatures:

- `PollStatus::Failed(String)` is `PollStatus::Failed(JobFailure)`. A
  provider that built it from a message writes `PollStatus::Failed(message.into())`
  (an `Unknown` failure), or better a classified `JobFailure::new(kind, message)`.
- `SubmitOutcome::SyncWithId { response, provider_request_id }` is new.
- `KalpaError` has six new variants: `ContentPolicy`, `UnsupportedParameter`,
  `SubmitOutcomeUnknown`, `AfterAcceptance`, `Partial`, `AdmissionTimeout`.
  An exhaustive `match` needs arms for them.
- `FailureKind` has four new variants: `Unauthenticated`, `PermissionDenied`,
  `NotFound`, `Unimplemented`; and `from_google_status`, `from_http_status`.
- `AcceptedJob` has two new fields, `expected_outputs: Option<u32>` and
  `applied: AppliedParams` (both serde default and skipped when empty, so
  stored jobs still read and new ones only grow when there is something to
  say). Struct literals need them (`applied: Default::default()`).
- `AppliedParams::is_empty()` is new.
- `Dispatcher::generate_with`'s hook is async and takes the job by value:
  `FnOnce(AcceptedJob) -> Fut + Send`, `Fut: Future<Output = ()> + Send`.
  A synchronous hook becomes `|job| async move { … }`.
- `GenerationOutput` (new) has `applied: AppliedParams`; `AppliedParams {
  aspect_ratio: Option<String>, resolution: Option<String>, outputs:
  Option<u32> }` is new.
- `GenerationProvider::validate(&self, &GenerationRequest) ->
  KalpaResult<AppliedParams>` is new, defaulting to
  `Ok(AppliedParams::default())`. The dispatcher calls it before admission.
- `Dispatcher::validate(&self, &GenerationRequest) -> KalpaResult<()>` is
  new: the same check with no permit and nothing sent.
- `AimdLimiter::on_accepted(&self, &Permit)` is new (additive increase with
  no latency sample).
- `GenerationProvider::cancel`'s default returns an error (was `Ok(())`).

Errors:

- Gemini and Vertex safety refusals are `ContentPolicy`, not `ProviderError
  { status: 400, message: "content_policy: …" }` (the display text still
  starts with `content_policy:`). A message that only mentions safety is no
  longer one.
- Google codes 5, 7, 12 and 16 (and their status names) are 404, 403, 501
  and `Auth` (were 502). The `status` name is preferred to the `code`, and
  a `code` of 100 or more is read as an HTTP status.
- After acceptance: a deadline passed while polling, or a poll that kept
  failing, is `AfterAcceptance` (was a 504 / the raw poll error); a
  provider-reported failure is its classified error (was `ProviderError {
  status: 500, message: "Provider generation failed" }`).
- A deadline while a submit is in flight, an `Http` error after the request
  was sent, an unreadable 2xx submit reply, and an unusable Veo operation
  name are `SubmitOutcomeUnknown` (were a 504, the `Http` error, a 502, a
  `Config` error). `is_safe_to_resubmit` is false for them.
- A 500, 502 or 504 from a Gemini or Vertex Omni call is
  `SubmitOutcomeUnknown` (was a `ProviderError` that was safe to resubmit).
  A 503 or 429 is unchanged, and so is a 5xx from every other (short)
  submit.
- An `Http` error from a request that could not be built is safe to
  resubmit.
- A Vertex token that cannot be minted: the OAuth server refusing the
  credentials (400/401/403) is `Auth`, as before; the token server failing
  (5xx, 408, 429, a transport error) is `ProviderError { status: 503 }`
  (was `Auth` for a 5xx, the `Http` error for a transport failure).
- A panicking `on_accepted` hook is `AfterAcceptance` with
  `cancel_requested: false`, its message in the source (the panic used to
  propagate).
- A multi-image request that partly fails is `Err(Partial)` (was `Ok` with
  fewer images), and so is an async job with fewer outputs than the
  provider said it would make (only providers that honour `n`); `n` above a
  provider's maximum is refused (was clamped).
- An Omni interaction that completed without a video is a 502 failure (was
  `AfterAcceptance`).
- A fal `FAILED` status that does not say why, or says so in a worker's
  terms ("invalid CUDA state"), is `Unknown` / 502 (was a 400); only input
  validation wording is a 400. A fal result fetch refused with 401/403/404
  is `AfterAcceptance` (was a terminal failure).
- `AfterAcceptance`'s display shows the last segment of the job id, and
  provider messages and transport errors are scrubbed of `projects/…` and
  `gs://…` paths.

Behaviour:

- A spent poll budget no longer cancels the job, whatever
  `with_cancel_abandoned_jobs` says: `cancel_requested` is false. Only the
  deadline or a dropped caller cancels.
- A rate-limited poll waits as long as the provider's `Retry-After` (was
  capped at 30 s).
- An async acceptance raises the provider limit (it used to stay down
  after a 429 burst), without feeding the submit's latency to the latency
  gradient.
- Gemini image calls for `n > 1` return images in request order (was
  completion order); `Partial::delivered` counts images (was calls).
- Vertex polls and cancels a Veo operation in the location its name gives
  (was the provider's configured video location).
- Parameter refusals come before admission (were after waiting for a
  permit).

Parameters (each was a refusal in the first version of this change, and a
silent snap before it):

- A `size` alone is a hint: Sora's 1792x1024 and 1024x1792 become 16:9 and
  9:16 at 1080p on Veo and Omni; gpt-image's 1536x1024 and 1024x1536 become
  4:3 and 3:4 on Imagen. A size more than about 16% from every supported
  ratio, or tied between two, is refused (`param: "size"`): a square size
  on Veo or Omni (main snapped it to 16:9), 1000x700 on Veo or Omni.
  What a size became is in `GenerationOutput::applied`.
- fal video derives no resolution from `size` (a model that takes none
  refused it); its ratio is the nearest common video ratio.
- Imagen: a size over 2048 px asks for 2K rather than being refused; Imagen
  3 is never sent `sampleImageSize`, and an explicit `image_size` other
  than 1K is refused for it.
- `n` may be a numeric string.
- fal images send `aspect_ratio` alongside `size` (it used to be dropped).
- An `aspect_ratio` with a `size` of another shape is refused (`param:
  "size"`) on every provider (Veo, Omni, Gemini image and Imagen used to
  take the ratio and ignore the size's shape).
- An explicit `aspect_ratio` or `resolution` a provider does not make is
  still refused; `allow_nearest_aspect_ratio` now relaxes the ratio only.
- Imagen still refuses reference images and `n > 4`: it cannot take them,
  and dropping them would bill for something not asked for.

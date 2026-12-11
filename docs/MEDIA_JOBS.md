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
| `AfterAcceptance { job, cancel_requested, source }` | The provider **accepted** the job (it ran or is running, and may be billed), but the result was not delivered: polling failed past its budget, the deadline passed while polling, or the finished output could not be fetched. `job` is everything needed to resume or cancel it. | **No.** Resume or cancel `job`. |
| `Partial { response, requested, delivered, reason }` | Only some outputs of a multi-output request were made (e.g. 2 of 4 images). `response` carries the ones that were made, and billed. | **No** for the whole request; ask only for what is missing. |
| `AdmissionTimeout { provider, provider_slug, waited }` | No admission permit became free within `with_acquire_timeout`. Nothing was sent. | Yes, preferably on another binding. |

`KalpaError::is_safe_to_resubmit()` is false exactly for `AfterAcceptance` and
`Partial`. It answers "could sending this again start a second copy of work
that already ran?", not "would it succeed". `KalpaError::accepted_job()`
returns the job of an `AfterAcceptance`. `KalpaError::status()` gives the
HTTP status the error reads as (the source's status for `AfterAcceptance`).

A transport error *during* a submit is still ambiguous: the request may have
arrived. The dispatcher retries only explicit 429 rejections at the submit
boundary (see `retry::is_rate_limit_rejection`).

### Provider-reported job failures

`PollStatus::Failed` carries a `JobFailure { kind, message, retry_after }`.
Google's canonical codes are read where the provider gives them:

| `FailureKind` | From | Error |
|---|---|---|
| `ContentPolicy` | Veo `raiMediaFilteredReasons`, a message about safety or usage guidelines, a fal/OpenAI moderation refusal | `ContentPolicy` |
| `InvalidArgument` | code 3 (and 9, 11), fal 400/422 | `ProviderError { status: 400 }` |
| `ResourceExhausted` | code 8 | `RateLimited` (with `retry_after`) |
| `Unavailable` | code 14 | `ProviderError { status: 503 }` |
| `DeadlineExceeded` | code 4 | `ProviderError { status: 504 }` |
| `Internal` | code 13 | `ProviderError { status: 500 }` |
| `Cancelled` | code 1 | `ProviderError { status: 409 }` |
| `Unknown` | anything else | `ProviderError { status: 502 }` |

Messages are scrubbed: key-like words and resource paths
(`projects/…`, `gs://…`) are replaced. A failed job is over, so these errors
are safe to resubmit (the binding limiter is decreased only for
`ResourceExhausted`).

## Resume and cancel

```rust
use kalpa_core::{AcceptedJob, Dispatcher, KalpaError};

// 1. Get the job the moment the provider accepts it, before any polling.
let output = dispatcher
    .generate_with(&request, |job: &AcceptedJob| {
        // Persist it (it is Serialize + Deserialize), e.g. on the generation row.
        store(serde_json::to_string(job).unwrap());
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
    Err(other) => { /* not accepted: see the table above */ }
}
```

- `on_accepted` is called only for async providers (Veo, fal, Sora). A
  provider that answers in one call reports its id in
  `GenerationOutput::provider_request_id` (a Gemini interaction id); a
  delivery failure after such a call is still `AfterAcceptance` with a job.
- `resume` takes the binding's permit (not the provider's) and runs within
  the generation deadline; past it, the error is again `AfterAcceptance`.
- `cancel` is best effort: a job already rendering may still finish and be
  billed. It returns the provider's refusal as an error rather than
  pretending. `GenerationProvider::cancel` now defaults to an error saying
  cancelling is not supported (it used to be a silent no-op).
- `Dispatcher::with_cancel_abandoned_jobs(bool)` (default `true`) decides
  whether a job the dispatcher stops waiting for (deadline, poll budget
  spent, caller dropped) is cancelled at the provider. Turn it off when jobs
  are persisted and resumed. `AfterAcceptance::cancel_requested` says which
  happened.

| Provider | Handle | Resume | Cancel |
|---|---|---|---|
| Vertex Veo | operation name | `:fetchPredictOperation` | `POST v1/{operation}:cancel` (the generic long-running-operations cancel; Vertex does not document it for Veo, so its answer is passed on) |
| Vertex Omni | interaction id (audit only) | not supported (error) | not supported (error) |
| Gemini Omni | interaction id, and the file URI when its download failed | the file again, else `GET /interactions/{id}` (which carries the video inline) | `POST /interactions/{id}/cancel` |
| fal | request id + status/result URLs | status URL, then result URL | `PUT …/requests/{id}/cancel` |
| OpenAI Sora | video id | `GET /videos/{id}` | `DELETE /videos/{id}` |

### Polling

A failed poll that may pass (a 5xx, 408, a dropped connection, a timeout) is
retried with backoff from the poll interval up to 30 s, up to
`with_poll_failure_budget` failures in a row (default 8). A rate-limited poll
(429/503) waits as asked and does not count. Anything else, or the budget
spent, is `AfterAcceptance`.

## Admission

The limiter is two-level: a per-binding limiter under a per-provider parent.
A synchronous call holds both permits until it returns. An async job gives
the provider permit back as soon as the provider accepts it, and holds only
its binding permit while it is polled, so a long video does not hold the
account's capacity away from image calls. Its completion latency is fed only
to its own binding's limiter.

`Dispatcher::with_acquire_timeout(d)` bounds the admission wait (both
permits together); `AimdLimiter::acquire_timeout(d)` is the same for one
limiter.

## Media parameters

`GenerationRequest::params` are read by their OpenAI names (`size`, `n`,
`seconds`), snake or camel case for the rest (`aspect_ratio`/`aspectRatio`,
`image_size`/`imageSize`, `negative_prompt`/`negativePrompt`), and
OpenRouter's `image_config.{aspect_ratio,image_size}`.

A `size` (`WxH`) or `aspect_ratio` (`W:H`, decimals allowed) maps to a
provider ratio only when it *is* that ratio, to within 2% (`1792x1024` is
16:9). Anything else is `UnsupportedParameter` naming the parameter and
listing what is supported, unless the request sets
`allow_nearest_aspect_ratio: true`, which takes the nearest. `size: "auto"`
means "not specified". Every provider honours or refuses; none drops.

| | Ratios | Resolution / size | Count (`n`) | Length (`seconds`) | Input |
|---|---|---|---|---|---|
| Gemini image ("Nano Banana", Gemini API and Vertex) | 1:1 1:4 4:1 1:8 8:1 2:3 3:2 3:4 4:3 4:5 5:4 9:16 16:9 21:9 | `image_size` as given; else 2K / 4K from a size over 1536 / 2048 px | 1–10, one call each (Vertex: 4 at a time); some failing is `Partial` | — | text, images, audio, video inline |
| Imagen (Vertex `:predict`) | 1:1 3:4 4:3 9:16 16:9 | `image_size` 1K or 2K; else 2K from a size over 1536 px, refused over 2048 | 1–4 (`sampleCount`); fewer back is `Partial` | — | text only: reference images are refused |
| Veo (Vertex) | 16:9 9:16 | 720p 1080p 4k, by name or exact short side | 1 | passed as asked (Vertex validates per model) | text, one image; `negative_prompt` |
| Omni (Gemini API and Vertex) | 16:9 9:16 | 360p 720p 1080p 4k, by name or exact short side; 720p by default | 1 | 3–15, 10 by default | text, images; video, audio and `negative_prompt` are refused |
| fal image | `aspect_ratio` sent as given, plus the matching `image_size` preset when there is one | `size` → `{width,height}` or a preset name | `num_images` (fal validates per model) | — | every image: `image_urls` for multi-image models (nano-banana, seedream, flux-2, qwen-image-edit-plus, …/multi), else one `image_url` (more refused) |
| fal video | `aspect_ratio` as given, or the ratio of `size` (16:9 9:16 1:1 4:3 3:4 21:9) | `resolution` as given, or the exact short side of `size` | 1 | `seconds` or `duration` → `duration` | text, one image (selects the image-to-video endpoint) |

On the Gemini API slot, `veo-*` and `imagen-*` models are refused with a 404
naming the reason: both were shut down there (use `gemini-omni-*` or a
Gemini image model, or the Vertex binding). They used to be sent to the
Interactions API and `generateContent`.

## Upgrading

Breaking changes for code that matches on kalpa types:

- `PollStatus::Failed(String)` is `PollStatus::Failed(JobFailure)`. A
  provider that built it from a message writes `PollStatus::Failed(message.into())`
  (an `Unknown` failure), or better a classified `JobFailure::new(kind, message)`.
- `SubmitOutcome::SyncWithId { response, provider_request_id }` is new.
- `KalpaError` has five new variants (above). Gemini and Vertex safety
  refusals are now `ContentPolicy`, not `ProviderError { status: 400,
  message: "content_policy: …" }` (the display text still starts with
  `content_policy:`).
- The dispatcher's errors after acceptance changed: a deadline passed while
  polling, or a poll that kept failing, is `AfterAcceptance` (was a 504 /
  the raw poll error); a provider-reported failure is its classified error
  (was `ProviderError { status: 500, message: "Provider generation failed" }`).
- A multi-image request that partly fails is `Err(Partial)` (was `Ok` with
  fewer images); `n` above a provider's maximum is refused (was clamped).
- Requests that were silently snapped or dropped are now refused: see the
  parameter table.
- `GenerationProvider::cancel`'s default returns an error (was `Ok(())`).

//! Google Gemini (Generative Language API) provider — direct API-key access.
//!
//! Distinct from [`super::vertex`] (which uses OAuth + a GCP project), though
//! both speak the same `generateContent` and share this module's request and
//! response mapping.
//!
//! - `{model}:generateContent` returns the model's interleaved
//!   `candidates[].content.parts[]` as our uniform [`Part`] envelope — so an
//!   image model ("Nano Banana") yields text and image parts in one
//!   synchronous response.
//! - Video is an Omni model (`gemini-omni-…`) through the Interactions API
//!   (`/interactions`): one call, the video delivered by reference and
//!   fetched with the key. Veo is no longer served by the Gemini API; its
//!   mapping lives here for Vertex, which still runs it as an operation.

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::error::{KalpaError, KalpaResult};
use crate::generation::{GenerationRequest, GenerationResponse, Modality, Part};
use crate::http::check_response;
use crate::params::{self, param, str_param};
use crate::provider::{
    AcceptedJob, AppliedParams, FailureKind, GenerationProvider, JobFailure, JobHandle, PollStatus,
    SubmitOutcome,
};
use crate::types::Usage;

const BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// The most images one request may ask for (one call each, run together).
pub(crate) const MAX_IMAGES: u32 = 10;

/// Direct Gemini API provider.
#[derive(Clone)]
pub struct GeminiProvider {
    api_key: String,
    http: reqwest::Client,
    base_url: String,
}

// ── wire types (subset of the generateContent schema) ──

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct GenerateContentResponse {
    #[serde(default)]
    candidates: Vec<Candidate>,
    usage_metadata: Option<UsageMetadata>,
    prompt_feedback: Option<PromptFeedback>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Candidate {
    content: Option<GContent>,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct GContent {
    #[serde(default)]
    parts: Vec<GPart>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GPart {
    text: Option<String>,
    /// The model's reasoning, not its answer.
    #[serde(default)]
    thought: bool,
    inline_data: Option<InlineData>,
    file_data: Option<FileData>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct InlineData {
    mime_type: Option<String>,
    data: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FileData {
    mime_type: Option<String>,
    file_uri: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct UsageMetadata {
    #[serde(default)]
    prompt_token_count: u32,
    #[serde(default)]
    candidates_token_count: u32,
    /// Billed as output, and not part of `candidatesTokenCount`.
    #[serde(default)]
    thoughts_token_count: u32,
    #[serde(default)]
    total_token_count: u32,
    /// The output by modality: an image's own tokens are `IMAGE`.
    #[serde(default)]
    candidates_tokens_details: Vec<ModalityTokens>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ModalityTokens {
    modality: Option<String>,
    #[serde(default)]
    token_count: u32,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PromptFeedback {
    block_reason: Option<String>,
}

// ── request and response mapping, shared with Vertex ──

fn bad_request(message: impl Into<String>) -> KalpaError {
    KalpaError::ProviderError {
        status: 400,
        message: message.into(),
    }
}

/// `data:image/png;base64,AAAA` as (mime, base64).
fn data_url(url: &str) -> Option<(&str, &str)> {
    let (meta, data) = url.strip_prefix("data:")?.split_once(',')?;
    Some((meta.strip_suffix(";base64")?, data))
}

/// Our input parts as `generateContent` parts. Media is sent inline: a
/// `fileData` URI must be one Google already holds, so any other URL is
/// refused rather than dropped.
fn input_parts(parts: &[Part]) -> KalpaResult<Vec<Value>> {
    let inline = |mime: &str, data: &str| json!({"inlineData": {"mimeType": mime, "data": data}});
    let media = |url: Option<&str>, b64: Option<&str>, mime: Option<&str>, default: &str| {
        if let Some(data) = b64 {
            return Ok(inline(mime.unwrap_or(default), data));
        }
        match url.and_then(data_url) {
            Some((mime, data)) => Ok(inline(mime, data)),
            None => Err(bad_request(
                "gemini takes input media inline (base64 or a data: URL), not by URL",
            )),
        }
    };
    parts
        .iter()
        .filter_map(|part| match part {
            Part::Text { text } => Some(Ok(json!({"text": text}))),
            Part::Image {
                url,
                b64_data,
                mime,
            } => Some(media(
                url.as_deref(),
                b64_data.as_deref(),
                mime.as_deref(),
                "image/png",
            )),
            Part::Audio {
                url,
                b64_data,
                mime,
            } => Some(media(
                url.as_deref(),
                b64_data.as_deref(),
                mime.as_deref(),
                "audio/wav",
            )),
            Part::Video { url, mime } => Some(media(Some(url), None, mime.as_deref(), "video/mp4")),
            Part::Embedding { .. } => None,
        })
        .collect()
}

/// The `generateContent` body for a request. `params` are read by their
/// OpenAI names: `size` (`"1536x1024"`: its aspect ratio, and a 2K or 4K
/// output when it asks for one), `aspect_ratio`, `image_size` (also from
/// `image_config`), `temperature`, `seed`, `max_output_tokens`. A size or
/// ratio the model does not make is refused (see [`crate::params`]).
pub(crate) fn generate_content_body(request: &GenerationRequest) -> KalpaResult<Value> {
    let params = request.params.as_ref();
    params::plain_images_only(request, request.model.split().1)?;
    let mut config = serde_json::Map::new();
    if let Some(modalities) = &request.response_modalities {
        let names: Vec<&str> = modalities
            .iter()
            .map(|m| match m {
                Modality::Image => "IMAGE",
                Modality::Audio => "AUDIO",
                _ => "TEXT",
            })
            .collect();
        config.insert("responseModalities".into(), json!(names));
    }

    let mut image = serde_json::Map::new();
    let size = params::size(params)?;
    if let Some(ratio) = params::aspect_ratio(params, params::GEMINI_IMAGE_RATIOS)? {
        image.insert("aspectRatio".into(), ratio.into());
    }
    if let Some(res) = str_param(params, &["image_size", "imageSize"])? {
        image.insert("imageSize".into(), res.into());
    } else if let Some(longest) = size.map(|(w, h)| w.max(h)).filter(|l| *l > 1536) {
        // 1K is every model's default; only a larger ask is spelled out.
        image.insert(
            "imageSize".into(),
            if longest > 2048 { "4K" } else { "2K" }.into(),
        );
    }
    if !image.is_empty() {
        config.insert("imageConfig".into(), Value::Object(image));
    }

    for (name, key) in [
        ("temperature", "temperature"),
        ("seed", "seed"),
        ("max_output_tokens", "maxOutputTokens"),
    ] {
        if let Some(v) = param(params, &[name]).filter(|v| v.is_number()) {
            config.insert(key.into(), v.clone());
        }
    }

    let mut body = json!({"contents": [{"role": "user", "parts": input_parts(&request.parts)?}]});
    if !config.is_empty() {
        body["generationConfig"] = Value::Object(config);
    }
    Ok(body)
}

/// A finish reason that means the safety system withheld the output.
fn refused(reason: &str) -> bool {
    // Vertex documents the same values with a prefix.
    matches!(
        reason.strip_prefix("FINISH_REASON_").unwrap_or(reason),
        "SAFETY"
            | "IMAGE_SAFETY"
            | "PROHIBITED_CONTENT"
            | "IMAGE_PROHIBITED_CONTENT"
            | "BLOCKLIST"
            | "RECITATION"
            | "IMAGE_RECITATION"
            | "SPII"
    )
}

/// A `generateContent` reply as our response. A blocked prompt or a withheld
/// output is a 400 the caller can tell apart (`content_policy`); an image
/// request that produced no image is an error, not an empty success.
pub(crate) fn parse_generate_content(
    model: &str,
    wants_image: bool,
    body: Value,
) -> KalpaResult<GenerationResponse> {
    let parsed: GenerateContentResponse =
        serde_json::from_value(body).map_err(|_| KalpaError::ProviderError {
            status: 502,
            message: crate::http::UNREADABLE_RESPONSE.into(),
        })?;
    let usage = parsed.usage_metadata.map(|u| {
        let completion = u.candidates_token_count + u.thoughts_token_count;
        // An image model counts its thinking inside `candidatesTokenCount`
        // and details only the image: what is left over is billed as text.
        let media: u32 = u
            .candidates_tokens_details
            .iter()
            .filter(|d| matches!(d.modality.as_deref(), Some("IMAGE" | "VIDEO" | "AUDIO")))
            .map(|d| d.token_count)
            .sum();
        let reasoning = if media > 0 {
            completion.saturating_sub(media)
        } else {
            u.thoughts_token_count
        };
        Usage {
            prompt_tokens: u.prompt_token_count,
            completion_tokens: completion,
            total_tokens: u.total_token_count.max(u.prompt_token_count + completion),
            reasoning_tokens: (reasoning > 0).then_some(reasoning),
        }
    });
    if let Some(reason) = parsed.prompt_feedback.and_then(|f| f.block_reason) {
        return Err(KalpaError::ContentPolicy(format!(
            "the prompt was blocked ({reason})"
        )));
    }

    let candidate = parsed.candidates.into_iter().next();
    let finish = candidate.as_ref().and_then(|c| c.finish_reason.clone());
    let mut parts = Vec::new();
    for part in candidate
        .and_then(|c| c.content)
        .map(|c| c.parts)
        .unwrap_or_default()
    {
        if part.thought {
            continue;
        }
        if let Some(text) = part.text.filter(|t| !t.is_empty()) {
            parts.push(Part::Text { text });
        } else if let Some(inline) = part.inline_data {
            let mime = inline.mime_type.unwrap_or_else(|| "image/png".into());
            parts.push(if mime.starts_with("audio/") {
                Part::Audio {
                    url: None,
                    b64_data: Some(inline.data),
                    mime: Some(mime),
                }
            } else if mime.starts_with("video/") {
                Part::Video {
                    url: format!("data:{mime};base64,{}", inline.data),
                    mime: Some(mime),
                }
            } else {
                Part::Image {
                    url: None,
                    b64_data: Some(inline.data),
                    mime: Some(mime),
                }
            });
        } else if let Some(file) = part.file_data {
            let mime = file.mime_type;
            parts.push(match mime.as_deref() {
                Some(m) if m.starts_with("video/") => Part::Video {
                    url: file.file_uri,
                    mime,
                },
                _ => Part::Image {
                    url: Some(file.file_uri),
                    b64_data: None,
                    mime,
                },
            });
        }
    }

    let has_image = parts.iter().any(|p| matches!(p, Part::Image { .. }));
    if wants_image && !has_image {
        let reason = finish.as_deref().unwrap_or("no finish reason");
        return Err(if refused(reason) {
            KalpaError::ContentPolicy(format!("the image was withheld ({reason})"))
        } else {
            KalpaError::ProviderError {
                status: 502,
                message: format!("gemini returned no image ({reason})"),
            }
        });
    }
    if parts.is_empty() && finish.as_deref().is_some_and(refused) {
        return Err(KalpaError::ContentPolicy(format!(
            "the output was withheld ({})",
            finish.unwrap_or_default()
        )));
    }

    Ok(GenerationResponse {
        model: model.to_string(),
        parts,
        usage,
    })
}

/// How many images a request asks for (`n`): above [`MAX_IMAGES`] is refused.
pub(crate) fn image_count(request: &GenerationRequest) -> KalpaResult<usize> {
    params::count(request.params.as_ref(), MAX_IMAGES).map(|n| n as usize)
}

/// `n` single-image replies, in request order, as one: every image, the
/// usage summed. When fewer images came back than calls were made (some
/// failed), the answer is [`KalpaError::Partial`] carrying the images that
/// were made (they are billed); with none, the first failure is the answer.
pub(crate) fn merge_images(
    results: Vec<KalpaResult<GenerationResponse>>,
) -> KalpaResult<GenerationResponse> {
    let requested = results.len() as u32;
    let mut merged: Option<GenerationResponse> = None;
    let mut first_error = None;
    for result in results {
        match (result, &mut merged) {
            (Ok(response), None) => merged = Some(response),
            (Ok(response), Some(all)) => {
                all.parts.extend(response.parts);
                all.usage = match (all.usage.take(), response.usage) {
                    (Some(a), Some(b)) => Some(Usage {
                        prompt_tokens: a.prompt_tokens + b.prompt_tokens,
                        completion_tokens: a.completion_tokens + b.completion_tokens,
                        total_tokens: a.total_tokens + b.total_tokens,
                        reasoning_tokens: match (a.reasoning_tokens, b.reasoning_tokens) {
                            (None, None) => None,
                            (x, y) => Some(x.unwrap_or(0) + y.unwrap_or(0)),
                        },
                    }),
                    (a, b) => a.or(b),
                };
            }
            (Err(error), _) => {
                first_error.get_or_insert(error);
            }
        }
    }
    let delivered = merged.as_ref().map_or(0, |r| {
        r.parts
            .iter()
            .filter(|p| matches!(p, Part::Image { .. }))
            .count() as u32
    });
    match (merged, first_error) {
        (Some(response), None) => Ok(response),
        (Some(response), Some(error)) => Err(KalpaError::Partial {
            response: Box::new(response),
            requested,
            delivered,
            reason: error.to_string(),
        }),
        (None, Some(error)) => Err(error),
        (None, None) => Err(KalpaError::Other("no generation was attempted".into())),
    }
}

/// Whether a model is one of the Veo video models (a long-running job).
pub(crate) fn is_veo(model: &str) -> bool {
    model.starts_with("veo")
}

/// Veo's resolutions, by the short side of the frame.
const VEO_RESOLUTIONS: &[(&str, u32)] = &[("720p", 720), ("1080p", 1080), ("4k", 2160)];

/// Refuse every input part but text and (up to `max_images`) images, so
/// nothing a caller sent is silently left out.
fn only_text_and_images(
    request: &GenerationRequest,
    model: &str,
    max_images: usize,
) -> KalpaResult<()> {
    let mut images = 0;
    for part in &request.parts {
        let kind = match part {
            Part::Text { .. } => continue,
            Part::Image { .. } => {
                images += 1;
                continue;
            }
            Part::Video { .. } => "video",
            Part::Audio { .. } => "audio",
            Part::Embedding { .. } => "embedding",
        };
        return Err(KalpaError::unsupported(
            kind,
            format!("{model} takes text and image input only"),
            &["text", "image"],
        ));
    }
    if images > max_images {
        return Err(KalpaError::unsupported(
            "image",
            format!("{images} input images sent; {model} takes at most {max_images}"),
            &[],
        ));
    }
    Ok(())
}

/// The `predictLongRunning` body for a Veo request. `params`: `seconds` (or
/// `duration`), `size` (`"1280x720"`: aspect ratio and resolution),
/// `aspect_ratio` (16:9 or 9:16), `resolution`, `negative_prompt`, and
/// `image_roles` ([`params::image_roles`]): what each input image is for,
/// in order: the first frame (`image`), the last frame (`lastFrame`), and
/// up to three `asset` and one `style` reference (`referenceImages`).
/// Without `image_roles`, one input image is the first frame and more are
/// refused, as is a ratio or size Veo does not make. Which combinations a
/// model takes (references beside a first frame, a style on Veo 3) is the
/// model's to refuse, with its reason.
pub(crate) fn veo_body(request: &GenerationRequest) -> KalpaResult<Value> {
    let params = request.params.as_ref();
    let model = request.model.split().1;
    let images: Vec<(Option<&str>, Option<&str>, Option<&str>)> = request
        .parts
        .iter()
        .filter_map(|p| match p {
            Part::Image {
                url,
                b64_data,
                mime,
            } => Some((url.as_deref(), b64_data.as_deref(), mime.as_deref())),
            _ => None,
        })
        .collect();
    let roles = params::image_roles(params, images.len())?;
    // With roles, every image has a place; without, only a first frame.
    only_text_and_images(
        request,
        model,
        if roles.is_some() { images.len() } else { 1 },
    )?;
    // The poll reads one video: more samples would be billed and lost.
    params::count(params, 1)?;
    let mut instance = json!({"prompt": request.text_prompt()?});
    let roles = roles.unwrap_or_else(|| vec![params::ImageRole::FirstFrame; images.len()]);
    let mut references = Vec::new();
    for ((url, b64, mime), role) in images.into_iter().zip(roles) {
        let (mime, data) = match (b64, url.and_then(data_url)) {
            (Some(data), _) => (mime.unwrap_or("image/png"), data),
            (None, Some(inline)) => inline,
            (None, None) => {
                return Err(bad_request(
                    "veo takes its input images inline (base64 or a data: URL), not by URL",
                ));
            }
        };
        let image = json!({"bytesBase64Encoded": data, "mimeType": mime});
        match role {
            params::ImageRole::FirstFrame => instance["image"] = image,
            params::ImageRole::LastFrame => instance["lastFrame"] = image,
            params::ImageRole::Asset => {
                references.push(json!({"image": image, "referenceType": "asset"}))
            }
            params::ImageRole::Style => {
                references.push(json!({"image": image, "referenceType": "style"}))
            }
        }
    }
    if !references.is_empty() {
        instance["referenceImages"] = Value::Array(references);
    }

    let mut parameters = serde_json::Map::new();
    if let Some(ratio) = params::aspect_ratio(params, params::VIDEO_RATIOS)? {
        parameters.insert("aspectRatio".into(), ratio.into());
    }
    if let Some(res) = params::resolution(params, VEO_RESOLUTIONS)? {
        parameters.insert("resolution".into(), res.into());
    }
    // The lengths a Veo model takes differ by model; Vertex refuses one it
    // does not (400, with its reason), so the number is passed as asked.
    if let Some(seconds) = params::seconds(params)? {
        parameters.insert("durationSeconds".into(), seconds.into());
    }
    if let Some(negative) = str_param(params, &["negative_prompt", "negativePrompt"])? {
        parameters.insert("negativePrompt".into(), negative.into());
    }

    let mut body = json!({"instances": [instance]});
    if !parameters.is_empty() {
        body["parameters"] = Value::Object(parameters);
    }
    Ok(body)
}

/// What a refusal by a safety system says: Google's "violates … usage
/// guidelines" / Responsible AI wording, and the filters' own names. A
/// message that only *mentions* safety (`safety_settings is invalid`) is not
/// one.
const SAFETY_REFUSALS: &[&str] = &[
    "usage guidelines",
    "responsible ai",
    "blocked by safety",
    "blocked for safety",
    "safety filter",
    "safety system",
    "content policy",
    "content_policy",
    "prohibited content",
    "raimediafiltered",
];

/// Whether a provider message is a safety refusal (see [`SAFETY_REFUSALS`]).
pub(crate) fn is_safety_refusal(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    SAFETY_REFUSALS.iter().any(|w| lower.contains(w))
}

/// A Google error object as a classified failure. The canonical `status`
/// name (`"RESOURCE_EXHAUSTED"`) is preferred to the numeric `code`; a code
/// of 100 or more is an HTTP status. `google.rpc.RetryInfo.retryDelay` in
/// `details` becomes `retry_after`. A safety refusal is a content-policy
/// failure, whatever its code.
pub(crate) fn google_failure(error: &Value) -> JobFailure {
    let message = error["message"].as_str().unwrap_or("the job failed");
    let kind = if is_safety_refusal(message) {
        FailureKind::ContentPolicy
    } else {
        error["status"]
            .as_str()
            .and_then(FailureKind::from_google_status)
            .or_else(|| {
                error["code"]
                    .as_str()
                    .and_then(FailureKind::from_google_status)
            })
            .or_else(|| error["code"].as_i64().map(FailureKind::from_google_code))
            .unwrap_or(FailureKind::Unknown)
    };
    let mut failure = JobFailure::new(kind, message);
    failure.retry_after = error["details"]
        .as_array()
        .into_iter()
        .flatten()
        .find_map(|d| d["retryDelay"].as_str())
        .and_then(|d| d.trim().strip_suffix('s'))
        .and_then(|d| d.parse::<f64>().ok())
        .and_then(|d| std::time::Duration::try_from_secs_f64(d).ok());
    failure
}

/// What a polled Veo operation says.
pub(crate) enum VeoState {
    Running,
    Failed(JobFailure),
    /// Where the video is: a URI to fetch, or its bytes (base64) and type.
    Uri(String),
    Inline {
        mime: String,
        data: String,
    },
}

/// Read a Veo operation: the Gemini API's `generateVideoResponse` and
/// Vertex's `videos[]` are both understood.
pub(crate) fn veo_state(operation: &Value) -> VeoState {
    if operation["done"] != true {
        return VeoState::Running;
    }
    if operation["error"].is_object() {
        return VeoState::Failed(google_failure(&operation["error"]));
    }
    let response = &operation["response"];
    let gemini = &response["generateVideoResponse"];
    if let Some(uri) = gemini["generatedSamples"][0]["video"]["uri"].as_str() {
        return VeoState::Uri(uri.to_string());
    }
    let video = &response["videos"][0];
    if let Some(data) = video["bytesBase64Encoded"].as_str() {
        return VeoState::Inline {
            mime: video["mimeType"]
                .as_str()
                .unwrap_or("video/mp4")
                .to_string(),
            data: data.to_string(),
        };
    }
    if let Some(uri) = video["gcsUri"].as_str() {
        return VeoState::Uri(uri.to_string());
    }
    // Withheld by the safety filters: say why, as the caller's refusal.
    let filtered = [gemini, response]
        .into_iter()
        .find_map(|r| r["raiMediaFilteredReasons"][0].as_str());
    VeoState::Failed(match filtered {
        Some(reason) => JobFailure::new(
            FailureKind::ContentPolicy,
            format!("the video was withheld: {reason}"),
        ),
        None => JobFailure::new(
            FailureKind::Unknown,
            "the operation finished without a video",
        ),
    })
}

// ── video on the Gemini API: an Omni model through the Interactions API ──

/// Output tokens a second of Omni video is billed, by resolution.
const OMNI_TOKENS_PER_SECOND: [(&str, u32); 4] = [
    ("360p", 1_931),
    ("720p", 5_792),
    ("1080p", 8_688),
    ("4k", 17_376),
];

/// Omni's resolutions, by the short side of the frame.
const OMNI_RESOLUTIONS: &[(&str, u32)] =
    &[("360p", 360), ("720p", 720), ("1080p", 1080), ("4k", 2160)];

/// The lengths an Omni video may be, in whole seconds.
const OMNI_SECONDS: std::ops::RangeInclusive<u32> = 3..=15;

/// The resolution and length (seconds) an Omni request asks for: 720p and
/// 10 s when it does not say; anything Omni does not make is refused.
fn omni_shape(params: Option<&Value>) -> KalpaResult<(&'static str, u32)> {
    let resolution = params::resolution(params, OMNI_RESOLUTIONS)?.unwrap_or("720p");
    let seconds = params::seconds(params)?.unwrap_or(10);
    if !OMNI_SECONDS.contains(&seconds) {
        return Err(KalpaError::unsupported(
            "seconds",
            format!("{seconds} s requested; Omni makes 3 to 15 s"),
            &[],
        ));
    }
    Ok((resolution, seconds))
}

/// The Interactions body for an Omni video. `params`: `seconds` (or
/// `duration`; 3–15, default 10), `size` (`"1280x720"`: aspect ratio and
/// resolution), `aspect_ratio` (16:9 or 9:16), `resolution`. An input image
/// makes it image-to-video. Video, audio or a negative prompt (which Omni
/// does not take) are refused, not dropped. `by_reference`: ask for the
/// video as a file to fetch (the Gemini API, where an inline one is limited
/// to a few megabytes); Vertex delivers a reference only to a storage
/// bucket, so it is asked for the bytes.
pub(crate) fn omni_body(
    model: &str,
    request: &GenerationRequest,
    by_reference: bool,
) -> KalpaResult<Value> {
    let params = request.params.as_ref();
    params::plain_images_only(request, model)?;
    only_text_and_images(request, model, usize::MAX)?;
    params::count(params, 1)?;
    if param(params, &["negative_prompt", "negativePrompt"]).is_some() {
        return Err(KalpaError::unsupported(
            "negative_prompt",
            "Omni takes no negative prompt; say what to avoid in the prompt",
            &[],
        ));
    }
    let mut input = Vec::new();
    for part in &request.parts {
        match part {
            Part::Text { text } => input.push(json!({"type": "text", "text": text})),
            Part::Image {
                url,
                b64_data,
                mime,
            } => {
                let (mime, data) = match (b64_data.as_deref(), url.as_deref().and_then(data_url)) {
                    (Some(data), _) => (mime.as_deref().unwrap_or("image/png"), data),
                    (None, Some(inline)) => inline,
                    (None, None) => {
                        return Err(bad_request(
                            "gemini takes input media inline (base64 or a data: URL), not by URL",
                        ));
                    }
                };
                input.push(json!({"type": "image", "data": data, "mime_type": mime}));
            }
            // Refused above.
            _ => {}
        }
    }
    let (resolution, seconds) = omni_shape(params)?;
    let mut format = json!({
        "type": "video",
        "resolution": resolution,
        "duration": format!("{seconds}s"),
    });
    if by_reference {
        format["delivery"] = "uri".into();
    }
    if let Some(ratio) = params::aspect_ratio(params, params::VIDEO_RATIOS)? {
        format["aspect_ratio"] = ratio.into();
    }
    Ok(json!({"model": model, "input": input, "response_format": format}))
}

/// Veo and Imagen are not served by the Gemini API any more: refused, so
/// the caller can move to a binding that serves them (Vertex), not sent
/// somewhere wrong.
fn unserved(model: &str) -> KalpaResult<()> {
    let (family, instead) = if is_veo(model) {
        ("Veo", "a gemini-omni model, or Veo on Vertex")
    } else if model.starts_with("imagen") {
        ("Imagen", "a Gemini image model, or Imagen on Vertex")
    } else {
        return Ok(());
    };
    Err(KalpaError::ProviderError {
        status: 404,
        message: format!(
            "gemini: {model} is not served by the Gemini API ({family} was shut down there); use {instead}"
        ),
    })
}

/// What an Omni body asks for.
pub(crate) fn omni_applied(body: &Value) -> AppliedParams {
    AppliedParams::read(
        body,
        &["response_format.aspect_ratio"],
        &["response_format.resolution"],
        None,
    )
}

/// What a `generateContent` image body asks for.
pub(crate) fn image_applied(body: &Value, outputs: Option<u32>) -> AppliedParams {
    AppliedParams::read(
        body,
        &["generationConfig.imageConfig.aspectRatio"],
        &["generationConfig.imageConfig.imageSize"],
        outputs,
    )
}

/// What a Veo body asks for.
pub(crate) fn veo_applied(body: &Value) -> AppliedParams {
    AppliedParams::read(
        body,
        &["parameters.aspectRatio"],
        &["parameters.resolution"],
        None,
    )
}

/// Whether an interaction has ended (with or without a video).
fn interaction_ended(status: &str) -> bool {
    matches!(status, "completed" | "failed" | "cancelled" | "incomplete")
}

/// The video of an interaction, or why there is none:
///
/// - ended without one (`failed`, `cancelled`, or `completed`/`incomplete`
///   with no video): its classified failure; the job is over.
/// - still running (`in_progress`, …): [`KalpaError::AfterAcceptance`] with
///   its id when `resumable` (the Gemini API can be asked again), else
///   [`KalpaError::SubmitOutcomeUnknown`] (Vertex offers no way back to it).
pub(crate) fn omni_result(
    provider: &str,
    model: &str,
    interaction: &Value,
    resumable: bool,
) -> KalpaResult<(String, OmniVideo)> {
    if let Some(video) = omni_video(&interaction["steps"]) {
        return Ok(video);
    }
    let status = interaction["status"].as_str().unwrap_or("no status");
    if interaction_ended(status) || status == "no status" {
        return Err(interaction_failure(interaction).into_error(provider));
    }
    let running = KalpaError::ProviderError {
        status: 502,
        message: format!("{provider}: the interaction is still {status}, with no video yet"),
    };
    match interaction["id"].as_str() {
        Some(id) if resumable => Err(KalpaError::after_acceptance(
            AcceptedJob {
                provider: provider.into(),
                provider_slug: model.into(),
                region: None,
                handle: JobHandle {
                    provider_request_id: id.into(),
                    poll_url: None,
                    response_url: None,
                },
                expected_outputs: None,
                applied: Default::default(),
            },
            running,
        )),
        _ => Err(KalpaError::submit_outcome_unknown(provider, model, running)),
    }
}

/// Why an ended interaction has no video.
fn interaction_failure(interaction: &Value) -> JobFailure {
    let status = interaction["status"].as_str().unwrap_or("no status");
    if !interaction["error"].is_object() && !matches!(status, "failed" | "cancelled") {
        return JobFailure::new(
            FailureKind::Unknown,
            format!("the interaction ended without a video ({status})"),
        );
    }
    let mut failure = google_failure(&interaction["error"]);
    if status == "cancelled" && failure.kind == FailureKind::Unknown {
        failure.kind = FailureKind::Cancelled;
    }
    failure
}

/// An interaction id sent back in a path: letters, digits, `_`, `-`, `.`.
fn interaction_id(id: &str) -> KalpaResult<&str> {
    let ok = !id.is_empty()
        && id != "."
        && id != ".."
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "_-.".contains(c));
    ok.then_some(id)
        .ok_or_else(|| KalpaError::Config("Invalid interaction id".into()))
}

/// The video in an interaction: `(mime, data or uri)` from the model's
/// output step, wherever its content nests it.
pub(crate) fn omni_video(value: &Value) -> Option<(String, OmniVideo)> {
    match value {
        Value::Object(map) if map.get("type").and_then(Value::as_str) == Some("video") => {
            let mime = map
                .get("mime_type")
                .and_then(Value::as_str)
                .unwrap_or("video/mp4")
                .to_string();
            if let Some(data) = map.get("data").and_then(Value::as_str) {
                return Some((mime, OmniVideo::Data(data.to_string())));
            }
            let uri = map.get("uri").and_then(Value::as_str)?;
            Some((mime, OmniVideo::Uri(uri.to_string())))
        }
        Value::Object(map) => map.values().find_map(omni_video),
        Value::Array(items) => items.iter().find_map(omni_video),
        _ => None,
    }
}

#[derive(Debug)]
pub(crate) enum OmniVideo {
    Data(String),
    Uri(String),
}

/// An interaction's usage; when it reports none, what the video's length and
/// resolution are billed (so a video is never metered as free).
pub(crate) fn omni_usage(interaction: &Value, params: Option<&Value>) -> Usage {
    let usage = &interaction["usage"];
    let n = |names: &[&str]| {
        names
            .iter()
            .find_map(|k| usage[*k].as_u64())
            .map(|v| v.min(u32::MAX as u64) as u32)
    };
    let prompt = n(&["total_input_tokens", "input_tokens"]).unwrap_or(0);
    let output = n(&["total_output_tokens", "output_tokens"]);
    let thoughts = n(&["total_thought_tokens", "thought_tokens"]).unwrap_or(0);
    let completion = match output {
        Some(output) => output + thoughts,
        None => {
            let (resolution, seconds) = omni_shape(params).unwrap_or(("720p", 10));
            let per_second = OMNI_TOKENS_PER_SECOND
                .iter()
                .find(|(name, _)| *name == resolution)
                .map_or(0, |(_, tokens)| *tokens);
            per_second * seconds
        }
    };
    Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: prompt + completion,
        // Thinking beside the video is billed at the text rate.
        reasoning_tokens: (output.is_some() && thoughts > 0).then_some(thoughts),
    }
}

/// Whether a request is for video on the Gemini API.
fn wants_video(model: &str, request: &GenerationRequest) -> bool {
    model.starts_with("gemini-omni")
        || request
            .response_modalities
            .as_ref()
            .is_some_and(|m| m.contains(&Modality::Video))
}

impl GeminiProvider {
    /// Create a provider from a Gemini API key.
    pub fn new(api_key: String) -> Self {
        Self {
            api_key,
            // A thinking model or a video takes minutes: Google asks for a
            // client timeout of 15 minutes or more.
            http: crate::http::client_builder()
                .timeout(std::time::Duration::from_secs(900))
                .build()
                .expect("HTTP client initialization"),
            base_url: BASE_URL.into(),
        }
    }

    /// Point at another endpoint (a proxy, a test server). `base` includes
    /// the version path, e.g. `https://host/v1beta`.
    pub fn with_base_url(mut self, base: &str) -> Self {
        self.base_url = base.trim_end_matches('/').to_string();
        self
    }

    fn key(&self) -> reqwest::header::HeaderValue {
        crate::http::secret_header(&self.api_key)
    }

    async fn generate(
        &self,
        model: &str,
        wants_image: bool,
        body: &Value,
    ) -> KalpaResult<GenerationResponse> {
        let url = format!("{}/models/{model}:generateContent", self.base_url);
        // A short call: a 5xx is an ordinary failure (a failed request is
        // not billed). A broken connection once sent, or an unreadable 2xx,
        // is read by the dispatcher as an unknown outcome.
        let resp = self
            .http
            .post(&url)
            .header("x-goog-api-key", self.key())
            .json(body)
            .send()
            .await?;
        let reply = crate::http::read_json::<Value>(check_response(resp, "gemini").await?).await?;
        parse_generate_content(model, wants_image, reply)
    }

    /// A finished video's bytes as a `data:` URL part. The file is fetched
    /// with the key; a redirect is followed without it, to `https` only.
    async fn video(&self, uri: &str) -> KalpaResult<Part> {
        use base64::Engine;
        let invalid = || KalpaError::ProviderError {
            status: 502,
            message: "gemini returned an invalid video location".into(),
        };
        let own_host = reqwest::Url::parse(&self.base_url)
            .ok()
            .and_then(|u| u.host_str().map(str::to_string));
        let mut url = reqwest::Url::parse(uri).map_err(|_| invalid())?;
        for _ in 0..4 {
            let same_host = url.host_str().map(str::to_string) == own_host;
            if !same_host && url.scheme() != "https" {
                return Err(invalid());
            }
            let mut request = self.http.get(url.clone());
            if same_host {
                request = request.header("x-goog-api-key", self.key());
            }
            let resp = request.send().await?;
            if resp.status().is_redirection() {
                let next = resp
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .and_then(|l| l.to_str().ok())
                    .and_then(|l| url.join(l).ok())
                    .ok_or_else(invalid)?;
                url = next;
                continue;
            }
            let resp = check_response(resp, "gemini").await?;
            let mime = resp
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .filter(|m| m.starts_with("video/"))
                .unwrap_or("video/mp4")
                .to_string();
            let bytes = crate::http::read_bounded(resp, crate::http::MAX_RESPONSE_BYTES).await?;
            let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
            return Ok(Part::Video {
                url: format!("data:{mime};base64,{b64}"),
                mime: Some(mime),
            });
        }
        Err(invalid())
    }

    /// [`Self::video`], tried once more after a rate limit (waiting as
    /// asked, at most 10 s) or a transient failure (1 s).
    async fn video_with_retry(&self, uri: &str) -> KalpaResult<Part> {
        let wait = match self.video(uri).await {
            Ok(part) => return Ok(part),
            Err(KalpaError::RateLimited(limit)) => limit
                .retry_after
                .unwrap_or(std::time::Duration::from_secs(1)),
            Err(error) if crate::retry::is_retryable(&error) => std::time::Duration::from_secs(1),
            Err(error) => return Err(error),
        };
        tokio::time::sleep(wait.min(std::time::Duration::from_secs(10))).await;
        self.video(uri).await
    }
}

#[async_trait]
impl GenerationProvider for GeminiProvider {
    fn name(&self) -> &str {
        "gemini"
    }

    async fn submit(&self, request: &GenerationRequest) -> KalpaResult<SubmitOutcome> {
        let model = request.model.split().1;
        // The parameters are checked as the bodies are built below (and by
        // the dispatcher before admission); only the model refusal is not.
        unserved(model)?;
        if wants_video(model, request) {
            let body = omni_body(model, request, true)?;
            // One call that runs for minutes: a 5xx or a broken connection
            // may come while the video is being made, or after.
            let interaction: Value = async {
                let resp = self
                    .http
                    .post(format!("{}/interactions", self.base_url))
                    .header("x-goog-api-key", self.key())
                    .json(&body)
                    .send()
                    .await?;
                crate::http::read_json::<Value>(check_response(resp, "gemini").await?).await
            }
            .await
            .map_err(|e| e.after_long_generation("gemini", model))?;
            let id = interaction["id"].as_str().map(str::to_string);
            let part = match omni_result("gemini", model, &interaction, true)? {
                (mime, OmniVideo::Data(data)) => Part::Video {
                    url: format!("data:{mime};base64,{data}"),
                    mime: Some(mime),
                },
                // The video exists and is billed by now: a failed fetch must
                // not read as a failed submission, which a caller may send
                // again. One more try, then the job, to resume from.
                (_, OmniVideo::Uri(uri)) => match self.video_with_retry(&uri).await {
                    Ok(part) => part,
                    Err(error) => {
                        return Err(KalpaError::after_acceptance(
                            AcceptedJob {
                                provider: "gemini".into(),
                                provider_slug: model.into(),
                                region: None,
                                handle: JobHandle {
                                    provider_request_id: id.unwrap_or_else(|| uri.clone()),
                                    poll_url: None,
                                    response_url: Some(uri),
                                },
                                expected_outputs: None,
                                applied: Default::default(),
                            },
                            KalpaError::ProviderError {
                                status: 502,
                                message: format!(
                                    "gemini generated the video but its download failed: {error}"
                                ),
                            },
                        ))
                    }
                },
            };
            let response = GenerationResponse {
                model: model.to_string(),
                parts: vec![part],
                usage: Some(omni_usage(&interaction, request.params.as_ref())),
            };
            return Ok(match id {
                Some(provider_request_id) => SubmitOutcome::SyncWithId {
                    response,
                    provider_request_id,
                },
                None => SubmitOutcome::Sync(response),
            });
        }

        let wants_image = request
            .response_modalities
            .as_ref()
            .is_some_and(|m| m.contains(&Modality::Image));
        let body = generate_content_body(request)?;
        let calls = if wants_image {
            image_count(request)?
        } else {
            1
        };
        let response = if calls == 1 {
            self.generate(model, wants_image, &body).await?
        } else {
            // One image per call: the calls run together, and stop with
            // this future (a dropped set aborts its tasks).
            let mut set = tokio::task::JoinSet::new();
            for index in 0..calls {
                let (this, model, body) = (self.clone(), model.to_string(), body.clone());
                set.spawn(async move { (index, this.generate(&model, wants_image, &body).await) });
            }
            let mut results = Vec::with_capacity(calls);
            while let Some(joined) = set.join_next().await {
                results.push(
                    joined.unwrap_or_else(|e| (usize::MAX, Err(KalpaError::Other(e.to_string())))),
                );
            }
            // In request order, whichever finished first.
            results.sort_by_key(|(index, _)| *index);
            merge_images(results.into_iter().map(|(_, r)| r).collect())?
        };
        Ok(SubmitOutcome::Sync(response))
    }

    /// Everything submit would refuse before sending: Veo and Imagen (not
    /// served by the Gemini API), and the request's parameters.
    fn validate(&self, request: &GenerationRequest) -> KalpaResult<AppliedParams> {
        let model = request.model.split().1;
        unserved(model)?;
        if wants_video(model, request) {
            return omni_body(model, request, true).map(|body| omni_applied(&body));
        }
        let body = generate_content_body(request)?;
        let outputs = if request
            .response_modalities
            .as_ref()
            .is_some_and(|m| m.contains(&Modality::Image))
        {
            Some(image_count(request)? as u32)
        } else {
            None
        };
        Ok(image_applied(&body, outputs))
    }

    /// Resume an Omni video whose delivery failed after it was made: fetch
    /// its file again when the handle has one, else read the interaction
    /// (`GET /interactions/{id}`, which carries the video inline).
    async fn poll(&self, handle: &JobHandle) -> KalpaResult<PollStatus> {
        if let Some(uri) = &handle.response_url {
            let part = self.video(uri).await?;
            return Ok(PollStatus::Completed(GenerationResponse {
                model: String::new(),
                parts: vec![part],
                usage: None,
            }));
        }
        let id = interaction_id(&handle.provider_request_id)?;
        let resp = self
            .http
            .get(format!("{}/interactions/{id}", self.base_url))
            .header("x-goog-api-key", self.key())
            .send()
            .await?;
        let interaction: Value =
            crate::http::read_json(check_response(resp, "gemini").await?).await?;
        let model = interaction["model"]
            .as_str()
            .unwrap_or_default()
            .to_string();
        let Some((mime, video)) = omni_video(&interaction["steps"]) else {
            let status = interaction["status"].as_str().unwrap_or_default();
            return Ok(if interaction_ended(status) || status.is_empty() {
                PollStatus::Failed(interaction_failure(&interaction))
            } else {
                PollStatus::InProgress
            });
        };
        let part = match video {
            OmniVideo::Data(data) => Part::Video {
                url: format!("data:{mime};base64,{data}"),
                mime: Some(mime),
            },
            OmniVideo::Uri(uri) => self.video(&uri).await?,
        };
        // Usage only as reported: the request's shape is not known here.
        let usage = interaction["usage"]
            .is_object()
            .then(|| omni_usage(&interaction, None));
        Ok(PollStatus::Completed(GenerationResponse {
            model,
            parts: vec![part],
            usage,
        }))
    }

    /// Cancel an interaction (`POST /interactions/{id}/cancel`).
    async fn cancel(&self, handle: &JobHandle) -> KalpaResult<()> {
        let id = interaction_id(&handle.provider_request_id)?;
        let resp = self
            .http
            .post(format!("{}/interactions/{id}/cancel", self.base_url))
            .header("x-goog-api-key", self.key())
            .send()
            .await?;
        check_response(resp, "gemini cancel").await.map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn provider(server: &MockServer) -> GeminiProvider {
        GeminiProvider::new("test-key".into()).with_base_url(&format!("{}/v1beta/", server.uri()))
    }

    fn image_request(params: Value) -> GenerationRequest {
        GenerationRequest {
            model: "gemini-3.1-flash-image".into(),
            parts: vec![Part::text("a fox")],
            params: Some(params),
            response_modalities: Some(vec![Modality::Image]),
        }
    }

    fn image_reply() -> Value {
        json!({
            "candidates": [{"content": {"parts": [
                {"text": "planning", "thought": true},
                {"inlineData": {"mimeType": "image/png", "data": "AAAA"}, "thoughtSignature": "sig"},
            ]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 1120, "thoughtsTokenCount": 30, "totalTokenCount": 1157},
        })
    }

    async fn sync(provider: &GeminiProvider, request: &GenerationRequest) -> GenerationResponse {
        match provider.submit(request).await.unwrap() {
            SubmitOutcome::Sync(response) | SubmitOutcome::SyncWithId { response, .. } => response,
            SubmitOutcome::Async(_) => panic!("expected a synchronous reply"),
        }
    }

    #[tokio::test]
    async fn an_image_request_sends_the_key_in_a_header_and_maps_size_and_usage() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path(
                "/v1beta/models/gemini-3.1-flash-image:generateContent",
            ))
            .and(header("x-goog-api-key", "test-key"))
            .and(body_partial_json(json!({
                "contents": [{"role": "user", "parts": [{"text": "a fox"}]}],
                "generationConfig": {
                    "responseModalities": ["IMAGE"],
                    "imageConfig": {"aspectRatio": "16:9", "imageSize": "2K"},
                },
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(image_reply()))
            .expect(1)
            .mount(&server)
            .await;

        let request = image_request(json!({"size": "2048x1152"}));
        let response = sync(&provider(&server), &request).await;
        // The thought is not output; its tokens are billed as output.
        assert_eq!(response.parts.len(), 1);
        assert!(matches!(&response.parts[0], Part::Image { b64_data: Some(d), .. } if d == "AAAA"));
        let usage = response.usage.unwrap();
        assert_eq!(
            (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens
            ),
            (7, 1150, 1157)
        );
        // Nothing of the key is in a URL.
        let seen = &server.received_requests().await.unwrap()[0];
        assert_eq!(seen.url.query(), None);
    }

    #[test]
    fn google_errors_are_read_by_status_then_code() {
        let kind = |error: Value| google_failure(&error).kind;
        // The status name wins over a numeric code.
        assert_eq!(
            kind(json!({"code": 2, "status": "PERMISSION_DENIED", "message": "x"})),
            FailureKind::PermissionDenied
        );
        assert_eq!(kind(json!({"code": 7})), FailureKind::PermissionDenied);
        assert_eq!(kind(json!({"code": 16})), FailureKind::Unauthenticated);
        assert_eq!(kind(json!({"code": 5})), FailureKind::NotFound);
        assert_eq!(kind(json!({"code": 12})), FailureKind::Unimplemented);
        assert_eq!(kind(json!({"code": 9})), FailureKind::InvalidArgument);
        // A code of 100 or more is an HTTP status.
        assert_eq!(kind(json!({"code": 429})), FailureKind::ResourceExhausted);
        assert_eq!(kind(json!({"code": 404})), FailureKind::NotFound);
        assert_eq!(kind(json!({"code": 503})), FailureKind::Unavailable);
        // Mentioning safety is not a safety refusal; being blocked is.
        assert_eq!(
            kind(json!({"code": 3, "message": "safety_settings is invalid"})),
            FailureKind::InvalidArgument
        );
        assert_eq!(
            kind(json!({"code": 3, "message": "The prompt violates our usage guidelines"})),
            FailureKind::ContentPolicy
        );
        // RetryInfo becomes retry_after.
        let failure = google_failure(&json!({
            "code": 8, "status": "RESOURCE_EXHAUSTED", "message": "quota",
            "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "17.5s"}],
        }));
        assert_eq!(failure.kind, FailureKind::ResourceExhausted);
        assert_eq!(failure.retry_after, Some(Duration::from_millis(17_500)));
    }

    #[test]
    fn an_interaction_without_a_video_is_over_unless_it_is_still_running() {
        let ended = |status: &str| {
            omni_result(
                "gemini",
                "m",
                &json!({"id": "v1_a", "status": status}),
                true,
            )
            .unwrap_err()
        };
        for status in ["completed", "incomplete"] {
            let error = ended(status);
            assert!(error.accepted_job().is_none(), "{status}: {error:?}");
            assert!(matches!(
                error,
                KalpaError::ProviderError { status: 502, .. }
            ));
        }
        assert!(ended("cancelled").accepted_job().is_none());
        // Still running: the job on the Gemini API, an unknown on Vertex.
        let running = json!({"id": "v1_a", "status": "in_progress"});
        let error = omni_result("gemini", "m", &running, true).unwrap_err();
        assert_eq!(
            error
                .accepted_job()
                .map(|j| j.handle.provider_request_id.as_str()),
            Some("v1_a")
        );
        let error = omni_result("vertex", "m", &running, false).unwrap_err();
        assert!(
            matches!(error, KalpaError::SubmitOutcomeUnknown { .. }),
            "{error:?}"
        );
        assert!(!error.is_safe_to_resubmit());
    }

    #[test]
    fn merged_images_count_images_in_request_order() {
        let reply = |data: &[&str]| {
            Ok(GenerationResponse {
                model: "m".into(),
                parts: data
                    .iter()
                    .map(|d| Part::Image {
                        url: None,
                        b64_data: Some(d.to_string()),
                        mime: None,
                    })
                    .collect(),
                usage: None,
            })
        };
        let error = merge_images(vec![
            reply(&["a", "b"]),
            Err(KalpaError::ProviderError {
                status: 500,
                message: "x".into(),
            }),
            reply(&["c"]),
        ])
        .unwrap_err();
        let KalpaError::Partial {
            response,
            requested,
            delivered,
            ..
        } = error
        else {
            panic!("expected Partial")
        };
        assert_eq!((requested, delivered), (3, 3));
        let order: Vec<_> = response
            .parts
            .iter()
            .filter_map(|p| match p {
                Part::Image { b64_data, .. } => b64_data.clone(),
                _ => None,
            })
            .collect();
        assert_eq!(order, ["a", "b", "c"]);
    }

    #[test]
    fn sizes_become_their_ratio_and_only_a_larger_output_is_spelled_out() {
        let config = |params: Value| {
            generate_content_body(&image_request(params)).unwrap()["generationConfig"]
                ["imageConfig"]
                .clone()
        };
        assert_eq!(
            config(json!({"size": "1024x1024"})),
            json!({"aspectRatio": "1:1"})
        );
        assert_eq!(
            config(json!({"size": "1024x1536"})),
            json!({"aspectRatio": "2:3"})
        );
        assert_eq!(
            config(json!({"size": "4096x4096"})),
            json!({"aspectRatio": "1:1", "imageSize": "4K"})
        );
        assert_eq!(
            config(json!({"aspect_ratio": "21:9", "image_size": "512"})),
            json!({"aspectRatio": "21:9", "imageSize": "512"})
        );
        assert_eq!(config(json!({"size": "auto"})), Value::Null);
        // OpenRouter's image_config is read.
        assert_eq!(
            config(json!({"image_config": {"aspect_ratio": "4:5", "image_size": "2K"}})),
            json!({"aspectRatio": "4:5", "imageSize": "2K"})
        );
        // A size is a hint: the nearest ratio the model makes.
        assert_eq!(
            config(json!({"size": "1000x900"})),
            json!({"aspectRatio": "1:1"})
        );
        // An explicit ratio no Gemini image model makes, or a size that is
        // not one, is refused, not snapped.
        for params in [json!({"aspect_ratio": "2.39:1"}), json!({"size": "large"})] {
            assert!(
                matches!(
                    generate_content_body(&image_request(params.clone())),
                    Err(KalpaError::UnsupportedParameter { .. })
                ),
                "{params}"
            );
        }
        assert_eq!(
            config(json!({"aspect_ratio": "2.39:1", "allow_nearest_aspect_ratio": true})),
            json!({"aspectRatio": "21:9"})
        );
        // An input image is sent inline, from base64 or a data: URL; any
        // other URL is refused.
        let mut request = image_request(json!({}));
        request
            .parts
            .push(Part::image_url("data:image/jpeg;base64,QUJD"));
        let body = generate_content_body(&request).unwrap();
        assert_eq!(
            body["contents"][0]["parts"][1],
            json!({"inlineData": {"mimeType": "image/jpeg", "data": "QUJD"}})
        );
        request
            .parts
            .push(Part::image_url("https://example.com/a.png"));
        assert!(matches!(
            generate_content_body(&request),
            Err(KalpaError::ProviderError { status: 400, .. })
        ));
    }

    #[test]
    fn a_blocked_prompt_or_withheld_image_is_a_content_policy_refusal_not_an_empty_success() {
        let parse = |body: Value| {
            parse_generate_content("m", true, body)
                .unwrap_err()
                .to_string()
        };
        let refusal = |body: Value| parse_generate_content("m", true, body).unwrap_err();
        let blocked = refusal(json!({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}));
        assert!(
            matches!(&blocked, KalpaError::ContentPolicy(m) if m.contains("PROHIBITED_CONTENT")),
            "{blocked}"
        );
        assert_eq!(blocked.status(), Some(400));
        assert!(blocked.to_string().starts_with("content_policy: "));
        let withheld = refusal(json!({"candidates": [{"finishReason": "IMAGE_SAFETY"}]}));
        assert!(
            matches!(withheld, KalpaError::ContentPolicy(_)),
            "{withheld}"
        );
        let none = parse(json!({"candidates": [
            {"content": {"parts": [{"text": "I cannot draw"}]}, "finishReason": "NO_IMAGE"},
        ]}));
        assert!(
            none.contains("(502)") && none.contains("NO_IMAGE"),
            "{none}"
        );
        // Text is a fine answer when no image was asked for.
        let reply = json!({"candidates": [
            {"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"},
        ]});
        let text = parse_generate_content("m", false, reply).unwrap();
        assert!(matches!(&text.parts[0], Part::Text { text } if text == "hi"));
    }

    #[test]
    fn an_images_own_tokens_are_told_apart_from_the_thinking_around_them() {
        // The live API's shape (gemini-3.1-flash-image, 2026-11): thinking is
        // inside `candidatesTokenCount`, and only the image is detailed.
        let reply = json!({
            "candidates": [{"content": {"parts": [
                {"inlineData": {"mimeType": "image/jpeg", "data": "AAAA"}, "thoughtSignature": "s"},
            ]}, "finishReason": "STOP"}],
            "usageMetadata": {
                "promptTokenCount": 10, "candidatesTokenCount": 1517, "totalTokenCount": 1527,
                "candidatesTokensDetails": [{"modality": "IMAGE", "tokenCount": 1120}],
            },
        });
        let usage = parse_generate_content("m", true, reply)
            .unwrap()
            .usage
            .unwrap();
        assert_eq!(
            (usage.completion_tokens, usage.reasoning_tokens),
            (1517, Some(397))
        );
        // A text reply: thinking is its own count, outside the candidates'.
        let reply = json!({
            "candidates": [{"content": {"parts": [{"text": "pong"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 38, "candidatesTokenCount": 5, "thoughtsTokenCount": 61, "totalTokenCount": 104,
                "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 5}]},
        });
        let usage = parse_generate_content("m", false, reply)
            .unwrap()
            .usage
            .unwrap();
        assert_eq!(
            (usage.completion_tokens, usage.reasoning_tokens),
            (66, Some(61))
        );
    }

    #[tokio::test]
    async fn several_images_are_one_call_each_with_the_usage_summed() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(image_reply()))
            .expect(3)
            .mount(&server)
            .await;
        let response = sync(&provider(&server), &image_request(json!({"n": 3}))).await;
        assert_eq!(response.parts.len(), 3);
        assert_eq!(response.usage.unwrap().completion_tokens, 3450);
    }

    #[tokio::test]
    async fn a_rate_limit_carries_googles_retry_delay_and_other_refusals_are_told_apart() {
        let server = MockServer::start().await;
        let error = |code: u16, status: &str, message: &str, details: Value| {
            ResponseTemplate::new(code).set_body_json(json!({"error": {
                "code": code, "message": message, "status": status, "details": details,
            }}))
        };
        let retry = json!([
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
             "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel"}]},
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "17.5s"},
        ]);
        Mock::given(path("/v1beta/models/limited:generateContent"))
            .respond_with(error(
                429,
                "RESOURCE_EXHAUSTED",
                "You exceeded your current quota",
                retry,
            ))
            .mount(&server)
            .await;
        Mock::given(path("/v1beta/models/header:generateContent"))
            .respond_with(
                error(429, "RESOURCE_EXHAUSTED", "slow down", json!([]))
                    .insert_header("retry-after", "3"),
            )
            .mount(&server)
            .await;
        Mock::given(path("/v1beta/models/broke:generateContent"))
            .respond_with(error(
                402,
                "RESOURCE_EXHAUSTED",
                "Your prepayment credits are depleted.",
                json!([]),
            ))
            .mount(&server)
            .await;
        let bad_key = json!([{
            "@type": "type.googleapis.com/google.rpc.ErrorInfo",
            "reason": "API_KEY_INVALID", "domain": "googleapis.com",
        }]);
        Mock::given(path("/v1beta/models/badkey:generateContent"))
            .respond_with(error(
                400,
                "INVALID_ARGUMENT",
                "API key not valid. Please pass a valid API key.",
                bad_key,
            ))
            .mount(&server)
            .await;

        let provider = provider(&server);
        let call = |model: &'static str| {
            let provider = provider.clone();
            async move {
                provider
                    .submit(&GenerationRequest::prompt(model, "hi"))
                    .await
                    .err()
                    .unwrap()
            }
        };
        let limited = call("limited").await;
        assert_eq!(limited.retry_after(), Some(Duration::from_millis(17_500)));
        assert!(crate::retry::is_rate_limit_rejection(&limited));
        assert!(
            limited.to_string().contains("RESOURCE_EXHAUSTED"),
            "{limited}"
        );
        assert_eq!(
            call("header").await.retry_after(),
            Some(Duration::from_secs(3))
        );
        // Out of credit is not a rate limit: retrying the key cannot help.
        let broke = call("broke").await;
        assert!(
            matches!(broke, KalpaError::ProviderError { status: 402, .. }),
            "{broke}"
        );
        assert!(!crate::retry::is_retryable(&broke));
        // Google answers a bad key with a 400.
        assert!(matches!(call("badkey").await, KalpaError::Auth(_)));
    }

    #[tokio::test]
    async fn an_omni_video_is_one_interaction_its_file_fetched_with_the_key() {
        let server = MockServer::start().await;
        let file = format!("{}/v1beta/files/abc:download?alt=media", server.uri());
        Mock::given(method("POST"))
            .and(path("/v1beta/interactions"))
            .and(header("x-goog-api-key", "test-key"))
            .and(body_partial_json(json!({
                "model": "gemini-omni-1.2-flash",
                "input": [
                    {"type": "text", "text": "a wave"},
                    {"type": "image", "data": "QUJD", "mime_type": "image/png"},
                ],
                "response_format": {
                    "type": "video", "aspect_ratio": "9:16", "resolution": "720p",
                    "duration": "6s", "delivery": "uri",
                },
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "v1_x", "status": "completed",
                "steps": [
                    {"type": "user_input", "content": [{"type": "text", "text": "a wave"}]},
                    {"type": "model_output", "content": [
                        {"type": "video", "mime_type": "video/mp4", "uri": file},
                    ]},
                ],
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1beta/files/abc:download"))
            .and(header("x-goog-api-key", "test-key"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "video/mp4")
                    .set_body_bytes(b"mp4!".to_vec()),
            )
            .expect(1)
            .mount(&server)
            .await;

        let request = GenerationRequest {
            model: "gemini-omni-1.2-flash".into(),
            parts: vec![
                Part::text("a wave"),
                Part::Image {
                    url: None,
                    b64_data: Some("QUJD".into()),
                    mime: None,
                },
            ],
            params: Some(json!({"seconds": "6", "size": "720x1280"})),
            response_modalities: Some(vec![Modality::Video]),
        };
        let response = sync(&provider(&server), &request).await;
        assert!(matches!(
            &response.parts[0],
            Part::Video { url, .. } if url == "data:video/mp4;base64,bXA0IQ=="
        ));
        // No usage was reported: six seconds of 720p are metered, not free.
        assert_eq!(response.usage.unwrap().completion_tokens, 6 * 5_792);
    }

    #[test]
    fn a_veo_operation_is_read_in_both_dialects() {
        assert!(matches!(
            veo_state(&json!({"name": "op"})),
            VeoState::Running
        ));
        let failed = veo_state(&json!({"done": true, "error": {"code": 8, "message": "quota"}}));
        assert!(
            matches!(failed, VeoState::Failed(ref f) if f.message == "quota" && f.kind == FailureKind::ResourceExhausted)
        );
        let invalid = veo_state(
            &json!({"done": true, "error": {"code": 3, "message": "bad durationSeconds in projects/123/locations/x"}}),
        );
        assert!(
            matches!(invalid, VeoState::Failed(ref f) if f.kind == FailureKind::InvalidArgument && f.message == "bad durationSeconds in [resource]"),
        );
        let refused = veo_state(
            &json!({"done": true, "error": {"code": 3, "message": "The prompt violates Vertex AI's usage guidelines."}}),
        );
        assert!(matches!(refused, VeoState::Failed(ref f) if f.kind == FailureKind::ContentPolicy));
        let vertex = veo_state(&json!({"done": true, "response": {"videos": [
            {"bytesBase64Encoded": "QUJD", "mimeType": "video/mp4"},
        ]}}));
        assert!(matches!(vertex, VeoState::Inline { data, .. } if data == "QUJD"));
        let filtered = veo_state(&json!({"done": true, "response": {
            "raiMediaFilteredCount": 1, "raiMediaFilteredReasons": ["violence"],
        }}));
        let VeoState::Failed(filtered) = filtered else {
            panic!("expected a failure")
        };
        assert_eq!(filtered.kind, FailureKind::ContentPolicy);
        let error = filtered.into_error("vertex");
        assert!(
            matches!(&error, KalpaError::ContentPolicy(m) if m.contains("violence")),
            "{error}"
        );
        assert!(error
            .to_string()
            .starts_with("content_policy: vertex: the video was withheld"));
        let request = GenerationRequest {
            model: "veo-3.1-generate-001".into(),
            parts: vec![
                Part::text("a wave"),
                Part::image_url("data:image/png;base64,QUJD"),
            ],
            params: Some(json!({"seconds": 8, "size": "1080x1920"})),
            response_modalities: None,
        };
        assert_eq!(
            veo_body(&request).unwrap(),
            json!({
                "instances": [{
                    "prompt": "a wave",
                    "image": {"bytesBase64Encoded": "QUJD", "mimeType": "image/png"},
                }],
                "parameters": {"aspectRatio": "9:16", "resolution": "1080p", "durationSeconds": 8},
            })
        );
    }

    fn veo_request(images: &[&str], params: Value) -> GenerationRequest {
        let mut parts = vec![Part::text("a door opens")];
        parts.extend(
            images
                .iter()
                .map(|b| Part::image_url(format!("data:image/png;base64,{b}"))),
        );
        GenerationRequest {
            model: "veo-3.1-generate-001".into(),
            parts,
            params: Some(params),
            response_modalities: None,
        }
    }

    fn inline(b64: &str) -> Value {
        json!({"bytesBase64Encoded": b64, "mimeType": "image/png"})
    }

    #[test]
    fn veo_takes_a_last_frame_and_reference_images_by_role() {
        // First and last frame: interpolation.
        let body = veo_body(&veo_request(
            &["QQ", "Qg"],
            json!({"image_roles": ["first_frame", "last_frame"]}),
        ))
        .unwrap();
        assert_eq!(body["instances"][0]["image"], inline("QQ"));
        assert_eq!(body["instances"][0]["lastFrame"], inline("Qg"));
        assert!(body["instances"][0].get("referenceImages").is_none());
        // In any order: the roles say which is which.
        let body = veo_body(&veo_request(
            &["Qg", "QQ"],
            json!({"image_roles": ["last_frame", "first_frame"]}),
        ))
        .unwrap();
        assert_eq!(
            (
                &body["instances"][0]["image"],
                &body["instances"][0]["lastFrame"]
            ),
            (&inline("QQ"), &inline("Qg"))
        );
        // References in the order given, each with its type.
        let body = veo_body(&veo_request(
            &["QQ", "Qg", "Qw", "RA"],
            json!({"image_roles": ["asset", "asset", "asset", "style"], "seconds": 8}),
        ))
        .unwrap();
        assert!(body["instances"][0].get("image").is_none());
        assert_eq!(
            body["instances"][0]["referenceImages"],
            json!([
                {"image": inline("QQ"), "referenceType": "asset"},
                {"image": inline("Qg"), "referenceType": "asset"},
                {"image": inline("Qw"), "referenceType": "asset"},
                {"image": inline("RA"), "referenceType": "style"},
            ])
        );
        // Without roles, one image is the first frame (as before) and a
        // second is refused; roles naming only first frames change nothing.
        let one = veo_body(&veo_request(&["QQ"], json!({}))).unwrap();
        assert_eq!(
            one,
            veo_body(&veo_request(
                &["QQ"],
                json!({"image_roles": ["first_frame"]})
            ))
            .unwrap()
        );
        assert_eq!(one["instances"][0]["image"], inline("QQ"));
        assert!(veo_body(&veo_request(&["QQ", "Qg"], json!({}))).is_err());
    }

    #[test]
    fn veo_refuses_roles_it_cannot_place() {
        let refused = |images: &[&str], roles: Value| match veo_body(&veo_request(
            images,
            json!({"image_roles": roles}),
        )) {
            Err(KalpaError::UnsupportedParameter { param, .. }) => param,
            other => panic!("{roles}: expected a refusal, got {other:?}"),
        };
        for (images, roles) in [
            (&["QQ"][..], json!(["last_frame"])), // nothing to start from
            (&["QQ", "Qg"][..], json!(["first_frame"])), // one role short
            (&["QQ"][..], json!(["first_frame", "asset"])), // one role over
            (&["QQ", "Qg"][..], json!(["first_frame", "first_frame"])), // two starts
            (
                &["QQ", "Qg", "Qw"][..],
                json!(["first_frame", "last_frame", "last_frame"]),
            ),
            (
                &["QQ", "Qg", "Qw", "RA"][..],
                json!(["asset", "asset", "asset", "asset"]),
            ),
            (&["QQ", "Qg"][..], json!(["style", "style"])),
            (&["QQ"][..], json!(["subject"])), // unknown
            (&["QQ"][..], json!([7])),
            (&["QQ"][..], json!("first_frame")), // not an array
        ] {
            assert_eq!(refused(images, roles), "image_roles");
        }
        // The same roles with both images inline are sent.
        let inline = veo_request(
            &["QQ", "Qg"],
            json!({"image_roles": ["first_frame", "asset"]}),
        );
        assert!(veo_body(&inline).is_ok());
        // A reference by plain URL cannot be sent inline: refused, not dropped.
        let mut by_url = veo_request(&["QQ"], json!({"image_roles": ["first_frame", "asset"]}));
        by_url
            .parts
            .push(Part::image_url("https://example.com/a.png"));
        let err = veo_body(&by_url).unwrap_err().to_string();
        assert!(err.contains("inline"), "{err}");
    }

    /// Every other Google body refuses a last frame or a reference rather
    /// than sending the image as a plain input.
    #[test]
    fn bodies_without_roles_refuse_a_last_frame_or_reference() {
        for roles in [
            json!(["first_frame", "last_frame"]),
            json!(["asset", "asset"]),
        ] {
            let mut request = veo_request(&["QQ", "Qg"], json!({"image_roles": roles}));
            request.model = "gemini-3-pro-image".into();
            assert!(
                matches!(generate_content_body(&request), Err(KalpaError::UnsupportedParameter { ref param, .. }) if param == "image_roles")
            );
            request.model = "gemini-omni-1.2-flash".into();
            assert!(
                matches!(omni_body("gemini-omni-1.2-flash", &request, false), Err(KalpaError::UnsupportedParameter { ref param, .. }) if param == "image_roles")
            );
            // The same request to Veo is placed, not refused.
            request.model = "veo-3.1-generate-001".into();
            assert!(veo_body(&request).is_ok());
        }
    }
}

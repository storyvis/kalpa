//! Vertex AI provider implementation.

use async_trait::async_trait;
use kalpa_libgen::vertex;
use tracing::{info, instrument};
use uuid::Uuid;

use super::gemini;
use crate::auth::{ServiceAccount, VertexAuthToken};
use crate::error::{KalpaError, KalpaResult};
use crate::generation::{GenerationRequest, GenerationResponse, Modality, Part};
use crate::provider::{
    AppliedParams, CompletionProvider, GenerationProvider, ImageGenerationProvider, JobHandle,
    PollStatus, SubmitOutcome, VideoGenerationProvider,
};
use crate::types::{
    CompletionRequest, CompletionResponse, GeneratedImage, GeneratedVideo, ImageGenerationRequest,
    ImageGenerationResponse, Message, Role, Usage, VideoGenerationRequest, VideoGenerationResponse,
};
use std::path::Path;
use std::time::{Duration, SystemTime};
use tokio::sync::Mutex;
use tokio::time::sleep;

struct AuthInner {
    token: VertexAuthToken,
    client: vertex::Client,
    /// When this token was minted: a token that young is not stale, so a
    /// 401 with it is not cured by minting another.
    minted_at: std::time::Instant,
    /// The last refresh that failed, so a broken token endpoint (or a key
    /// mid-rotation) is asked again every few seconds, not on every request.
    refresh_failed_at: Option<std::time::Instant>,
}

impl AuthInner {
    fn new(token: VertexAuthToken, client: vertex::Client) -> Self {
        Self {
            token,
            client,
            minted_at: std::time::Instant::now(),
            refresh_failed_at: None,
        }
    }
}

/// A token is replaced this long before it expires, so one failed refresh
/// costs nothing: the old token serves until a later try succeeds.
const REFRESH_AHEAD: Duration = Duration::from_secs(300);
/// How soon a failed refresh is tried again while the old token still works.
const REFRESH_RETRY: Duration = Duration::from_secs(15);
/// A token younger than this is not re-minted on a 401.
const MIN_TOKEN_AGE: Duration = Duration::from_secs(30);

/// Vertex AI provider for Gemini models, Imagen, and Veo.
pub struct VertexProvider {
    /// Shared unauthenticated transport; each request attaches the current token.
    http: reqwest::Client,
    project_id: String,
    location: String,
    /// Where Veo runs: the configured region (Veo is not served at `global`).
    video_location: String,
    /// Another endpoint for the raw calls (a test server).
    base_url: Option<String>,
    gcs_bucket: Option<String>,
    /// When set, access tokens are refreshed via JWT exchange before expiry.
    service_account: Option<ServiceAccount>,
    auth: Mutex<AuthInner>,
}

impl VertexProvider {
    fn build_client(bearer_token: &str) -> vertex::Client {
        let base_url = "https://aiplatform.googleapis.com";
        vertex::Client::new_with_client(
            base_url,
            crate::http::client_builder()
                .default_headers({
                    let mut headers = reqwest::header::HeaderMap::new();
                    headers.insert(
                        reqwest::header::AUTHORIZATION,
                        crate::http::secret_header(&format!("Bearer {bearer_token}")),
                    );
                    headers
                })
                .build()
                .unwrap(),
        )
    }

    /// Create a provider from a static OAuth access token (no refresh).
    ///
    /// Prefer [`Self::from_service_account`] for long-lived processes — Google
    /// access tokens expire in ~1 hour.
    pub fn new(
        bearer_token: String,
        project_id: String,
        location: String,
        gcs_bucket: Option<String>,
    ) -> Self {
        let client = Self::build_client(&bearer_token);
        let token = VertexAuthToken {
            access_token: bearer_token,
            // Unused when `service_account` is None (no refresh).
            expires_at: SystemTime::now() + Duration::from_secs(3600),
            project_id: project_id.clone(),
        };

        Self {
            http: crate::http::client_builder()
                .build()
                .expect("HTTP client initialization"),
            project_id,
            location: "global".to_string(),
            video_location: video_location(&location),
            base_url: None,
            gcs_bucket,
            service_account: None,
            auth: Mutex::new(AuthInner::new(token, client)),
        }
    }

    /// Create a provider that mints and refreshes OAuth access tokens from a service account.
    pub async fn from_service_account(
        sa: ServiceAccount,
        location: String,
        gcs_bucket: Option<String>,
    ) -> KalpaResult<Self> {
        let token = VertexAuthToken::from_service_account(sa.clone()).await?;
        let project_id = token.project_id.clone();
        let client = Self::build_client(&token.access_token);

        Ok(Self {
            http: crate::http::client_builder().build()?,
            project_id,
            location: "global".to_string(),
            video_location: video_location(&location),
            base_url: None,
            gcs_bucket,
            service_account: Some(sa),
            auth: Mutex::new(AuthInner::new(token, client)),
        })
    }

    /// Load a service-account JSON file and build a refreshable provider.
    pub async fn from_service_account_file<P: AsRef<Path>>(
        path: P,
        location: String,
        gcs_bucket: Option<String>,
    ) -> KalpaResult<Self> {
        let json_content = tokio::fs::read_to_string(path.as_ref())
            .await
            .map_err(|e| {
                KalpaError::Config(format!(
                    "Failed to read service account file {}: {}",
                    path.as_ref().display(),
                    e
                ))
            })?;
        let sa: ServiceAccount = serde_json::from_str(&json_content)
            .map_err(|e| KalpaError::Config(format!("Invalid service account JSON: {}", e)))?;
        Self::from_service_account(sa, location, gcs_bucket).await
    }

    /// Point the Gemini-image and Veo calls at another endpoint (a test server).
    pub fn with_base_url(mut self, base: &str) -> Self {
        self.base_url = Some(base.trim_end_matches('/').to_string());
        self
    }

    /// `…/v1/projects/{p}/locations/{l}/publishers/google/models/{model}:{method}`.
    fn model_url(&self, location: &str, model: &str, method: &str) -> String {
        let host = match &self.base_url {
            Some(base) => base.clone(),
            None if location == "global" => "https://aiplatform.googleapis.com".into(),
            None => format!("https://{location}-aiplatform.googleapis.com"),
        };
        format!(
            "{host}/v1/projects/{}/locations/{location}/publishers/google/models/{model}:{method}",
            self.project_id
        )
    }

    /// POST a JSON body with the current token; Vertex's own error message is kept.
    async fn post_json(
        &self,
        url: String,
        body: &serde_json::Value,
    ) -> KalpaResult<serde_json::Value> {
        let mut retried = false;
        loop {
            let (_, bearer) = self.auth_snapshot().await?;
            let resp = self
                .http
                .post(url.clone())
                .header(
                    reqwest::header::AUTHORIZATION,
                    crate::http::secret_header(&format!("Bearer {bearer}")),
                )
                .json(body)
                .send()
                .await?;
            // The token was refused though it has not expired (revoked, or
            // this host's clock is off): the request did nothing, so mint a
            // new token and send it once more.
            if resp.status().as_u16() == 401 && !retried && self.refresh_token().await {
                retried = true;
                continue;
            }
            let resp = crate::http::check_response(resp, "vertex").await?;
            return crate::http::read_json(resp).await;
        }
    }

    /// Mint a new access token now, because the current one was refused.
    /// False when there is nothing to do: no service account, a token too
    /// young to be stale, or the token endpoint refusing (the caller then
    /// reports the 401 it got).
    pub async fn refresh_token(&self) -> bool {
        let Some(sa) = &self.service_account else {
            return false;
        };
        let mut inner = self.auth.lock().await;
        if inner.minted_at.elapsed() < MIN_TOKEN_AGE {
            return false;
        }
        match VertexAuthToken::from_service_account(sa.clone()).await {
            Ok(token) => {
                inner.client = Self::build_client(&token.access_token);
                inner.token = token;
                inner.minted_at = std::time::Instant::now();
                inner.refresh_failed_at = None;
                info!("replaced a refused Vertex AI access token");
                true
            }
            Err(error) => {
                tracing::warn!(%error, "Vertex AI access token was refused and could not be replaced");
                false
            }
        }
    }

    /// The current token and its client, replacing the token first when it
    /// is close to expiry. A refresh that fails while the old token still
    /// works is logged and tried again shortly; requests fail only once the
    /// token has really expired.
    async fn auth_snapshot(&self) -> KalpaResult<(vertex::Client, String)> {
        let mut inner = self.auth.lock().await;
        if let Some(sa) = &self.service_account {
            let due = inner.token.expires_within(REFRESH_AHEAD)
                && inner
                    .refresh_failed_at
                    .is_none_or(|at| at.elapsed() >= REFRESH_RETRY || inner.token.is_expired());
            if due {
                match VertexAuthToken::from_service_account(sa.clone()).await {
                    Ok(token) => {
                        inner.client = Self::build_client(&token.access_token);
                        inner.token = token;
                        inner.minted_at = std::time::Instant::now();
                        inner.refresh_failed_at = None;
                        info!("refreshed Vertex AI OAuth access token");
                    }
                    Err(error) if !inner.token.is_expired() => {
                        inner.refresh_failed_at = Some(std::time::Instant::now());
                        tracing::warn!(%error, "Vertex AI token refresh failed; the current token is still valid");
                    }
                    Err(error) => return Err(token_mint_failure(error)),
                }
            }
        }
        Ok((inner.client.clone(), inner.token.access_token.clone()))
    }

    /// Google Cloud project ID for this provider.
    pub fn project_id(&self) -> &str {
        &self.project_id
    }

    /// Current OAuth access token, refreshing first when SA-backed.
    pub async fn access_token(&self) -> KalpaResult<String> {
        Ok(self.auth_snapshot().await?.1)
    }

    /// Convert kalpa Message to Vertex Content
    fn convert_message_to_content(message: &Message) -> vertex::types::Content {
        let role = match message.role {
            Role::User => "user".to_string(),
            Role::Assistant => "model".to_string(),
            Role::System => "user".to_string(), // System messages treated as user
        };

        let parts = vec![vertex::types::Part {
            text: Some(message.content.clone()),
            inline_data: None,
            file_data: None,
        }];

        vertex::types::Content {
            role: Some(role),
            parts,
        }
    }

    /// Convert Vertex Content to kalpa Message
    fn convert_content_to_message(content: &vertex::types::Content) -> Option<Message> {
        let role = match content.role.as_deref() {
            Some("model") => Role::Assistant,
            Some("user") => Role::User,
            _ => Role::Assistant,
        };

        let text = content
            .parts
            .iter()
            .filter_map(|p| p.text.clone())
            .collect::<Vec<_>>()
            .join("\n");

        Some(Message {
            role,
            content: text,
        })
    }
}

#[async_trait]
impl CompletionProvider for VertexProvider {
    fn name(&self) -> &str {
        "vertex"
    }

    fn supported_models(&self) -> &[&str] {
        &[
            // Latest Gemini models
            "gemini-3.1-flash", // Nano Banana 2
            "gemini-3-pro",     // Nano Banana Pro
            "gemini-2.5-flash", // Original Nano Banana
            // Gemini 2.0 series
            "gemini-2.0-flash",
            "gemini-2.0-flash-exp",
            // Gemini 1.5 series
            "gemini-1.5-pro",
            "gemini-1.5-flash",
        ]
    }

    #[instrument(skip(self, request), fields(model = %request.model, provider = "vertex"))]
    async fn complete(&self, request: &CompletionRequest) -> KalpaResult<CompletionResponse> {
        info!(model = %request.model, "Sending completion request to Vertex AI");
        let (client, _) = self.auth_snapshot().await?;

        // Convert messages to Vertex format
        let contents: Vec<_> = request
            .messages
            .iter()
            .map(Self::convert_message_to_content)
            .collect();

        // Build generation config
        let generation_config = Some(vertex::types::GenerationConfig {
            temperature: request.temperature.map(f64::from),
            max_output_tokens: request.max_tokens.map(|t| t as i64),
            top_p: request.top_p.map(f64::from),
            top_k: None,
            stop_sequences: request.stop_sequences.clone().unwrap_or_default(),
            response_mime_type: None,
            response_modalities: Vec::new(),
        });

        let vertex_request = vertex::types::GenerateRequest {
            contents,
            generation_config,
            safety_settings: Vec::new(),
        };

        // Make the API call
        let response = client
            .generate_content(
                &self.project_id,
                &self.location,
                &request.model,
                &vertex_request,
            )
            .await
            .map_err(crate::http::generated_error)?;

        // Extract the response
        let candidate = response
            .candidates
            .first()
            .ok_or_else(|| KalpaError::ProviderError {
                status: 500,
                message: "No candidates in response".to_string(),
            })?;

        let content_text = candidate
            .content
            .as_ref()
            .and_then(|c| Self::convert_content_to_message(c))
            .ok_or_else(|| KalpaError::ProviderError {
                status: 500,
                message: "No content in candidate".to_string(),
            })?
            .content;

        let usage = response.usage_metadata.as_ref().map(|u| Usage {
            prompt_tokens: u.prompt_token_count.unwrap_or(0) as u32,
            completion_tokens: u.candidates_token_count.unwrap_or(0) as u32,
            total_tokens: u.total_token_count.unwrap_or(0) as u32,
            reasoning_tokens: None,
        });

        Ok(CompletionResponse {
            content: content_text,
            model: request.model.clone(),
            usage,
            finish_reason: candidate.finish_reason.clone(),
        })
    }

    async fn health_check(&self) -> KalpaResult<()> {
        // Simple health check - try to generate with minimal tokens
        let request = CompletionRequest {
            model: "gemini-2.0-flash".to_string(),
            messages: vec![Message {
                role: Role::User,
                content: "Hi".to_string(),
            }],
            max_tokens: Some(5),
            temperature: None,
            top_p: None,
            stop_sequences: None,
        };

        self.complete(&request).await?;
        Ok(())
    }
}

#[async_trait]
impl ImageGenerationProvider for VertexProvider {
    fn name(&self) -> &str {
        "vertex"
    }

    fn supported_models(&self) -> &[&str] {
        &[
            // Gemini image models (use :generateContent with responseModalities)
            "gemini-3.1-flash-image", // Nano Banana 2
            "gemini-3-pro-image",     // Nano Banana Pro
            "gemini-2.5-flash-image", // Nano Banana (original)
            // Imagen 4.0 (latest)
            "imagen-4.0-generate-001",
            // Imagen 3.0
            "imagen-3.0-generate-001",
            "imagen-3.0-generate-002",
            "imagen-3.0-fast-generate-001",
        ]
    }

    async fn generate_image(
        &self,
        request: &ImageGenerationRequest,
    ) -> KalpaResult<ImageGenerationResponse> {
        // Gemini image models use :generateContent with responseModalities
        if request.model.starts_with("gemini-") {
            return self
                .generate_image_gemini(&request.model, &request.prompt)
                .await;
        }

        // Imagen: `:predict`, with `n` and `size` honoured (or refused).
        let mut params = serde_json::Map::new();
        if let Some(n) = request.n {
            params.insert("n".into(), n.into());
        }
        if let Some(size) = &request.size {
            params.insert("size".into(), size.clone().into());
        }
        let unified = GenerationRequest {
            model: request.model.clone().into(),
            parts: vec![Part::text(request.prompt.clone())],
            params: Some(serde_json::Value::Object(params)),
            response_modalities: Some(vec![Modality::Image]),
        };
        let images = self
            .imagen(&request.model, &unified)
            .await?
            .parts
            .into_iter()
            .filter_map(|p| match p {
                Part::Image { url, b64_data, .. } => Some(GeneratedImage { url, b64_data }),
                _ => None,
            })
            .collect();

        Ok(ImageGenerationResponse {
            images,
            model: request.model.clone(),
        })
    }
}

#[async_trait]
impl VideoGenerationProvider for VertexProvider {
    fn name(&self) -> &str {
        "vertex"
    }

    fn supported_models(&self) -> &[&str] {
        &[
            // Veo 3.0
            "veo-3.0-generate",
            "veo-3.0-fast-generate-preview",
            // Veo 2.0
            "veo-2.0-generate-001",
        ]
    }

    async fn generate_video(
        &self,
        request: &VideoGenerationRequest,
    ) -> KalpaResult<VideoGenerationResponse> {
        // STEP 1: Generate request_id BEFORE sending the generation request
        let request_id = Uuid::new_v4().to_string();

        // Build video generation request using VideoPredictRequest format
        let video_instance = vertex::types::VideoInstance {
            prompt: request.prompt.clone(),
            image: None,
        };

        // STEP 2: Veo 2.0 requires a GCS storageUri with request_id for output videos
        // Extract bucket name from configured gcs_bucket
        let fallback_bucket;
        let bucket_name = if let Some(gcs_uri) = &self.gcs_bucket {
            // Parse "gs://bucket-name/path" to get "bucket-name"
            gcs_uri
                .strip_prefix("gs://")
                .and_then(|s| s.split('/').next())
                .ok_or_else(|| KalpaError::ProviderError {
                    status: 500,
                    message: format!("Invalid GCS bucket URI format: {}", gcs_uri),
                })?
        } else {
            // Fallback bucket name
            fallback_bucket = format!("{}-kalpa-videos", self.project_id);
            fallback_bucket.as_str()
        };

        // Construct storage URI with request_id
        let storage_uri = format!("gs://{}/generations/{}/", bucket_name, request_id);

        let parameters = Some(vertex::types::VideoParameters {
            sample_count: Some(1),
            aspect_ratio: None,
            storage_uri: Some(storage_uri),
        });

        let video_request = vertex::types::VideoPredictRequest {
            instances: vec![video_instance],
            parameters,
        };

        // Use predictLongRunning endpoint (required for Veo models)
        let (client, _) = self.auth_snapshot().await?;
        let response = client
            .predict_long_running(
                &self.project_id,
                &self.location,
                &request.model,
                &video_request,
            )
            .await
            .map_err(crate::http::generated_error)?;

        // Extract operation response
        let operation_response = response.into_inner();

        // Check if this is a long-running operation
        if let Some(op_name) = &operation_response.name {
            // Poll for operation completion
            let final_response = self.poll_operation(op_name).await?;

            // STEP 3: Extract video data from completed operation using request_id
            let videos = self
                .extract_videos_from_operation(&final_response, &request_id, bucket_name)
                .await?;

            Ok(VideoGenerationResponse {
                videos,
                model: request.model.clone(),
            })
        } else {
            // Immediate response (unlikely for video generation)
            return Err(KalpaError::ProviderError {
                status: 500,
                message: "Unexpected response format: expected long-running operation".to_string(),
            });
        }
    }
}

impl VertexProvider {
    /// Generate an image using a Gemini image model via :generateContent with responseModalities.
    ///
    /// Models like `gemini-3.1-flash-image` and `gemini-3-pro-image` use the standard
    /// `generateContent` endpoint but with `generationConfig.responseModalities: ["IMAGE", "TEXT"]`
    /// to produce inline base64 images in the response.
    async fn generate_image_gemini(
        &self,
        model: &str,
        prompt: &str,
    ) -> KalpaResult<ImageGenerationResponse> {
        // Build request using libgen types — same endpoint as text but with responseModalities
        let contents = vec![vertex::types::Content {
            role: Some("user".to_string()),
            parts: vec![vertex::types::Part {
                text: Some(prompt.to_string()),
                inline_data: None,
                file_data: None,
            }],
        }];

        let generation_config = Some(vertex::types::GenerationConfig {
            temperature: None,
            max_output_tokens: None,
            top_p: None,
            top_k: None,
            stop_sequences: Vec::new(),
            response_mime_type: None,
            response_modalities: vec!["IMAGE".to_string(), "TEXT".to_string()],
        });

        let vertex_request = vertex::types::GenerateRequest {
            contents,
            generation_config,
            safety_settings: Vec::new(),
        };

        // Call :generateContent via the libgen client
        let (client, _) = self.auth_snapshot().await?;
        let response = client
            .generate_content(&self.project_id, &self.location, model, &vertex_request)
            .await
            .map_err(crate::http::generated_error)?;

        // Extract images from candidates[].content.parts[].inlineData
        let mut images = Vec::new();
        for candidate in &response.candidates {
            if let Some(content) = &candidate.content {
                for part in &content.parts {
                    if let Some(data) = &part.inline_data {
                        if data.mime_type.starts_with("image/") {
                            images.push(GeneratedImage {
                                url: None,
                                b64_data: Some(data.data.clone()),
                            });
                        }
                    }
                }
            }
        }

        if images.is_empty() {
            return Err(KalpaError::ProviderError {
                status: 500,
                message: "No images returned from Gemini model response".to_string(),
            });
        }

        Ok(ImageGenerationResponse {
            images,
            model: model.to_string(),
        })
    }

    /// List objects in a GCS bucket with a given prefix using the GCS JSON REST API
    async fn list_gcs_objects(
        &self,
        bucket_name: &str,
        prefix: &str,
    ) -> KalpaResult<Vec<GcsObject>> {
        let url = format!(
            "https://storage.googleapis.com/storage/v1/b/{}/o?prefix={}",
            bucket_name, prefix
        );

        let (_, bearer_token) = self.auth_snapshot().await?;
        let response = self
            .http
            .get(&url)
            .header(
                reqwest::header::AUTHORIZATION,
                crate::http::secret_header(&format!("Bearer {bearer_token}")),
            )
            .send()
            .await
            .map_err(|e| KalpaError::ProviderError {
                status: 500,
                message: format!("Failed to list GCS objects: {}", e),
            })?;

        let response = crate::http::check_response(response, "GCS listing").await?;
        let gcs_response: GcsListResponse = crate::http::read_json(response).await?;

        Ok(gcs_response.items.unwrap_or_default())
    }

    /// Poll a long-running operation until completion
    async fn poll_operation(
        &self,
        operation_name: &str,
    ) -> KalpaResult<vertex::types::OperationResponse> {
        tokio::time::timeout(
            Duration::from_secs(600),
            self.poll_operation_inner(operation_name),
        )
        .await
        .map_err(|_| KalpaError::ProviderError {
            status: 504,
            message: "Vertex operation deadline exceeded".into(),
        })?
    }

    async fn poll_operation_inner(
        &self,
        operation_name: &str,
    ) -> KalpaResult<vertex::types::OperationResponse> {
        let max_attempts = 120;
        let poll_interval = Duration::from_secs(5);

        // Extract model name from the operation_name
        // Format: "projects/.../locations/.../publishers/.../models/{model}/operations/{uuid}"
        let model_name = operation_name
            .split("/models/")
            .nth(1)
            .and_then(|s| s.split("/operations/").next())
            .ok_or_else(|| KalpaError::ProviderError {
                status: 500,
                message: format!("Invalid operation name format: {}", operation_name),
            })?;

        for attempt in 1..=max_attempts {
            // Wait before polling
            if attempt > 1 {
                sleep(poll_interval).await;
            }

            // Veo operations use a special :fetchPredictOperation endpoint
            // This is NOT the standard LRO operations API
            let url = format!(
                "https://aiplatform.googleapis.com/v1/projects/{}/locations/{}/publishers/google/models/{}:fetchPredictOperation",
                self.project_id, self.location, model_name
            );

            // The request body must contain only the operation name
            // The GCS URI is already in the response since we passed storageUri in the initial request
            let body = serde_json::json!({
                "operationName": operation_name
            });

            let (_, bearer_token) = self.auth_snapshot().await?;
            let http_response = self
                .http
                .post(&url)
                .header(
                    reqwest::header::AUTHORIZATION,
                    crate::http::secret_header(&format!("Bearer {bearer_token}")),
                )
                .header("Content-Type", "application/json")
                .json(&body)
                .send()
                .await
                .map_err(|e| KalpaError::ProviderError {
                    status: 500,
                    message: format!("Failed to send poll request: {}", e),
                })?;

            let response = crate::http::check_response(http_response, "Vertex operation").await?;
            let operation_response: vertex::types::OperationResponse =
                crate::http::read_json(response).await?;

            // Check if operation is done
            if operation_response.done.unwrap_or(false) {
                // Check for errors
                if let Some(error) = &operation_response.error {
                    return Err(KalpaError::ProviderError {
                        status: error.code.unwrap_or(500) as u16,
                        message: format!(
                            "Video generation failed: {}",
                            error.message.as_deref().unwrap_or("Unknown error")
                        ),
                    });
                }

                return Ok(operation_response);
            }
        }

        Err(KalpaError::ProviderError {
            status: 408,
            message: "Video generation timed out after 10 minutes".to_string(),
        })
    }

    /// Extract videos from operation response or GCS bucket using request_id
    async fn extract_videos_from_operation(
        &self,
        response: &vertex::types::OperationResponse,
        request_id: &str,
        bucket_name: &str,
    ) -> KalpaResult<Vec<GeneratedVideo>> {
        // Parse the response as raw JSON to handle the nested structure
        let response_json =
            serde_json::to_value(response).map_err(|e| KalpaError::ProviderError {
                status: 500,
                message: format!("Failed to serialize response: {}", e),
            })?;

        // Try to extract GCS URIs from response.generateVideoResponse.generatedSamples[].video.uri
        if let Some(response_obj) = response_json.get("response") {
            // Check for generateVideoResponse (Veo 2.0 format)
            if let Some(video_response) = response_obj.get("generateVideoResponse") {
                if let Some(samples) = video_response
                    .get("generatedSamples")
                    .and_then(|s| s.as_array())
                {
                    let videos: Vec<GeneratedVideo> = samples
                        .iter()
                        .filter_map(|sample| {
                            sample
                                .get("video")
                                .and_then(|v| v.get("uri"))
                                .and_then(|u| u.as_str())
                                .map(|uri| GeneratedVideo {
                                    url: uri.to_string(),
                                })
                        })
                        .collect();

                    if !videos.is_empty() {
                        return Ok(videos);
                    }
                }
            }

            // Fall back to checking predictions (older format or imagen)
            if let Some(predictions) = response
                .response
                .get("predictions")
                .and_then(|value| value.as_array())
            {
                let videos: Vec<_> = predictions
                    .iter()
                    .filter_map(|prediction| {
                        prediction
                            .get("bytesBase64Encoded")
                            .and_then(|value| value.as_str())
                            .map(|data| GeneratedVideo {
                                url: format!("data:video/mp4;base64,{data}"),
                            })
                    })
                    .collect();
                if !videos.is_empty() {
                    return Ok(videos);
                }
            }
        }

        // Response is empty - list GCS bucket using request_id to find the generated video
        let prefix = format!("generations/{}/", request_id);
        let objects = self.list_gcs_objects(bucket_name, &prefix).await?;

        // Filter for .mp4 files and find the most recently created one
        let video = objects
            .into_iter()
            .filter(|obj| obj.name.ends_with(".mp4"))
            .max_by_key(|obj| obj.time_created.clone())
            .ok_or_else(|| KalpaError::ProviderError {
                status: 500,
                message: format!("No video files found in GCS with prefix: {}", prefix),
            })?;

        let video_uri = format!("gs://{}/{}", bucket_name, video.name);

        Ok(vec![GeneratedVideo { url: video_uri }])
    }
}

/// GCS list response structure
#[derive(Debug, serde::Deserialize)]
struct GcsListResponse {
    items: Option<Vec<GcsObject>>,
}

/// GCS object metadata
#[derive(Debug, serde::Deserialize)]
struct GcsObject {
    name: String,
    #[serde(rename = "timeCreated")]
    time_created: String,
}

// ─── Unified GenerationProvider ──────────────────────────────────────────────
//
// Routes by model family: Imagen (`imagen-*`) → image `:predict` (b64 parts);
// otherwise Gemini text via `generateContent` → text parts. Both are
// synchronous from the caller's view. Veo (video) stays on the legacy
// VideoGenerationProvider for now.

#[async_trait]
impl GenerationProvider for VertexProvider {
    fn name(&self) -> &str {
        "vertex"
    }

    async fn submit(&self, request: &GenerationRequest) -> KalpaResult<SubmitOutcome> {
        let model = request.model.split().1.to_string();
        let wants = |m: Modality| {
            request
                .response_modalities
                .as_ref()
                .is_some_and(|all| all.contains(&m))
        };

        // An Omni model: one call to the Interactions API, served only at
        // the `global` location, the video returned in the reply (a
        // reference would need a storage bucket to be delivered to).
        if model.starts_with("gemini-omni") {
            let host = self
                .base_url
                .as_deref()
                .unwrap_or("https://aiplatform.googleapis.com");
            let url = format!(
                "{host}/v1beta1/projects/{}/locations/global/interactions",
                self.project_id
            );
            // One call that runs for minutes: a 5xx or a broken connection
            // may come while the video is being made, or after.
            let interaction = self
                .post_json(url, &gemini::omni_body(&model, request, false)?)
                .await
                .map_err(|e| e.after_long_generation("vertex", &model))?;
            let part = match gemini::omni_result("vertex", &model, &interaction, false)? {
                (mime, gemini::OmniVideo::Data(data)) => Part::Video {
                    url: format!("data:{mime};base64,{data}"),
                    mime: Some(mime),
                },
                (mime, gemini::OmniVideo::Uri(uri)) => Part::Video {
                    url: uri,
                    mime: Some(mime),
                },
            };
            let response = GenerationResponse {
                model,
                parts: vec![part],
                usage: Some(gemini::omni_usage(&interaction, request.params.as_ref())),
            };
            return Ok(match interaction["id"].as_str() {
                Some(id) => SubmitOutcome::SyncWithId {
                    response,
                    provider_request_id: id.to_string(),
                },
                None => SubmitOutcome::Sync(response),
            });
        }

        // Veo: a long-running operation, polled by `poll`.
        if gemini::is_veo(&model) || wants(Modality::Video) {
            let url = self.model_url(&self.video_location, &model, "predictLongRunning");
            let operation = self.post_json(url, &gemini::veo_body(request)?).await?;
            let name = operation["name"].as_str().unwrap_or_default();
            // Vertex answered 200: the operation is running. A name that
            // cannot be used is not a refusal the caller may resubmit after.
            let name = operation_name(name)
                .map_err(|e| KalpaError::submit_outcome_unknown("vertex", &model, e))?;
            return Ok(SubmitOutcome::Async(JobHandle {
                provider_request_id: name.to_string(),
                poll_url: None,
                response_url: None,
            }));
        }

        // A Gemini image model ("Nano Banana"): images in and out through
        // `generateContent`, the same shape the Gemini API speaks.
        if model.starts_with("gemini") && (wants(Modality::Image) || model.contains("image")) {
            use futures_util::StreamExt;
            let body = gemini::generate_content_body(request)?;
            let url = self.model_url(&self.location, &model, "generateContent");
            // One image per call, a few at a time.
            let calls = gemini::image_count(request)?;
            let results = futures_util::stream::iter(0..calls)
                .map(|_| async {
                    self.post_json(url.clone(), &body).await.and_then(|v| {
                        gemini::parse_generate_content(&model, wants(Modality::Image), v)
                    })
                })
                // In request order (`buffered`, not `buffer_unordered`).
                .buffered(IMAGE_CALLS_AT_ONCE)
                .collect::<Vec<_>>()
                .await;
            return Ok(SubmitOutcome::Sync(gemini::merge_images(results)?));
        }

        if model.contains("imagen") {
            return Ok(SubmitOutcome::Sync(self.imagen(&model, request).await?));
        }

        crate::params::plain_images_only(request, &model)?;
        let prompt = request.text_prompt()?;
        {
            let comp_req = CompletionRequest {
                model: model.clone(),
                messages: vec![Message {
                    role: Role::User,
                    content: prompt,
                }],
                max_tokens: None,
                temperature: None,
                top_p: None,
                stop_sequences: None,
            };
            let resp = self.complete(&comp_req).await?;
            Ok(SubmitOutcome::Sync(GenerationResponse {
                model,
                parts: vec![Part::Text { text: resp.content }],
                usage: resp.usage,
            }))
        }
    }

    async fn poll(&self, handle: &JobHandle) -> KalpaResult<PollStatus> {
        let name = vertex_operation(&handle.provider_request_id)?;
        let model = name
            .split("/models/")
            .nth(1)
            .and_then(|rest| rest.split("/operations/").next())
            .ok_or_else(invalid_operation)?;
        // Veo operations answer at `:fetchPredictOperation`, not the LRO
        // API, in the location the operation names (a resumed job may have
        // been started by a provider configured for another region).
        let location = operation_location(name).unwrap_or(&self.video_location);
        let url = self.model_url(location, model, "fetchPredictOperation");
        let operation = self
            .post_json(url, &serde_json::json!({"operationName": name}))
            .await?;
        let part = match gemini::veo_state(&operation) {
            gemini::VeoState::Running => return Ok(PollStatus::InProgress),
            gemini::VeoState::Failed(reason) => return Ok(PollStatus::Failed(reason)),
            gemini::VeoState::Inline { mime, data } => Part::Video {
                url: format!("data:{mime};base64,{data}"),
                mime: Some(mime),
            },
            // Only when a `storageUri` was asked for: the caller reads the bucket.
            gemini::VeoState::Uri(uri) => Part::Video {
                url: uri,
                mime: Some("video/mp4".into()),
            },
        };
        Ok(PollStatus::Completed(GenerationResponse {
            model: model.to_string(),
            parts: vec![part],
            usage: None,
        }))
    }

    /// Cancel a Veo operation through the long-running-operations API
    /// (`POST v1/{operation}:cancel`). Vertex documents no cancel for Veo
    /// in particular; whatever it answers is passed on (an error when it
    /// refuses), never assumed. Cancelling is best effort: an operation
    /// already rendering may still finish and be billed.
    async fn cancel(&self, handle: &JobHandle) -> KalpaResult<()> {
        let name = vertex_operation(&handle.provider_request_id)?;
        let location = operation_location(name).unwrap_or(&self.video_location);
        let host = match &self.base_url {
            Some(base) => base.clone(),
            None if location == "global" => "https://aiplatform.googleapis.com".into(),
            None => format!("https://{location}-aiplatform.googleapis.com"),
        };
        self.post_json(format!("{host}/v1/{name}:cancel"), &serde_json::json!({}))
            .await
            .map(|_| ())
    }

    fn validate(&self, request: &GenerationRequest) -> KalpaResult<AppliedParams> {
        let model = request.model.split().1;
        let wants = |m: Modality| {
            request
                .response_modalities
                .as_ref()
                .is_some_and(|all| all.contains(&m))
        };
        Ok(if model.starts_with("gemini-omni") {
            gemini::omni_applied(&gemini::omni_body(model, request, false)?)
        } else if gemini::is_veo(model) || wants(Modality::Video) {
            gemini::veo_applied(&gemini::veo_body(request)?)
        } else if model.starts_with("gemini") && (wants(Modality::Image) || model.contains("image"))
        {
            let body = gemini::generate_content_body(request)?;
            gemini::image_applied(&body, Some(gemini::image_count(request)? as u32))
        } else if model.contains("imagen") {
            let (body, n) = imagen_body(request)?;
            AppliedParams::read(
                &body,
                &["parameters.aspectRatio"],
                &["parameters.sampleImageSize"],
                Some(n),
            )
        } else {
            crate::params::plain_images_only(request, model)?;
            AppliedParams::default()
        })
    }
}

/// Why a request could not get an access token. Nothing was sent to Vertex
/// yet, so it is never a transport error that could read as "the request
/// may have been taken up": the OAuth server refusing the credentials is
/// [`KalpaError::Auth`] (and a bad configuration stays `Config`), anything
/// else (the token server down, slow, unreachable) a 503 that may pass, so
/// the caller can fail over or retry.
fn token_mint_failure(error: KalpaError) -> KalpaError {
    match error {
        KalpaError::Auth(message) => KalpaError::Auth(crate::http::scrub(&format!(
            "Vertex AI access token could not be minted: {message}"
        ))),
        error @ KalpaError::Config(_) => error,
        other => KalpaError::ProviderError {
            status: 503,
            message: crate::http::scrub(&format!(
                "Vertex AI access token could not be minted (nothing was sent): {other}"
            )),
        },
    }
}

/// The location an operation name is in (`projects/p/locations/{l}/…`).
fn operation_location(name: &str) -> Option<&str> {
    let rest = name.split("/locations/").nth(1)?;
    rest.split('/').next().filter(|l| !l.is_empty())
}

/// The handle of a Veo operation, or a clear refusal for anything else (an
/// Omni interaction is answered in one call, and has nothing to resume).
fn vertex_operation(id: &str) -> KalpaResult<&str> {
    if !id.starts_with("projects/") {
        return Err(KalpaError::Other(
            "vertex: only a Veo operation can be resumed or cancelled".into(),
        ));
    }
    operation_name(id)
}

/// The most Gemini image calls one request runs at once.
const IMAGE_CALLS_AT_ONCE: usize = 4;

/// The most images Imagen makes per request.
const IMAGEN_MAX_IMAGES: u32 = 4;

/// The `:predict` body for Imagen. `params`: `n` (1–4, `sampleCount`),
/// `aspect_ratio` (one of Imagen's five ratios, else refused) or `size`
/// (the nearest of them), `image_size` (Imagen 4: `1K` or `2K`, else 2K
/// for a size over 1536 px; Imagen 3: 1K only), `negative_prompt`.
/// Imagen's generate models take no input image: one is refused, not
/// dropped.
fn imagen_body(request: &GenerationRequest) -> KalpaResult<(serde_json::Value, u32)> {
    use crate::params;
    let model = request.model.split().1;
    params::plain_images_only(request, model)?;
    if let Some(part) = request
        .parts
        .iter()
        .find(|p| !matches!(p, Part::Text { .. }))
    {
        let kind = match part {
            Part::Image { .. } => "image",
            Part::Video { .. } => "video",
            Part::Audio { .. } => "audio",
            _ => "input",
        };
        return Err(KalpaError::unsupported(
            kind,
            format!("{model} takes a text prompt only (no reference or input images); use a Gemini image model to work from images"),
            &["text"],
        ));
    }
    let params = request.params.as_ref();
    let n = params::count(params, IMAGEN_MAX_IMAGES)?;
    let mut parameters = serde_json::json!({"sampleCount": n, "includeRaiReason": true});
    if let Some(ratio) = params::aspect_ratio(params, params::IMAGEN_RATIOS)? {
        parameters["aspectRatio"] = ratio.into();
    }
    // Only Imagen 4 takes an output size; Imagen 3 makes 1K.
    let sizes: &[&str] = if model.starts_with("imagen-4") {
        &["1K", "2K"]
    } else {
        &["1K"]
    };
    if let Some(named) = params::str_param(params, &["image_size", "imageSize"])? {
        let size = sizes
            .iter()
            .find(|s| s.eq_ignore_ascii_case(named))
            .ok_or_else(|| {
                KalpaError::unsupported(
                    "image_size",
                    format!("{named} is not offered by {model}"),
                    sizes,
                )
            })?;
        if sizes.len() > 1 {
            parameters["sampleImageSize"] = (*size).into();
        }
    } else if let Some((w, h)) = params::size(params)? {
        // A size is a hint: 2K for a larger one where the model makes it.
        if w.max(h) > 1536 && sizes.contains(&"2K") {
            parameters["sampleImageSize"] = "2K".into();
        }
    }
    if let Some(negative) = params::str_param(params, &["negative_prompt", "negativePrompt"])? {
        parameters["negativePrompt"] = negative.into();
    }
    let body = serde_json::json!({
        "instances": [{"prompt": request.text_prompt()?}],
        "parameters": parameters,
    });
    Ok((body, n))
}

/// An Imagen reply: its images, or why there are none. Fewer images than
/// asked for (the rest withheld by the safety filters) is
/// [`KalpaError::Partial`], carrying the ones that were made.
fn parse_imagen(
    model: &str,
    requested: u32,
    reply: serde_json::Value,
) -> KalpaResult<GenerationResponse> {
    let predictions = reply["predictions"].as_array().cloned().unwrap_or_default();
    let parts: Vec<Part> = predictions
        .iter()
        .filter_map(|p| {
            Some(Part::Image {
                url: None,
                b64_data: Some(p["bytesBase64Encoded"].as_str()?.to_string()),
                mime: Some(p["mimeType"].as_str().unwrap_or("image/png").to_string()),
            })
        })
        .collect();
    let filtered = predictions
        .iter()
        .find_map(|p| p["raiFilteredReason"].as_str())
        .map(crate::http::scrub);
    let delivered = parts.len() as u32;
    if delivered == 0 {
        return Err(match filtered {
            Some(reason) => {
                KalpaError::ContentPolicy(format!("vertex: imagen withheld the image: {reason}"))
            }
            None => KalpaError::ProviderError {
                status: 502,
                message: "vertex: imagen returned no image".into(),
            },
        });
    }
    let response = GenerationResponse {
        model: model.to_string(),
        parts,
        usage: None,
    };
    if delivered < requested {
        return Err(KalpaError::Partial {
            response: Box::new(response),
            requested,
            delivered,
            reason: filtered.unwrap_or_else(|| "imagen returned fewer images".into()),
        });
    }
    Ok(response)
}

impl VertexProvider {
    /// Imagen through `:predict`, with Vertex's own error message kept.
    async fn imagen(
        &self,
        model: &str,
        request: &GenerationRequest,
    ) -> KalpaResult<GenerationResponse> {
        let (body, n) = imagen_body(request)?;
        let url = self.model_url(&self.location, model, "predict");
        let reply = self.post_json(url, &body).await?;
        parse_imagen(model, n, reply)
    }
}

/// Veo is served in a region, never at `global`.
fn video_location(location: &str) -> String {
    match location.trim() {
        "" | "global" => "us-central1".to_string(),
        region => region.to_string(),
    }
}

fn invalid_operation() -> KalpaError {
    KalpaError::ProviderError {
        status: 502,
        message: "vertex returned an invalid operation name".into(),
    }
}

/// An operation name sent back to Vertex: `projects/…/models/…/operations/…`.
fn operation_name(name: &str) -> KalpaResult<&str> {
    let ok = name.starts_with("projects/")
        && !name.contains("..")
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "_-./".contains(c));
    ok.then_some(name).ok_or_else(invalid_operation)
}

#[cfg(test)]
mod auth_tests {
    use super::*;

    fn invalid_service_account() -> ServiceAccount {
        ServiceAccount {
            account_type: "service_account".into(),
            project_id: "test-project".into(),
            private_key_id: "test-key-id".into(),
            private_key: "not-a-private-key".into(),
            client_email: "test@example.invalid".into(),
            client_id: "test-client".into(),
            auth_uri: String::new(),
            token_uri: "https://untrusted.example/token".into(),
        }
    }

    #[tokio::test]
    async fn fresh_service_account_token_is_reused_by_concurrent_callers() {
        let mut provider = VertexProvider::new(
            "cached-token".into(),
            "test-project".into(),
            "global".into(),
            None,
        );
        provider.service_account = Some(invalid_service_account());
        let (first, second) = tokio::join!(provider.access_token(), provider.access_token());
        assert_eq!(first.unwrap(), "cached-token");
        assert_eq!(second.unwrap(), "cached-token");
        assert_eq!(provider.project_id(), "test-project");
    }

    #[tokio::test]
    async fn failed_refresh_does_not_replace_cached_token() {
        let mut provider = VertexProvider::new(
            "cached-token".into(),
            "test-project".into(),
            "global".into(),
            None,
        );
        provider.service_account = Some(invalid_service_account());
        provider.auth.lock().await.token.expires_at = SystemTime::UNIX_EPOCH;
        assert!(provider.access_token().await.is_err());
        assert_eq!(
            provider.auth.lock().await.token.access_token,
            "cached-token"
        );
    }

    #[tokio::test]
    async fn a_refresh_that_fails_early_leaves_the_working_token_serving() {
        let mut provider = VertexProvider::new(
            "cached-token".into(),
            "test-project".into(),
            "global".into(),
            None,
        );
        provider.service_account = Some(invalid_service_account());
        // Two minutes left: inside the refresh window, not yet expired.
        provider.auth.lock().await.token.expires_at = SystemTime::now() + Duration::from_secs(120);
        assert_eq!(provider.access_token().await.unwrap(), "cached-token");
        assert!(provider.auth.lock().await.refresh_failed_at.is_some());
        // And it is not hammered: the next call does not try again at once.
        let failed_at = provider.auth.lock().await.refresh_failed_at;
        assert_eq!(provider.access_token().await.unwrap(), "cached-token");
        assert_eq!(provider.auth.lock().await.refresh_failed_at, failed_at);
        // A token just minted is not replaced because one request was refused.
        assert!(!provider.refresh_token().await);
    }

    #[tokio::test]
    async fn an_omni_video_on_vertex_is_one_interaction_with_the_bytes_inline() {
        use wiremock::matchers::{body_partial_json, header, method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};
        let server = MockServer::start().await;
        // The live shape (2026-11-21): thinking and video tokens apart.
        Mock::given(method("POST"))
            .and(path("/v1beta1/projects/test-project/locations/global/interactions"))
            .and(header("authorization", "Bearer cached-token"))
            .and(body_partial_json(serde_json::json!({
                "model": "gemini-omni-1.2-flash",
                "response_format": {"type": "video", "resolution": "360p", "duration": "3s"},
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "status": "completed",
                "steps": [{"type": "thought"}, {"type": "model_output", "content": [
                    {"type": "video", "mime_type": "video/mp4", "data": "bXA0IQ=="},
                ]}],
                "usage": {"total_input_tokens": 14, "total_output_tokens": 5793, "total_thought_tokens": 593},
            })))
            .expect(1)
            .mount(&server)
            .await;
        let provider = VertexProvider::new(
            "cached-token".into(),
            "test-project".into(),
            "us-central1".into(),
            None,
        )
        .with_base_url(&server.uri());
        let request = GenerationRequest {
            model: "gemini-omni-1.2-flash".into(),
            parts: vec![Part::text("waves")],
            params: Some(serde_json::json!({"seconds": "3", "size": "640x360"})),
            response_modalities: Some(vec![Modality::Video]),
        };
        let SubmitOutcome::Sync(response) = provider.submit(&request).await.unwrap() else {
            panic!("expected a synchronous reply")
        };
        assert!(matches!(
            &response.parts[0],
            Part::Video { url, .. } if url == "data:video/mp4;base64,bXA0IQ=="
        ));
        let usage = response.usage.unwrap();
        assert_eq!(
            (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.reasoning_tokens
            ),
            (14, 6386, Some(593))
        );
        // No reference delivery: Vertex would need a bucket for it.
        let sent: serde_json::Value = server.received_requests().await.unwrap()[0]
            .body_json()
            .unwrap();
        assert!(sent["response_format"].get("delivery").is_none());
    }
}

#[cfg(test)]
mod media_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_token_that_cannot_be_minted_is_auth_only_when_refused() {
        let refused = token_mint_failure(KalpaError::Auth("invalid_grant".into()));
        assert!(matches!(refused, KalpaError::Auth(_)), "{refused:?}");
        // The token server being down is not a key problem: a 503 that may
        // pass, safe to resubmit or fail over.
        let down = token_mint_failure(KalpaError::ProviderError {
            status: 503,
            message: "OAuth token exchange failed (502)".into(),
        });
        assert!(
            matches!(down, KalpaError::ProviderError { status: 503, .. }),
            "{down:?}"
        );
        assert!(down.is_safe_to_resubmit());
        let built = reqwest::Client::new().get("not a url").build().unwrap_err();
        let unreachable = token_mint_failure(KalpaError::Http(built));
        assert!(
            matches!(unreachable, KalpaError::ProviderError { status: 503, .. }),
            "{unreachable:?}"
        );
        assert!(unreachable.is_safe_to_resubmit());
        // Never read as "may have been sent", even by the Omni path.
        assert!(matches!(
            unreachable.after_long_generation("vertex", "omni"),
            KalpaError::ProviderError { status: 503, .. }
        ));
    }

    #[test]
    fn an_operation_is_reached_in_its_own_location() {
        assert_eq!(
            operation_location(
                "projects/p/locations/europe-west4/publishers/google/models/veo/operations/1"
            ),
            Some("europe-west4")
        );
        assert_eq!(operation_location("projects/p/operations/1"), None);
    }

    fn imagen(model: &str, params: serde_json::Value) -> GenerationRequest {
        GenerationRequest {
            model: model.into(),
            parts: vec![Part::text("a fox")],
            params: Some(params),
            response_modalities: Some(vec![Modality::Image]),
        }
    }

    #[test]
    fn imagen_3_is_never_sent_an_output_size() {
        let (body, _) = imagen_body(&imagen(
            "imagen-3.0-generate-002",
            json!({"size": "2048x2048"}),
        ))
        .unwrap();
        assert!(
            body["parameters"].get("sampleImageSize").is_none(),
            "{body}"
        );
        assert!(matches!(
            imagen_body(&imagen(
                "imagen-3.0-generate-002",
                json!({"image_size": "2K"})
            )),
            Err(KalpaError::UnsupportedParameter { .. })
        ));
        // Imagen 4: a size over 2K is a hint for its largest, not a refusal;
        // a gpt-image size is the nearest of its ratios.
        let (body, _) = imagen_body(&imagen(
            "imagen-4.0-generate-001",
            json!({"size": "1536x1024"}),
        ))
        .unwrap();
        assert_eq!(body["parameters"]["aspectRatio"], "4:3");
        let (body, _) = imagen_body(&imagen(
            "imagen-4.0-generate-001",
            json!({"size": "4096x4096"}),
        ))
        .unwrap();
        assert_eq!(body["parameters"]["sampleImageSize"], "2K");
    }
}

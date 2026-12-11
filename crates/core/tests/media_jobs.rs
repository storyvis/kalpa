//! Accepted media jobs and media parameters, end to end through the
//! dispatcher against mocked Google endpoints (no real provider is called).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use kalpa_core::generation::{GenerationRequest, Modality, Part};
use kalpa_core::providers::{GeminiProvider, VertexProvider};
use kalpa_core::{
    AcceptedJob, AimdConfig, Binding, Dispatcher, GenerationProvider, KalpaError, LimiterRegistry,
    ModelInfo, Registry,
};
use serde_json::{json, Value};
use wiremock::matchers::{body_partial_json, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const PROJECT: &str = "test-project";
const VEO: &str = "veo-3.1-generate-001";
const OPERATION: &str =
    "projects/test-project/locations/us-central1/publishers/google/models/veo-3.1-generate-001/operations/op-1";

fn model(slug: &str, provider: &str, provider_slug: &str, region: Option<&str>) -> ModelInfo {
    ModelInfo {
        slug: slug.into(),
        display_name: slug.into(),
        supported_gen_types: vec![],
        input_modalities: vec![Modality::Text, Modality::Image],
        output_modalities: vec![Modality::Image, Modality::Video],
        bindings: vec![Binding {
            provider: provider.into(),
            provider_slug: provider_slug.into(),
            region: region.map(str::to_string),
            async_only: false,
            priority: 0,
        }],
    }
}

fn dispatcher(server: &MockServer) -> Dispatcher {
    let registry = Registry::new(vec![
        model("veo", "vertex", VEO, Some("us-central1")),
        model("imagen", "vertex", "imagen-4.0-generate-001", None),
        model("omni", "gemini", "gemini-omni-1.2-flash", None),
        model("nano", "gemini", "gemini-3.1-flash-image", None),
        model("veo-on-gemini", "gemini", "veo-3.1-generate-preview", None),
        model(
            "imagen-on-gemini",
            "gemini",
            "imagen-4.0-generate-001",
            None,
        ),
    ]);
    let vertex = VertexProvider::new("token".into(), PROJECT.into(), "us-central1".into(), None)
        .with_base_url(&server.uri());
    let gemini =
        GeminiProvider::new("key".into()).with_base_url(&format!("{}/v1beta", server.uri()));
    let mut providers: HashMap<String, Arc<dyn GenerationProvider>> = HashMap::new();
    providers.insert("vertex".into(), Arc::new(vertex));
    providers.insert("gemini".into(), Arc::new(gemini));
    Dispatcher::new(
        registry,
        providers,
        Arc::new(LimiterRegistry::new(AimdConfig::default(), HashMap::new())),
    )
    .with_poll_interval(Duration::from_millis(10))
}

fn video(model: &str, params: Value) -> GenerationRequest {
    GenerationRequest {
        model: model.into(),
        parts: vec![Part::text("a wave")],
        params: Some(params),
        response_modalities: Some(vec![Modality::Video]),
    }
}

fn veo_path(method: &str) -> String {
    format!("/v1/projects/{PROJECT}/locations/us-central1/publishers/google/models/{VEO}:{method}")
}

async fn mount_veo_submit(server: &MockServer, expect: u64) {
    Mock::given(method("POST"))
        .and(path(veo_path("predictLongRunning")))
        .and(header("authorization", "Bearer token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"name": OPERATION})))
        .expect(expect)
        .mount(server)
        .await;
}

fn veo_done() -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "name": OPERATION, "done": true,
        "response": {"videos": [{"bytesBase64Encoded": "bXA0IQ==", "mimeType": "video/mp4"}]},
    }))
}

fn google_error(code: u16) -> ResponseTemplate {
    ResponseTemplate::new(code)
        .set_body_json(json!({"error": {"code": code, "message": "backend error"}}))
}

#[tokio::test]
async fn a_veo_safety_refusal_is_a_content_policy_error_with_its_reason() {
    let server = MockServer::start().await;
    mount_veo_submit(&server, 1).await;
    Mock::given(path(veo_path("fetchPredictOperation")))
        .and(body_partial_json(json!({"operationName": OPERATION})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "name": OPERATION, "done": true,
            "response": {"raiMediaFilteredCount": 1, "raiMediaFilteredReasons": ["The video depicts violence."]},
        })))
        .mount(&server)
        .await;
    let error = dispatcher(&server)
        .generate(&video("veo", json!({"aspect_ratio": "16:9"})))
        .await
        .unwrap_err();
    assert!(
        matches!(&error, KalpaError::ContentPolicy(m) if m.contains("The video depicts violence")),
        "{error:?}"
    );
    assert!(!kalpa_core::is_retryable(&error));
    assert_eq!(error.status(), Some(400));
}

#[tokio::test]
async fn a_veo_operation_error_keeps_its_google_code() {
    let server = MockServer::start().await;
    mount_veo_submit(&server, 1).await;
    Mock::given(path(veo_path("fetchPredictOperation")))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "name": OPERATION, "done": true,
            "error": {"code": 3, "message": "durationSeconds must be one of 4, 6, 8"},
        })))
        .mount(&server)
        .await;
    let error = dispatcher(&server)
        .generate(&video("veo", json!({"seconds": 5})))
        .await
        .unwrap_err();
    assert!(
        matches!(&error, KalpaError::ProviderError { status: 400, message } if message.contains("durationSeconds")),
        "{error:?}"
    );
}

#[tokio::test]
async fn transient_poll_failures_do_not_resubmit_the_video() {
    let server = MockServer::start().await;
    mount_veo_submit(&server, 1).await;
    Mock::given(path(veo_path("fetchPredictOperation")))
        .respond_with(google_error(500))
        .up_to_n_times(2)
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(path(veo_path("fetchPredictOperation")))
        .respond_with(veo_done())
        .with_priority(2)
        .mount(&server)
        .await;
    let output = dispatcher(&server)
        .generate_with(&video("veo", json!({"size": "1280x720"})), |_| async {})
        .await
        .unwrap();
    assert!(
        matches!(&output.response.parts[0], Part::Video { url, .. } if url == "data:video/mp4;base64,bXA0IQ==")
    );
    assert_eq!(output.provider_request_id.as_deref(), Some(OPERATION));
    // The size became exactly what Veo was sent.
    let submit: Value = server
        .received_requests()
        .await
        .unwrap()
        .iter()
        .find(|r| r.url.path().ends_with(":predictLongRunning"))
        .unwrap()
        .body_json()
        .unwrap();
    assert_eq!(
        submit["parameters"],
        json!({"aspectRatio": "16:9", "resolution": "720p"})
    );
}

#[tokio::test]
async fn a_lost_poll_is_the_job_and_resuming_it_submits_nothing() {
    let server = MockServer::start().await;
    mount_veo_submit(&server, 1).await;
    Mock::given(path(veo_path("fetchPredictOperation")))
        .respond_with(google_error(500))
        .up_to_n_times(2)
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(path(veo_path("fetchPredictOperation")))
        .respond_with(veo_done())
        .with_priority(2)
        .mount(&server)
        .await;
    // Cancelling abandoned jobs stays on: a job whose polls failed is not
    // abandoned, it is handed back (no cancel is mounted; one would 404).
    let dispatcher = dispatcher(&server).with_poll_failure_budget(1);
    let stored = std::sync::Mutex::new(None);
    let error = dispatcher
        .generate_with(&video("veo", json!({})), |job| {
            let stored = &stored;
            async move { *stored.lock().unwrap() = Some(serde_json::to_string(&job).unwrap()) }
        })
        .await
        .unwrap_err();
    assert!(
        matches!(
            &error,
            KalpaError::AfterAcceptance {
                cancel_requested: false,
                ..
            }
        ),
        "{error:?}"
    );
    let job = error.accepted_job().cloned().expect("the job, to resume");
    assert!(!error.is_safe_to_resubmit());
    assert_eq!(job.provider, "vertex");
    assert_eq!(job.provider_slug, VEO);
    assert_eq!(job.region.as_deref(), Some("us-central1"));
    assert_eq!(job.handle.provider_request_id, OPERATION);
    let from_hook: AcceptedJob =
        serde_json::from_str(&stored.lock().unwrap().take().unwrap()).unwrap();
    assert_eq!(from_hook, job);

    let output = dispatcher.resume(&job).await.unwrap();
    assert!(matches!(&output.response.parts[0], Part::Video { .. }));
    // `expect(1)` on the submit is verified when the server drops.
}

#[tokio::test]
async fn cancelling_a_veo_job_asks_the_operations_api() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!("/v1/{OPERATION}:cancel")))
        .and(header("authorization", "Bearer token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .expect(1)
        .mount(&server)
        .await;
    let job = AcceptedJob {
        provider: "vertex".into(),
        provider_slug: VEO.into(),
        region: Some("us-central1".into()),
        handle: kalpa_core::JobHandle {
            provider_request_id: OPERATION.into(),
            poll_url: None,
            response_url: None,
        },
        expected_outputs: None,
        applied: Default::default(),
    };
    dispatcher(&server).cancel(&job).await.unwrap();
}

#[tokio::test]
async fn a_cancel_vertex_refuses_is_an_error_not_a_pretend_success() {
    let server = MockServer::start().await;
    Mock::given(path(format!("/v1/{OPERATION}:cancel")))
        .respond_with(ResponseTemplate::new(501).set_body_json(
            json!({"error": {"code": 12, "message": "Operation cancellation is not supported", "status": "UNIMPLEMENTED"}}),
        ))
        .mount(&server)
        .await;
    let job = AcceptedJob {
        provider: "vertex".into(),
        provider_slug: VEO.into(),
        region: None,
        handle: kalpa_core::JobHandle {
            provider_request_id: OPERATION.into(),
            poll_url: None,
            response_url: None,
        },
        expected_outputs: None,
        applied: Default::default(),
    };
    let error = dispatcher(&server).cancel(&job).await.unwrap_err();
    assert!(error.to_string().contains("not supported"), "{error}");
}

#[tokio::test]
async fn an_unsupported_video_ratio_is_refused_before_anything_is_sent() {
    let server = MockServer::start().await;
    let d = dispatcher(&server);
    for (model, params, param) in [
        ("veo", json!({"aspect_ratio": "2.39:1"}), "aspect_ratio"),
        ("veo", json!({"resolution": "8k"}), "resolution"),
        ("omni", json!({"aspect_ratio": "2.39:1"}), "aspect_ratio"),
        ("omni", json!({"seconds": 20}), "seconds"),
        (
            "omni",
            json!({"negative_prompt": "blur"}),
            "negative_prompt",
        ),
    ] {
        let error = d.generate(&video(model, params.clone())).await.unwrap_err();
        assert!(
            matches!(&error, KalpaError::UnsupportedParameter { param: p, .. } if p == param),
            "{model} {params}: {error:?}"
        );
        assert!(error.is_safe_to_resubmit());
    }
    // An Omni input it cannot take is refused, not dropped.
    let mut with_video = video("omni", json!({}));
    with_video.parts.push(Part::Video {
        url: "https://example.com/clip.mp4".into(),
        mime: None,
    });
    let error = d.generate(&with_video).await.unwrap_err();
    assert!(
        matches!(&error, KalpaError::UnsupportedParameter { param, .. } if param == "video"),
        "{error:?}"
    );
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn veo_and_imagen_are_not_sent_to_the_gemini_api() {
    let server = MockServer::start().await;
    let d = dispatcher(&server);
    for model in ["veo-on-gemini", "imagen-on-gemini"] {
        let error = d.generate(&video(model, json!({}))).await.unwrap_err();
        assert!(
            matches!(&error, KalpaError::ProviderError { status: 404, message } if message.contains("not served by the Gemini API")),
            "{error:?}"
        );
    }
    assert!(server.received_requests().await.unwrap().is_empty());
}

fn omni_reply(file: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "id": "v1_abc", "status": "completed",
        "steps": [{"type": "model_output", "content": [
            {"type": "video", "mime_type": "video/mp4", "uri": file},
        ]}],
    }))
}

#[tokio::test]
async fn an_omni_video_whose_download_is_refused_is_the_job_not_a_failure() {
    let server = MockServer::start().await;
    let file = format!("{}/v1beta/files/abc:download?alt=media", server.uri());
    Mock::given(method("POST"))
        .and(path("/v1beta/interactions"))
        .respond_with(omni_reply(&file))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1beta/files/abc:download"))
        .respond_with(
            ResponseTemplate::new(429)
                .insert_header("retry-after", "0")
                .set_body_json(json!({"error": {"code": 429, "message": "slow down"}})),
        )
        .expect(2)
        .mount(&server)
        .await;
    // Resumed later: the interaction carries the video inline.
    Mock::given(method("GET"))
        .and(path("/v1beta/interactions/v1_abc"))
        .and(header("x-goog-api-key", "key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "v1_abc", "status": "completed", "model": "gemini-omni-1.2-flash",
            "steps": [{"type": "model_output", "content": [
                {"type": "video", "mime_type": "video/mp4", "data": "bXA0IQ=="},
            ]}],
        })))
        .expect(1)
        .mount(&server)
        .await;

    let d = dispatcher(&server);
    let error = d
        .generate(&video("omni", json!({"seconds": 6, "size": "720x1280"})))
        .await
        .unwrap_err();
    assert!(!error.is_safe_to_resubmit());
    assert!(!kalpa_core::is_retryable(&error));
    assert!(!kalpa_core::is_rate_limit_rejection(&error));
    let mut job = error.accepted_job().cloned().expect("the job");
    assert_eq!(job.provider, "gemini");
    assert_eq!(job.handle.provider_request_id, "v1_abc");
    assert_eq!(job.handle.response_url.as_deref(), Some(file.as_str()));

    // Resume from the interaction (not the refused file).
    job.handle.response_url = None;
    let output = d.resume(&job).await.unwrap();
    assert!(
        matches!(&output.response.parts[0], Part::Video { url, .. } if url == "data:video/mp4;base64,bXA0IQ==")
    );
    assert_eq!(output.response.model, "gemini-omni-1.2-flash");
}

#[tokio::test]
async fn an_omni_video_reports_its_interaction_id() {
    let server = MockServer::start().await;
    let file = format!("{}/v1beta/files/abc:download?alt=media", server.uri());
    Mock::given(method("POST"))
        .and(path("/v1beta/interactions"))
        .respond_with(omni_reply(&file))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1beta/files/abc:download"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "video/mp4")
                .set_body_bytes(b"mp4!".to_vec()),
        )
        .mount(&server)
        .await;
    let output = dispatcher(&server)
        .generate_with(&video("omni", json!({})), |_| async {
            panic!("synchronous: nothing to hand over")
        })
        .await
        .unwrap();
    assert_eq!(output.provider_request_id.as_deref(), Some("v1_abc"));
}

#[tokio::test]
async fn cancelling_an_interaction_posts_its_cancel() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1beta/interactions/v1_abc/cancel"))
        .and(header("x-goog-api-key", "key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .expect(1)
        .mount(&server)
        .await;
    let job = AcceptedJob {
        provider: "gemini".into(),
        provider_slug: "gemini-omni-1.2-flash".into(),
        region: None,
        handle: kalpa_core::JobHandle {
            provider_request_id: "v1_abc".into(),
            poll_url: None,
            response_url: None,
        },
        expected_outputs: None,
        applied: Default::default(),
    };
    dispatcher(&server).cancel(&job).await.unwrap();
}

fn imagen_path() -> String {
    format!("/v1/projects/{PROJECT}/locations/global/publishers/google/models/imagen-4.0-generate-001:predict")
}

fn image(model: &str, params: Value) -> GenerationRequest {
    GenerationRequest {
        model: model.into(),
        parts: vec![Part::text("a fox")],
        params: Some(params),
        response_modalities: Some(vec![Modality::Image]),
    }
}

#[tokio::test]
async fn imagen_is_sent_the_ratio_count_and_size_asked_for() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(imagen_path()))
        .and(body_partial_json(json!({
            "instances": [{"prompt": "a fox"}],
            "parameters": {"sampleCount": 2, "aspectRatio": "9:16", "sampleImageSize": "2K", "negativePrompt": "blur"},
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"predictions": [
            {"bytesBase64Encoded": "QQ==", "mimeType": "image/png"},
            {"bytesBase64Encoded": "Qg==", "mimeType": "image/png"},
        ]})))
        .expect(1)
        .mount(&server)
        .await;
    let response = dispatcher(&server)
        .generate(&image(
            "imagen",
            json!({"n": 2, "size": "1152x2048", "negative_prompt": "blur"}),
        ))
        .await
        .unwrap();
    assert_eq!(response.parts.len(), 2);
}

#[tokio::test]
async fn imagen_refuses_what_it_cannot_do_and_reports_withheld_images() {
    let server = MockServer::start().await;
    let d = dispatcher(&server);
    // Reference images, too many images, a ratio Imagen does not make.
    let mut with_ref = image("imagen", json!({}));
    with_ref
        .parts
        .push(Part::image_url("data:image/png;base64,QQ=="));
    for (request, param) in [
        (with_ref, "image"),
        (image("imagen", json!({"n": 5})), "n"),
        (
            image("imagen", json!({"image_config": {"aspect_ratio": "21:9"}})),
            "aspect_ratio",
        ),
    ] {
        let error = d.generate(&request).await.unwrap_err();
        assert!(
            matches!(&error, KalpaError::UnsupportedParameter { param: p, .. } if p == param),
            "{param}: {error:?}"
        );
    }
    assert!(server.received_requests().await.unwrap().is_empty());

    // Two asked for, one withheld: the one made is not lost.
    Mock::given(path(imagen_path()))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"predictions": [
                {"bytesBase64Encoded": "QQ==", "mimeType": "image/png"},
                {"raiFilteredReason": "The image was filtered for safety."},
            ]})),
        )
        .mount(&server)
        .await;
    let error = d
        .generate(&image("imagen", json!({"n": 2})))
        .await
        .unwrap_err();
    let KalpaError::Partial {
        response,
        requested,
        delivered,
        reason,
    } = &error
    else {
        panic!("expected Partial, got {error:?}")
    };
    assert_eq!((*requested, *delivered, response.parts.len()), (2, 1, 1));
    assert!(reason.contains("filtered"), "{reason}");
    assert!(!error.is_safe_to_resubmit());
}

#[tokio::test]
async fn imagens_own_error_message_is_kept() {
    let server = MockServer::start().await;
    Mock::given(path(imagen_path()))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({"error": {
            "code": 400, "message": "Image generation failed with the following error: aspect ratio not supported", "status": "INVALID_ARGUMENT",
        }})))
        .mount(&server)
        .await;
    let error = dispatcher(&server)
        .generate(&image("imagen", json!({})))
        .await
        .unwrap_err();
    assert!(
        matches!(&error, KalpaError::ProviderError { status: 400, message } if message.contains("aspect ratio not supported")),
        "{error:?}"
    );
}

fn nano_reply() -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "AAAA"}}]}, "finishReason": "STOP"}],
    }))
}

#[tokio::test]
async fn some_images_failing_is_reported_with_the_ones_made() {
    let server = MockServer::start().await;
    let generate = "/v1beta/models/gemini-3.1-flash-image:generateContent";
    Mock::given(path(generate))
        .respond_with(google_error(500))
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(path(generate))
        .respond_with(nano_reply())
        .with_priority(2)
        .mount(&server)
        .await;
    let error = dispatcher(&server)
        .generate(&image("nano", json!({"n": 3, "aspect_ratio": "4:5"})))
        .await
        .unwrap_err();
    let KalpaError::Partial {
        response,
        requested,
        delivered,
        ..
    } = &error
    else {
        panic!("expected Partial, got {error:?}")
    };
    assert_eq!((*requested, *delivered, response.parts.len()), (3, 2, 2));
    assert_eq!(server.received_requests().await.unwrap().len(), 3);
    // More than a request may ask for is refused, not clamped.
    let error = dispatcher(&server)
        .generate(&image("nano", json!({"n": 11})))
        .await
        .unwrap_err();
    assert!(
        matches!(&error, KalpaError::UnsupportedParameter { param, .. } if param == "n"),
        "{error:?}"
    );
    // `n` as a numeric string is read.
    let error = dispatcher(&server)
        .generate(&image("nano", json!({"n": "11"})))
        .await
        .unwrap_err();
    assert!(
        matches!(&error, KalpaError::UnsupportedParameter { param, .. } if param == "n"),
        "{error:?}"
    );
}

#[tokio::test]
async fn sora_sizes_become_the_nearest_ratio_and_the_resolution_at_or_above() {
    for (size, ratio) in [("1792x1024", "16:9"), ("1024x1792", "9:16")] {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path(veo_path("predictLongRunning")))
            .and(body_partial_json(json!({
                "parameters": {"aspectRatio": ratio, "resolution": "1080p"},
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"name": OPERATION})))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(path(veo_path("fetchPredictOperation")))
            .respond_with(veo_done())
            .mount(&server)
            .await;
        let output = dispatcher(&server)
            .generate_with(&video("veo", json!({"size": size})), |_| async {})
            .await
            .unwrap();
        // What the size became is reported.
        assert_eq!(output.applied.aspect_ratio.as_deref(), Some(ratio));
        assert_eq!(output.applied.resolution.as_deref(), Some("1080p"));
    }
}

#[tokio::test]
async fn a_size_far_from_every_video_ratio_is_refused_not_guessed() {
    let server = MockServer::start().await;
    let d = dispatcher(&server);
    for model in ["veo", "omni"] {
        for size in ["1024x1024", "1000x700"] {
            let request = video(model, json!({ "size": size }));
            let error = d.validate(&request).unwrap_err();
            assert!(
                matches!(&error, KalpaError::UnsupportedParameter { param, supported, .. }
                    if param == "size" && supported == &["16:9", "9:16"]),
                "{model} {size}: {error:?}"
            );
            let error = d.generate(&request).await.unwrap_err();
            assert!(
                matches!(&error, KalpaError::UnsupportedParameter { param, .. } if param == "size"),
                "{model} {size}: {error:?}"
            );
        }
    }
    // Valid requests pass validation; nothing is sent either way.
    d.validate(&video("veo", json!({"size": "1792x1024"})))
        .unwrap();
    d.validate(&video("omni", json!({"aspect_ratio": "9:16"})))
        .unwrap();
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn a_gpt_image_size_reaches_imagen_as_its_nearest_ratio_and_says_so() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(imagen_path()))
        .and(body_partial_json(
            json!({"parameters": {"aspectRatio": "4:3", "sampleCount": 1}}),
        ))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"predictions": [
                {"bytesBase64Encoded": "QQ==", "mimeType": "image/png"},
            ]})),
        )
        .expect(1)
        .mount(&server)
        .await;
    let output = dispatcher(&server)
        .generate_with(&image("imagen", json!({"size": "1536x1024"})), |_| async {})
        .await
        .unwrap();
    assert_eq!(output.applied.aspect_ratio.as_deref(), Some("4:3"));
    assert_eq!(output.applied.outputs, Some(1));
}

#[tokio::test]
async fn an_omni_5xx_may_have_come_after_the_video_was_made() {
    for (status, unknown) in [(500, true), (502, true), (504, true), (503, false)] {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1beta/interactions"))
            .respond_with(google_error(status))
            .expect(1)
            .mount(&server)
            .await;
        let error = dispatcher(&server)
            .generate(&video("omni", json!({})))
            .await
            .unwrap_err();
        assert_eq!(
            matches!(&error, KalpaError::SubmitOutcomeUnknown { provider_slug, .. } if provider_slug == "gemini-omni-1.2-flash"),
            unknown,
            "{status}: {error:?}"
        );
        // 503 is an overload refusal before anything ran.
        assert_eq!(error.is_safe_to_resubmit(), !unknown, "{status}");
    }
}

#[tokio::test]
async fn a_veo_reply_that_cannot_be_used_is_an_unknown_outcome_not_a_refusal() {
    for reply in [
        // Vertex took it (200) but named no usable operation.
        ResponseTemplate::new(200).set_body_json(json!({"name": "../../elsewhere"})),
        // A 200 whose body cannot be read.
        ResponseTemplate::new(200).set_body_string("{not json"),
    ] {
        let server = MockServer::start().await;
        Mock::given(path(veo_path("predictLongRunning")))
            .respond_with(reply)
            .expect(1)
            .mount(&server)
            .await;
        let error = dispatcher(&server)
            .generate(&video("veo", json!({})))
            .await
            .unwrap_err();
        assert!(
            matches!(&error, KalpaError::SubmitOutcomeUnknown { provider, provider_slug, .. }
                if provider == "vertex" && provider_slug == VEO),
            "{error:?}"
        );
        assert!(!error.is_safe_to_resubmit());
        assert!(error.accepted_job().is_none());
    }
}

#[tokio::test]
async fn a_resumed_veo_job_is_polled_in_the_location_its_operation_names() {
    let server = MockServer::start().await;
    let operation = OPERATION.replace("us-central1", "europe-west4");
    Mock::given(path(format!(
        "/v1/projects/{PROJECT}/locations/europe-west4/publishers/google/models/{VEO}:fetchPredictOperation"
    )))
    .respond_with(veo_done())
    .expect(1)
    .mount(&server)
    .await;
    let job = AcceptedJob {
        provider: "vertex".into(),
        provider_slug: VEO.into(),
        region: Some("europe-west4".into()),
        handle: kalpa_core::JobHandle {
            provider_request_id: operation,
            poll_url: None,
            response_url: None,
        },
        expected_outputs: None,
        applied: Default::default(),
    };
    dispatcher(&server).resume(&job).await.unwrap();
}

#[tokio::test]
async fn an_omni_interaction_that_ends_without_a_video_is_a_failure_not_the_job() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1beta/interactions"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"id": "v1_abc", "status": "completed", "steps": []})),
        )
        .mount(&server)
        .await;
    let error = dispatcher(&server)
        .generate(&video("omni", json!({})))
        .await
        .unwrap_err();
    assert!(error.accepted_job().is_none(), "{error:?}");
    assert!(
        matches!(&error, KalpaError::ProviderError { status: 502, message } if message.contains("without a video")),
        "{error:?}"
    );
}

#[tokio::test]
async fn sora_sizes_reach_omni_as_its_nearest_ratio() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1beta/interactions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "v1_abc", "status": "completed",
            "steps": [{"type": "model_output", "content": [
                {"type": "video", "mime_type": "video/mp4", "data": "bXA0IQ=="},
            ]}],
        })))
        .expect(1)
        .mount(&server)
        .await;
    dispatcher(&server)
        .generate(&video("omni", json!({"size": "1792x1024"})))
        .await
        .unwrap();
}

#[tokio::test]
async fn the_job_records_what_was_sent_and_a_resume_reports_it() {
    let server = MockServer::start().await;
    mount_veo_submit(&server, 1).await;
    Mock::given(path(veo_path("fetchPredictOperation")))
        .respond_with(google_error(404))
        .mount(&server)
        .await;
    let d = dispatcher(&server);
    let seen = std::sync::Mutex::new(None);
    let error = d
        .generate_with(&video("veo", json!({"size": "1920x1080"})), |job| {
            let seen = &seen;
            async move { *seen.lock().unwrap() = Some(job) }
        })
        .await
        .unwrap_err();
    let job = seen.lock().unwrap().take().expect("the hook ran");
    assert_eq!(job.applied.aspect_ratio.as_deref(), Some("16:9"));
    assert_eq!(job.applied.resolution.as_deref(), Some("1080p"));
    assert_eq!(error.accepted_job(), Some(&job));
    // It is stored with the job...
    let stored = serde_json::to_value(&job).unwrap();
    assert_eq!(
        stored["applied"],
        json!({"aspect_ratio": "16:9", "resolution": "1080p", "outputs": null})
    );
    // ...and a resumed job reports it.
    server.reset().await;
    Mock::given(path(veo_path("fetchPredictOperation")))
        .respond_with(veo_done())
        .mount(&server)
        .await;
    let job: AcceptedJob = serde_json::from_value(stored).unwrap();
    let output = d.resume(&job).await.unwrap();
    assert_eq!(output.applied, job.applied);
    // A job stored before the field existed still reads, with nothing.
    let old: AcceptedJob = serde_json::from_value(json!({
        "provider": "vertex", "provider_slug": VEO, "region": null,
        "handle": {"provider_request_id": OPERATION, "poll_url": null, "response_url": null},
    }))
    .unwrap();
    assert!(old.applied.is_empty());
    assert!(serde_json::to_value(&old).unwrap().get("applied").is_none());
}

/// A short call's 5xx is an ordinary failure: nothing is billed and no
/// operation or queue entry exists, so another binding may take it.
#[tokio::test]
async fn a_short_calls_5xx_is_safe_to_fail_over() {
    let cases = [
        (
            "nano",
            "/v1beta/models/gemini-3.1-flash-image:generateContent".to_string(),
            500,
        ),
        ("imagen", imagen_path(), 500),
        ("veo", veo_path("predictLongRunning"), 502),
    ];
    for (model, endpoint, status) in cases {
        let server = MockServer::start().await;
        Mock::given(path(endpoint))
            .respond_with(google_error(status))
            .expect(1)
            .mount(&server)
            .await;
        let request = if model == "veo" {
            video(model, json!({}))
        } else {
            image(model, json!({}))
        };
        let error = dispatcher(&server).generate(&request).await.unwrap_err();
        assert!(
            matches!(&error, KalpaError::ProviderError { status: s, .. } if *s == status),
            "{model}: {error:?}"
        );
        assert!(error.is_safe_to_resubmit(), "{model}");
    }
}

#[tokio::test]
async fn a_size_that_disagrees_with_the_ratio_is_refused_for_video() {
    let server = MockServer::start().await;
    let d = dispatcher(&server);
    for model in ["veo", "omni"] {
        let error = d
            .validate(&video(
                model,
                json!({"aspect_ratio": "16:9", "size": "1024x1792"}),
            ))
            .unwrap_err();
        assert!(
            matches!(&error, KalpaError::UnsupportedParameter { param, .. } if param == "size"),
            "{model}: {error:?}"
        );
        d.validate(&video(
            model,
            json!({"aspect_ratio": "9:16", "size": "1024x1792"}),
        ))
        .unwrap();
    }
    assert!(server.received_requests().await.unwrap().is_empty());
}

/// `on_sending` runs once the request is admitted, before it is sent: an
/// `Err` from it sends nothing and is the result; `Ok` sends as usual.
#[tokio::test]
async fn on_sending_runs_before_the_submit_and_can_stop_it() {
    let server = MockServer::start().await;
    mount_veo_submit(&server, 1).await;
    Mock::given(path(veo_path("fetchPredictOperation")))
        .respond_with(veo_done())
        .mount(&server)
        .await;
    let dispatcher = dispatcher(&server);
    let refused = dispatcher
        .generate_with_hooks(
            &video("veo", json!({})),
            || async { Err(KalpaError::Config("not recorded".into())) },
            |_| async {},
        )
        .await
        .unwrap_err();
    assert!(matches!(refused, KalpaError::Config(_)), "{refused:?}");
    let submits = |reqs: Vec<wiremock::Request>| {
        reqs.iter()
            .filter(|r| r.url.path().ends_with(":predictLongRunning"))
            .count()
    };
    assert_eq!(
        submits(server.received_requests().await.unwrap()),
        0,
        "nothing sent"
    );
    let sending = std::sync::atomic::AtomicU32::new(0);
    dispatcher
        .generate_with_hooks(
            &video("veo", json!({})),
            || async {
                assert_eq!(
                    submits(server.received_requests().await.unwrap()),
                    0,
                    "before the submit"
                );
                sending.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(())
            },
            |_| async {},
        )
        .await
        .unwrap();
    assert_eq!(sending.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(submits(server.received_requests().await.unwrap()), 1);
}

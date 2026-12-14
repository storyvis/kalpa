//! Media parameters, read once and mapped to what a provider takes, or
//! refused with [`KalpaError::UnsupportedParameter`]. Never dropped.
//!
//! `params` are read by their OpenAI names (`size`, `n`, `seconds`), with
//! the snake- and camel-case spellings of the rest (`aspect_ratio` /
//! `aspectRatio`, `image_size` / `imageSize`, `negative_prompt`), and
//! OpenRouter's `image_config.{aspect_ratio,image_size}`.
//!
//! Two kinds of shape are told apart:
//!
//! - An explicit `aspect_ratio` is a requirement. It maps to a provider's
//!   ratio only when it *is* that ratio (to within 2%: `1.78:1` is 16:9);
//!   anything else is refused, unless the request sets
//!   `allow_nearest_aspect_ratio: true`, which takes the nearest. That flag
//!   affects the ratio only.
//! - An OpenAI-style `size` (`WxH`) is a hint, as OpenAI's own sizes are a
//!   short fixed list. It becomes the nearest ratio the model makes and,
//!   for video, the resolution at or above its short side. A size that is
//!   not `WxH` (or `auto`) is refused.

use serde_json::Value;

use crate::error::{KalpaError, KalpaResult};

/// The aspect ratios Gemini image models ("Nano Banana") take.
pub(crate) const GEMINI_IMAGE_RATIOS: &[&str] = &[
    "1:1", "1:4", "4:1", "1:8", "8:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9",
    "21:9",
];

/// The aspect ratios Imagen takes.
pub(crate) const IMAGEN_RATIOS: &[&str] = &["1:1", "3:4", "4:3", "9:16", "16:9"];

/// The aspect ratios Veo and Omni videos come in.
pub(crate) const VIDEO_RATIOS: &[&str] = &["16:9", "9:16"];

/// How far (in log ratio, about 2%) a ratio may be from another and still be it.
const RATIO_TOLERANCE: f64 = 0.02;

/// A request parameter by any of its names, at the top level or in
/// OpenRouter's `image_config`. `null` is absent.
pub(crate) fn param<'a>(params: Option<&'a Value>, names: &[&str]) -> Option<&'a Value> {
    let params = params?.as_object()?;
    let nested = params.get("image_config").and_then(Value::as_object);
    names
        .iter()
        .find_map(|n| params.get(*n))
        .or_else(|| nested.and_then(|c| names.iter().find_map(|n| c.get(*n))))
        .filter(|v| !v.is_null())
}

/// A string parameter; a non-string value is refused.
pub(crate) fn str_param<'a>(
    params: Option<&'a Value>,
    names: &[&str],
) -> KalpaResult<Option<&'a str>> {
    match param(params, names) {
        None => Ok(None),
        Some(Value::String(s)) if s.trim().is_empty() => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.trim())),
        Some(_) => Err(KalpaError::unsupported(names[0], "must be a string", &[])),
    }
}

/// Whether the caller lets an explicit ratio become the nearest supported one.
fn allow_nearest(params: Option<&Value>) -> bool {
    param(params, &["allow_nearest_aspect_ratio"]).and_then(Value::as_bool) == Some(true)
}

/// OpenAI's `"1536x1024"` as (width, height).
pub(crate) fn dimensions(size: &str) -> Option<(u32, u32)> {
    let (w, h) = size.split_once(['x', 'X'])?;
    let (w, h) = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    (w > 0 && h > 0).then_some((w, h))
}

/// `"16:9"` or `"2.39:1"` as width / height.
pub(crate) fn ratio_value(ratio: &str) -> Option<f64> {
    let (w, h) = ratio.split_once(':')?;
    let (w, h): (f64, f64) = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    (w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0).then(|| w / h)
}

/// Whether two ratios are the same, to within the tolerance.
pub(crate) fn same_ratio(a: f64, b: f64) -> bool {
    (a.ln() - b.ln()).abs() <= RATIO_TOLERANCE
}

/// The entry of `supported` nearest to `want`, and whether it is `want`.
fn nearest_ratio(want: f64, supported: &[&'static str]) -> Option<(&'static str, bool)> {
    let distance =
        |name: &str| ratio_value(name).map_or(f64::INFINITY, |r| (r.ln() - want.ln()).abs());
    let best = supported
        .iter()
        .copied()
        .min_by(|a, b| distance(a).total_cmp(&distance(b)))?;
    Some((best, distance(best) <= RATIO_TOLERANCE))
}

/// The size a request asks for, as (width, height). `auto` (and no size) is
/// `None`; anything that is not `WxH` is refused.
pub(crate) fn size(params: Option<&Value>) -> KalpaResult<Option<(u32, u32)>> {
    match str_param(params, &["size"])? {
        None => Ok(None),
        Some(s) if s.eq_ignore_ascii_case("auto") => Ok(None),
        Some(s) => dimensions(s).map(Some).ok_or_else(|| {
            KalpaError::unsupported("size", format!("`{s}` is not WIDTHxHEIGHT (or auto)"), &[])
        }),
    }
}

/// An explicit `aspect_ratio` (or `image_config.aspect_ratio`): its text and
/// value. One that is not `W:H` is refused.
pub(crate) fn explicit_ratio(params: Option<&Value>) -> KalpaResult<Option<(&str, f64)>> {
    let Some(ratio) = str_param(params, &["aspect_ratio", "aspectRatio"])? else {
        return Ok(None);
    };
    let value = ratio_value(ratio).ok_or_else(|| {
        KalpaError::unsupported(
            "aspect_ratio",
            format!("`{ratio}` is not a ratio like 16:9"),
            &[],
        )
    })?;
    Ok(Some((ratio, value)))
}

/// The aspect ratio a request asks for, as one of `supported`: an explicit
/// `aspect_ratio` exactly (else refused, or the nearest when allowed); a
/// `size` as the nearest.
pub(crate) fn aspect_ratio(
    params: Option<&Value>,
    supported: &[&'static str],
) -> KalpaResult<Option<&'static str>> {
    if let Some((ratio, want)) = explicit_ratio(params)? {
        // A size sent alongside must be the same shape: which one was meant
        // is not guessed.
        if let Some((w, h)) = size(params)? {
            if !same_ratio(want, w as f64 / h as f64) {
                return Err(KalpaError::unsupported(
                    "size",
                    format!("{w}x{h} disagrees with aspect_ratio {ratio}; send one, or both alike"),
                    supported,
                ));
            }
        }
        return match nearest_ratio(want, supported) {
            Some((name, true)) => Ok(Some(name)),
            Some((name, false)) if allow_nearest(params) => Ok(Some(name)),
            _ => Err(KalpaError::unsupported(
                "aspect_ratio",
                format!("{ratio} is not an aspect ratio this model makes (set allow_nearest_aspect_ratio to take the nearest)"),
                supported,
            )),
        };
    }
    let Some((w, h)) = size(params)? else {
        return Ok(None);
    };
    size_hint_ratio(w, h, supported).map(Some)
}

/// How far (in log ratio, about 16%) a `size` hint may be from the ratio it
/// becomes: Sora's 1792x1024 is 16:9 (1.6% off), gpt-image's 1536x1024 is
/// 4:3 where 3:2 is not made (12% off); a square is no video ratio.
const SIZE_HINT_TOLERANCE: f64 = 0.15;

/// The ratio a `WxH` size hint becomes: the nearest of `supported`, unless
/// it is too far off or two are equally near (a square between 16:9 and
/// 9:16), which is refused rather than guessed.
pub(crate) fn size_hint_ratio(
    w: u32,
    h: u32,
    supported: &[&'static str],
) -> KalpaResult<&'static str> {
    let want = (w as f64 / h as f64).ln();
    let mut ranked: Vec<(f64, &'static str)> = supported
        .iter()
        .filter_map(|name| Some(((ratio_value(name)?.ln() - want).abs(), *name)))
        .collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
    let refuse = |why: &str| {
        KalpaError::unsupported(
            "size",
            format!("{w}x{h} {why}; send an aspect_ratio this model makes"),
            supported,
        )
    };
    let Some(&(distance, name)) = ranked.first() else {
        return Err(refuse("cannot be mapped"));
    };
    if ranked
        .get(1)
        .is_some_and(|(d, _)| (d - distance).abs() < 1e-9)
    {
        return Err(refuse("is as near to one supported ratio as another"));
    }
    if distance > SIZE_HINT_TOLERANCE {
        return Err(refuse("is not near any aspect ratio this model makes"));
    }
    if distance > RATIO_TOLERANCE {
        tracing::info!(size = %format!("{w}x{h}"), aspect_ratio = name, "size mapped to the nearest aspect ratio the model makes");
    }
    Ok(name)
}

/// A video resolution from `table` (name, short side in pixels, ascending):
/// `resolution` by name (an unknown one is refused), else the first one at
/// or above the short side of `size` (the largest when it is larger still).
pub(crate) fn resolution(
    params: Option<&Value>,
    table: &[(&'static str, u32)],
) -> KalpaResult<Option<&'static str>> {
    if let Some(named) = str_param(params, &["resolution"])? {
        let names: Vec<&str> = table.iter().map(|(n, _)| *n).collect();
        return table
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(named))
            .map(|(n, _)| Some(*n))
            .ok_or_else(|| {
                KalpaError::unsupported("resolution", format!("{named} is not offered"), &names)
            });
    }
    let Some((w, h)) = size(params)? else {
        return Ok(None);
    };
    let short = w.min(h);
    Ok(table
        .iter()
        .find(|(_, px)| *px >= short)
        .or(table.last())
        .map(|(n, _)| *n))
}

/// How many outputs a request asks for (`n`, a number or a numeric string):
/// 1 when absent, refused when zero, fractional, or above `max`.
pub(crate) fn count(params: Option<&Value>, max: u32) -> KalpaResult<u32> {
    let Some(n) = param(params, &["n"]) else {
        return Ok(1);
    };
    let n = match n {
        Value::String(s) => s.trim().parse::<u64>().ok(),
        other => other.as_u64(),
    };
    match n {
        Some(0) => Err(KalpaError::unsupported("n", "must be at least 1", &[])),
        Some(n) if n <= u64::from(max) => Ok(n as u32),
        Some(n) => Err(KalpaError::unsupported(
            "n",
            format!("{n} requested; this model makes at most {max} per request"),
            &[],
        )),
        None => Err(KalpaError::unsupported("n", "must be a whole number", &[])),
    }
}

/// A video's length in whole seconds: `seconds` (OpenAI's name) or
/// `duration`, a number or a string (`"8"`, `"8s"`).
pub(crate) fn seconds(params: Option<&Value>) -> KalpaResult<Option<u32>> {
    let refuse = || KalpaError::unsupported("seconds", "must be a whole number of seconds", &[]);
    let Some(value) = param(params, &["seconds", "duration"]) else {
        return Ok(None);
    };
    let secs = match value {
        Value::Number(n) => n.as_u64().or_else(|| {
            n.as_f64()
                .filter(|f| f.fract() == 0.0 && *f >= 0.0)
                .map(|f| f as u64)
        }),
        Value::String(s) => s.trim().trim_end_matches('s').trim().parse().ok(),
        _ => None,
    };
    match secs {
        Some(s) if s > 0 && s <= u64::from(u32::MAX) => Ok(Some(s as u32)),
        _ => Err(refuse()),
    }
}

/// What an input image is for, in a video request (`image_roles`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImageRole {
    /// The video starts on it (image-to-video).
    FirstFrame,
    /// The video ends on it (with a first frame: interpolation).
    LastFrame,
    /// A subject, character or product to keep (Veo `referenceType: asset`).
    Asset,
    /// A look to follow (Veo `referenceType: style`).
    Style,
}

/// The names `image_roles` takes.
pub(crate) const IMAGE_ROLE_NAMES: &[&str] = &["first_frame", "last_frame", "asset", "style"];
/// The most asset references a request may carry (Veo takes three).
pub(crate) const MAX_ASSET_IMAGES: usize = 3;

/// `image_roles`: one role per input image, in order. Absent: `None`, and
/// the caller keeps its own reading of the images. Refused: anything but
/// an array of known names as long as the images, two first or two last
/// frames, a last frame without a first, more than
/// [`MAX_ASSET_IMAGES`] assets or more than one style.
pub(crate) fn image_roles(
    params: Option<&Value>,
    images: usize,
) -> KalpaResult<Option<Vec<ImageRole>>> {
    // Top level only: `image_config` holds image settings, not inputs.
    let Some(value) = params.and_then(Value::as_object).and_then(|p| {
        let set = |k: &str| p.get(k).filter(|v| !v.is_null());
        set("image_roles").or_else(|| set("imageRoles"))
    }) else {
        return Ok(None);
    };
    let refuse = |why: String| KalpaError::unsupported("image_roles", why, IMAGE_ROLE_NAMES);
    let names = value
        .as_array()
        .ok_or_else(|| refuse("must be an array with one role per input image".into()))?;
    if names.len() != images {
        return Err(refuse(format!(
            "{} roles for {images} input images: give one role per image",
            names.len()
        )));
    }
    let roles = names
        .iter()
        .map(|n| match n.as_str().map(str::trim) {
            Some("first_frame") => Ok(ImageRole::FirstFrame),
            Some("last_frame") => Ok(ImageRole::LastFrame),
            Some("asset") => Ok(ImageRole::Asset),
            Some("style") => Ok(ImageRole::Style),
            _ => Err(refuse(format!("{n} is not a role"))),
        })
        .collect::<KalpaResult<Vec<_>>>()?;
    let count = |r: ImageRole| roles.iter().filter(|x| **x == r).count();
    if count(ImageRole::FirstFrame) > 1 || count(ImageRole::LastFrame) > 1 {
        return Err(refuse("at most one first_frame and one last_frame".into()));
    }
    if count(ImageRole::LastFrame) == 1 && count(ImageRole::FirstFrame) == 0 {
        return Err(refuse(
            "a last_frame needs a first_frame to start from".into(),
        ));
    }
    if count(ImageRole::Asset) > MAX_ASSET_IMAGES {
        return Err(refuse(format!(
            "{} asset images; at most {MAX_ASSET_IMAGES}",
            count(ImageRole::Asset)
        )));
    }
    if count(ImageRole::Style) > 1 {
        return Err(refuse("at most one style image".into()));
    }
    Ok(Some(roles))
}

/// For a model that reads its images one way only (each a plain input):
/// `image_roles` naming anything but first frames is refused, so a last
/// frame or a reference is never taken, charged and dropped.
pub(crate) fn plain_images_only(
    request: &crate::generation::GenerationRequest,
    model: &str,
) -> KalpaResult<()> {
    let images = request
        .parts
        .iter()
        .filter(|p| matches!(p, crate::generation::Part::Image { .. }))
        .count();
    plain_images_counted(request.params.as_ref(), images, model)
}

/// [`plain_images_only`] for a provider that counts its input images its own
/// way (fal also takes `params.image_url`).
pub(crate) fn plain_images_counted(
    params: Option<&Value>,
    images: usize,
    model: &str,
) -> KalpaResult<()> {
    let Some(roles) = image_roles(params, images)? else {
        return Ok(());
    };
    if roles.iter().all(|r| *r == ImageRole::FirstFrame) {
        return Ok(());
    }
    Err(KalpaError::unsupported(
        "image_roles",
        format!("{model} takes no last frame or reference images"),
        &["first_frame"],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn unsupported(error: KalpaError) -> (String, Vec<String>) {
        match error {
            KalpaError::UnsupportedParameter {
                param, supported, ..
            } => (param, supported),
            other => panic!("expected UnsupportedParameter, got {other:?}"),
        }
    }

    #[test]
    fn an_explicit_ratio_must_be_made_and_a_size_is_a_hint() {
        let ratio = |p: Value| aspect_ratio(Some(&p), VIDEO_RATIOS);
        assert_eq!(
            ratio(json!({"aspect_ratio": "16:9"})).unwrap(),
            Some("16:9")
        );
        assert_eq!(
            ratio(json!({"aspect_ratio": "1.78:1"})).unwrap(),
            Some("16:9")
        );
        assert_eq!(ratio(json!({"size": "1280x720"})).unwrap(), Some("16:9"));
        // OpenAI's Sora sizes.
        assert_eq!(ratio(json!({"size": "1792x1024"})).unwrap(), Some("16:9"));
        assert_eq!(ratio(json!({"size": "1024x1792"})).unwrap(), Some("9:16"));
        assert_eq!(ratio(json!({"size": "auto"})).unwrap(), None);
        assert_eq!(ratio(json!({})).unwrap(), None);
        // A size is a hint, but not a guess: a size far from every video
        // ratio (1000x700 is 22% off 16:9), or a square (as near 16:9 as
        // 9:16), is refused, naming `size` and what is offered.
        for size in ["1000x700", "1024x1024", "720x720"] {
            let (param, supported) = unsupported(ratio(json!({ "size": size })).unwrap_err());
            assert_eq!(param, "size", "{size}");
            assert_eq!(supported, vec!["16:9", "9:16"]);
        }
        // An explicit cinema ratio is refused, naming the parameter and what is offered.
        let (param, supported) = unsupported(ratio(json!({"aspect_ratio": "2.39:1"})).unwrap_err());
        assert_eq!(param, "aspect_ratio");
        assert_eq!(supported, vec!["16:9", "9:16"]);
        // ...unless the caller allows the nearest.
        assert_eq!(
            ratio(json!({"aspect_ratio": "2.39:1", "allow_nearest_aspect_ratio": true})).unwrap(),
            Some("16:9")
        );
        // gpt-image's 3:2 on Imagen: by size, the nearest; asked for, refused.
        let imagen = |p: Value| aspect_ratio(Some(&p), IMAGEN_RATIOS);
        assert_eq!(imagen(json!({"size": "1536x1024"})).unwrap(), Some("4:3"));
        assert_eq!(imagen(json!({"size": "1024x1536"})).unwrap(), Some("3:4"));
        assert!(imagen(json!({"aspect_ratio": "3:2"})).is_err());
        // An explicit ratio and a size must agree.
        assert_eq!(
            ratio(json!({"aspect_ratio": "16:9", "size": "1792x1024"})).unwrap(),
            Some("16:9")
        );
        let (param, _) =
            unsupported(ratio(json!({"aspect_ratio": "16:9", "size": "1024x1792"})).unwrap_err());
        assert_eq!(param, "size");
        assert!(ratio(json!({"size": "large"})).is_err());
        assert!(ratio(json!({"aspect_ratio": "wide"})).is_err());
    }

    #[test]
    fn openrouter_image_config_is_read() {
        let p = json!({"image_config": {"aspect_ratio": "21:9", "image_size": "2K"}});
        assert_eq!(
            aspect_ratio(Some(&p), GEMINI_IMAGE_RATIOS).unwrap(),
            Some("21:9")
        );
        assert_eq!(str_param(Some(&p), &["image_size"]).unwrap(), Some("2K"));
    }

    #[test]
    fn counts_and_seconds_are_refused_not_clamped() {
        assert_eq!(count(None, 4).unwrap(), 1);
        assert_eq!(count(Some(&json!({"n": 4})), 4).unwrap(), 4);
        assert_eq!(count(Some(&json!({"n": "2"})), 4).unwrap(), 2);
        assert_eq!(
            unsupported(count(Some(&json!({"n": 5})), 4).unwrap_err()).0,
            "n"
        );
        assert!(count(Some(&json!({"n": 0})), 4).is_err());
        assert!(count(Some(&json!({"n": 1.5})), 4).is_err());
        assert!(count(Some(&json!({"n": "two"})), 4).is_err());
        assert_eq!(seconds(Some(&json!({"seconds": "8"}))).unwrap(), Some(8));
        assert_eq!(seconds(Some(&json!({"seconds": "6s"}))).unwrap(), Some(6));
        assert_eq!(seconds(Some(&json!({"duration": 5}))).unwrap(), Some(5));
        assert!(seconds(Some(&json!({"seconds": 4.5}))).is_err());
    }

    #[test]
    fn a_resolution_is_named_or_the_one_at_or_above_the_short_side() {
        let table = [("720p", 720), ("1080p", 1080), ("4k", 2160)];
        let res = |p: Value| resolution(Some(&p), &table);
        assert_eq!(res(json!({"resolution": "1080P"})).unwrap(), Some("1080p"));
        assert_eq!(res(json!({"size": "1080x1920"})).unwrap(), Some("1080p"));
        // Sora's 1792x1024 (short side 1024) is 1080p, as before.
        assert_eq!(res(json!({"size": "1792x1024"})).unwrap(), Some("1080p"));
        assert_eq!(res(json!({"size": "640x480"})).unwrap(), Some("720p"));
        assert_eq!(res(json!({"size": "5000x4000"})).unwrap(), Some("4k"));
        assert!(res(json!({"resolution": "8k"})).is_err());
    }

    #[test]
    fn image_roles_place_every_image_once_or_are_refused() {
        use ImageRole::*;
        let roles = |v: Value, n: usize| image_roles(Some(&json!({"image_roles": v})), n);
        assert_eq!(
            image_roles(Some(&json!({})), 3).unwrap(),
            None,
            "absent: the caller's own reading"
        );
        assert_eq!(
            roles(json!(["first_frame", "last_frame", "asset", "style"]), 4).unwrap(),
            Some(vec![FirstFrame, LastFrame, Asset, Style])
        );
        assert_eq!(
            roles(json!(["asset", "asset", "asset"]), 3).unwrap(),
            Some(vec![Asset; 3])
        );
        assert_eq!(roles(json!([]), 0).unwrap(), Some(vec![]));
        // Every list of up to four known names: accepted exactly when it
        // keeps the rules, checked against a count of each role.
        let names = ["first_frame", "last_frame", "asset", "style"];
        for len in 0..=4u32 {
            for code in 0..4u32.pow(len) {
                let list: Vec<&str> = (0..len)
                    .map(|i| names[(code / 4u32.pow(i) % 4) as usize])
                    .collect();
                let n = |r: &str| list.iter().filter(|x| **x == r).count();
                let ok = n("first_frame") <= 1
                    && n("last_frame") <= 1
                    && (n("last_frame") == 0 || n("first_frame") == 1)
                    && n("asset") <= MAX_ASSET_IMAGES
                    && n("style") <= 1;
                assert_eq!(roles(json!(list), list.len()).is_ok(), ok, "{list:?}");
                assert!(
                    roles(json!(list), list.len() + 1).is_err(),
                    "one image unplaced: {list:?}"
                );
            }
        }
        for bad in [
            json!("asset"),
            json!([null]),
            json!(["Asset"]),
            json!({"0": "asset"}),
        ] {
            assert_eq!(unsupported(roles(bad, 1).unwrap_err()).0, "image_roles");
        }
    }

    #[test]
    fn a_model_without_roles_refuses_any_but_first_frames() {
        use crate::generation::{GenerationRequest, Part};
        let request = |images: usize, roles: Option<Value>| GenerationRequest {
            model: "m".into(),
            parts: std::iter::once(Part::text("p"))
                .chain((0..images).map(|_| Part::image_url("data:image/png;base64,QQ")))
                .collect(),
            params: roles.map(|r| json!({"image_roles": r})),
            response_modalities: None,
        };
        assert!(plain_images_only(&request(2, None), "m").is_ok());
        assert!(
            plain_images_only(
                &request(2, Some(json!(["first_frame", "first_frame"]))),
                "m"
            )
            .is_err(),
            "two starts mean nothing"
        );
        assert!(plain_images_only(&request(1, Some(json!(["first_frame"]))), "m").is_ok());
        assert!(plain_images_only(&request(0, Some(json!([]))), "m").is_ok());
        for (n, refused) in [
            (2, json!(["first_frame", "last_frame"])),
            (1, json!(["asset"])),
            (1, json!(["style"])),
            (1, json!("first_frame")),
            (1, json!([1])),
            (2, json!(["first_frame"])), // one image unplaced
        ] {
            assert_eq!(
                unsupported(plain_images_only(&request(n, Some(refused)), "m").unwrap_err()).0,
                "image_roles"
            );
        }
        // Only the top level is read: `image_config` holds settings, not inputs.
        let mut nested = request(1, None);
        nested.params = Some(json!({"image_config": {"image_roles": ["asset"]}}));
        assert!(plain_images_only(&nested, "m").is_ok());
        assert_eq!(image_roles(nested.params.as_ref(), 1).unwrap(), None);
        // A null spelling does not hide the other one.
        let both = json!({"image_roles": null, "imageRoles": ["asset"]});
        assert_eq!(
            image_roles(Some(&both), 1).unwrap(),
            Some(vec![ImageRole::Asset])
        );
    }
}

//! Media parameters, read once and mapped to what a provider takes, or
//! refused with [`KalpaError::UnsupportedParameter`]. Never dropped, never
//! silently snapped to something else.
//!
//! `params` are read by their OpenAI names (`size`, `n`, `seconds`), with
//! the snake- and camel-case spellings of the rest (`aspect_ratio` /
//! `aspectRatio`, `image_size` / `imageSize`, `negative_prompt`), and
//! OpenRouter's `image_config.{aspect_ratio,image_size}`.
//!
//! A size or ratio maps to a provider's ratio when it *is* that ratio (to
//! within 2%: `1792x1024` is 16:9). Anything else is refused, unless the
//! request sets `allow_nearest_aspect_ratio: true`, which takes the nearest.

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

/// How far (in log ratio, about 2%) a size may be from a ratio and still be it.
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

/// Whether the caller lets a size or ratio become the nearest supported one.
pub(crate) fn allow_nearest(params: Option<&Value>) -> bool {
    param(params, &["allow_nearest_aspect_ratio"]).and_then(Value::as_bool) == Some(true)
}

/// OpenAI's `"1536x1024"` as (width, height).
pub(crate) fn dimensions(size: &str) -> Option<(u32, u32)> {
    let (w, h) = size.split_once(['x', 'X'])?;
    let (w, h) = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    (w > 0 && h > 0).then_some((w, h))
}

/// `"16:9"` or `"2.39:1"` as width / height.
fn ratio_value(ratio: &str) -> Option<f64> {
    let (w, h) = ratio.split_once(':')?;
    let (w, h): (f64, f64) = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    (w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0).then(|| w / h)
}

/// The entry of `supported` that `want` is, or (when allowed) is nearest to.
fn match_ratio(want: f64, supported: &[&'static str], nearest: bool) -> Option<&'static str> {
    let distance =
        |name: &str| ratio_value(name).map_or(f64::INFINITY, |r| (r.ln() - want.ln()).abs());
    let best = supported
        .iter()
        .copied()
        .min_by(|a, b| distance(a).total_cmp(&distance(b)))?;
    (nearest || distance(best) <= RATIO_TOLERANCE).then_some(best)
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

/// The aspect ratio a request asks for (`aspect_ratio`, else `size`), as one
/// of `supported`, or refused.
pub(crate) fn aspect_ratio(
    params: Option<&Value>,
    supported: &[&'static str],
) -> KalpaResult<Option<&'static str>> {
    let nearest = allow_nearest(params);
    if let Some(ratio) = str_param(params, &["aspect_ratio", "aspectRatio"])? {
        let want = ratio_value(ratio).ok_or_else(|| {
            KalpaError::unsupported(
                "aspect_ratio",
                format!("`{ratio}` is not a ratio like 16:9"),
                supported,
            )
        })?;
        return match_ratio(want, supported, nearest).map(Some).ok_or_else(|| {
            KalpaError::unsupported(
                "aspect_ratio",
                format!("{ratio} is not an aspect ratio this model makes (set allow_nearest_aspect_ratio to take the nearest)"),
                supported,
            )
        });
    }
    let Some((w, h)) = size(params)? else {
        return Ok(None);
    };
    match_ratio(w as f64 / h as f64, supported, nearest)
        .map(Some)
        .ok_or_else(|| {
            KalpaError::unsupported(
                "size",
                format!("{w}x{h} is not an aspect ratio this model makes (set allow_nearest_aspect_ratio to take the nearest)"),
                supported,
            )
        })
}

/// A video resolution: `resolution` by name, else the short side of `size`,
/// from `table` (name, short side in pixels). An unknown name or a size whose
/// short side is not one of the table's is refused (nearest when allowed).
pub(crate) fn resolution(
    params: Option<&Value>,
    table: &[(&'static str, u32)],
) -> KalpaResult<Option<&'static str>> {
    let names: Vec<&str> = table.iter().map(|(n, _)| *n).collect();
    if let Some(named) = str_param(params, &["resolution"])? {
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
    if let Some((name, _)) = table.iter().find(|(_, px)| *px == short) {
        return Ok(Some(name));
    }
    if allow_nearest(params) {
        return Ok(table
            .iter()
            .min_by_key(|(_, px)| px.abs_diff(short))
            .map(|(n, _)| *n));
    }
    Err(KalpaError::unsupported(
        "size",
        format!("{w}x{h}: a short side of {short}px is not a resolution this model makes"),
        &names,
    ))
}

/// How many outputs a request asks for (`n`): 1 when absent, refused when
/// zero, fractional, or above `max`.
pub(crate) fn count(params: Option<&Value>, max: u32) -> KalpaResult<u32> {
    let Some(n) = param(params, &["n"]) else {
        return Ok(1);
    };
    match n.as_u64() {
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
    fn a_ratio_maps_only_when_it_is_that_ratio() {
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
        assert_eq!(ratio(json!({"size": "1024x1792"})).unwrap(), Some("9:16"));
        assert_eq!(ratio(json!({"size": "auto"})).unwrap(), None);
        assert_eq!(ratio(json!({})).unwrap(), None);
        // A cinema ratio is refused, naming the parameter and what is offered.
        let (param, supported) = unsupported(ratio(json!({"aspect_ratio": "2.39:1"})).unwrap_err());
        assert_eq!(param, "aspect_ratio");
        assert_eq!(supported, vec!["16:9", "9:16"]);
        let (param, _) = unsupported(ratio(json!({"size": "1024x1024"})).unwrap_err());
        assert_eq!(param, "size");
        // ...unless the caller allows the nearest.
        assert_eq!(
            ratio(json!({"aspect_ratio": "2.39:1", "allow_nearest_aspect_ratio": true})).unwrap(),
            Some("16:9")
        );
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
        assert_eq!(
            unsupported(count(Some(&json!({"n": 5})), 4).unwrap_err()).0,
            "n"
        );
        assert!(count(Some(&json!({"n": 0})), 4).is_err());
        assert!(count(Some(&json!({"n": 1.5})), 4).is_err());
        assert_eq!(seconds(Some(&json!({"seconds": "8"}))).unwrap(), Some(8));
        assert_eq!(seconds(Some(&json!({"seconds": "6s"}))).unwrap(), Some(6));
        assert_eq!(seconds(Some(&json!({"duration": 5}))).unwrap(), Some(5));
        assert!(seconds(Some(&json!({"seconds": 4.5}))).is_err());
    }

    #[test]
    fn a_resolution_is_named_or_an_exact_short_side() {
        let table = [("720p", 720), ("1080p", 1080)];
        let res = |p: Value| resolution(Some(&p), &table);
        assert_eq!(res(json!({"resolution": "1080P"})).unwrap(), Some("1080p"));
        assert_eq!(res(json!({"size": "1080x1920"})).unwrap(), Some("1080p"));
        assert!(res(json!({"resolution": "8k"})).is_err());
        assert!(res(json!({"size": "1000x1000"})).is_err());
        assert_eq!(
            res(json!({"size": "1000x1000", "allow_nearest_aspect_ratio": true})).unwrap(),
            Some("1080p")
        );
    }
}

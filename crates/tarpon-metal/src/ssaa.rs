//! Supersampling's arithmetic (`TARPON_SUPERSAMPLE`, `TARPON_FFX_SCALE` above
//! 1): what the title's upscaler is asked when it renders more pixels than
//! the picture it hands on has, and the exact area filter that brings them
//! down (`fx_ssaa_down` in `src/framegen_msl.rs` computes the same weights;
//! [`weights`] is its reference, tested without a GPU).
//!
//! The title (FidelityFX, which Tarpon serves with MetalFX) renders at
//! `render` and asks for `output` (3840x2160); MetalFX's temporal scaler
//! cannot make a picture smaller than its input, so above 1 the scaler runs
//! at 1:1 at the render size (anti-aliasing the supersampled picture with
//! its history, jitter and motion vectors all in render pixels) and the
//! result is box-filtered, each output pixel being the exact mean of the
//! area it covers, down to the output size.

/// The largest render-to-output ratio per axis (`TARPON_SUPERSAMPLE`).
/// The area filter reads at most `ceil(ratio) + 1` texels per axis, and the
/// title's render target pool (32-bit allocator, 4 GiB) cannot hold more.
pub const MAX_RATIO: f32 = 2.0;

/// The size the scaler works at for a title that renders `render` and asks
/// for `output`: `Some(render)` when the render is larger than the output
/// in either axis (the supersampling case: then the scaler's output is as
/// large as its input and a downsample follows), `None` otherwise (an
/// ordinary upscaling, or 1:1).
pub fn supersampled(render: [u32; 2], output: [u32; 2]) -> Option<[u32; 2]> {
    let larger = render[0] > output[0] || render[1] > output[1];
    // Both axes of the scaler's output are at least those of its input and
    // of the output asked for.
    larger.then(|| [render[0].max(output[0]), render[1].max(output[1])])
}

/// Whether the filter works on gamma-coded values: the title's upscaler
/// without the high dynamic range flag (FidelityFX's bit 0) hands over a
/// display-referred picture, and in an 8 or 10-bit UNORM format that is
/// not sRGB (whose reads and writes convert) the mean of coded values is
/// darker than the mean of light. Floating-point pictures, with or without
/// the flag, and the sRGB formats are linear to the filter. HDR10 PQ is not
/// seen here: the title's upscaler runs before the present pass encodes it.
pub fn gamma_coded(hdr_flag: bool, pixel_format: u32) -> bool {
    /// `MTLPixelFormat`: RGBA8Unorm, BGRA8Unorm, RGB10A2Unorm.
    const UNORM: [u32; 3] = [70, 80, 90];
    !hdr_flag && UNORM.contains(&pixel_format)
}

/// The exponent of the display transfer the filter decodes and encodes by
/// when [`gamma_coded`] (sRGB is close to 2.2 over what an average sees).
pub const GAMMA: f32 = 2.2;

/// The source texels output texel `index` covers, with their weights (their
/// overlap with the covered interval, summing to 1), for `src_len` texels
/// shrunk to `out_len`. The same arithmetic as the kernel's loop.
pub fn weights(index: u32, out_len: u32, src_len: u32) -> Vec<(u32, f32)> {
    let ratio = f64::from(src_len) / f64::from(out_len.max(1));
    let lo = f64::from(index) * ratio;
    let hi = lo + ratio;
    let first = lo.floor() as u32;
    let end = (hi.ceil() as u32).min(src_len);
    let mut out = Vec::new();
    let mut total = 0.0f64;
    for t in first..end {
        let w = (f64::from(t + 1).min(hi) - f64::from(t).max(lo)).max(0.0);
        if w > 0.0 {
            out.push((t, w));
            total += w;
        }
    }
    out.into_iter()
        .map(|(t, w)| (t, (w / total) as f32))
        .collect()
}

/// The filter on the CPU, for pictures of single-channel `f32` texels in
/// rows (`src_size` to `out_size`): the reference the kernel is tested
/// against. `gamma` decodes by [`GAMMA`] before and encodes after.
pub fn downsample(src: &[f32], src_size: [u32; 2], out_size: [u32; 2], gamma: bool) -> Vec<f32> {
    let decode = |v: f32| if gamma { v.max(0.0).powf(GAMMA) } else { v };
    let mut out = Vec::with_capacity(out_size[0] as usize * out_size[1] as usize);
    for y in 0..out_size[1] {
        let wy = weights(y, out_size[1], src_size[1]);
        for x in 0..out_size[0] {
            let wx = weights(x, out_size[0], src_size[0]);
            let mut sum = 0.0f32;
            for &(ty, ay) in &wy {
                for &(tx, ax) in &wx {
                    sum += decode(src[(ty * src_size[0] + tx) as usize]) * ay * ax;
                }
            }
            out.push(if gamma { sum.powf(1.0 / GAMMA) } else { sum });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_larger_render_is_supersampled() {
        assert_eq!(supersampled([3840, 2160], [3840, 2160]), None);
        assert_eq!(supersampled([2560, 1440], [3840, 2160]), None);
        assert_eq!(supersampled([4608, 2592], [3840, 2160]), Some([4608, 2592]));
        assert_eq!(supersampled([7680, 4320], [3840, 2160]), Some([7680, 4320]));
        // One axis larger: the scaler's output is the larger of each.
        assert_eq!(supersampled([4000, 2000], [3840, 2160]), Some([4000, 2160]));
    }

    #[test]
    fn weights_sum_to_one_and_cover_the_area() {
        for (out, src) in [
            (8, 8),
            (8, 12),
            (8, 16),
            (3840, 5760),
            (3840, 4608),
            (7, 13),
        ] {
            for i in 0..out {
                let w = weights(i, out, src);
                let sum: f32 = w.iter().map(|(_, w)| w).sum();
                assert!((sum - 1.0).abs() < 1e-5, "{out} {src} {i}: {sum}");
                assert!(w.len() <= 4, "{out} {src} {i}: {} taps", w.len());
                assert!(w.iter().all(|&(t, _)| t < src));
            }
        }
    }

    #[test]
    fn two_to_one_is_the_mean_of_four() {
        for i in 0..4 {
            assert_eq!(weights(i, 4, 8), vec![(2 * i, 0.5), (2 * i + 1, 0.5)]);
        }
    }

    #[test]
    fn one_and_a_half_splits_the_middle_texel() {
        // Output texel 0 covers source [0, 1.5), texel 1 [1.5, 3).
        let w0 = weights(0, 2, 3);
        assert_eq!(w0.len(), 2);
        assert!((w0[0].1 - 2.0 / 3.0).abs() < 1e-6 && (w0[1].1 - 1.0 / 3.0).abs() < 1e-6);
        let w1 = weights(1, 2, 3);
        assert_eq!(w1[0].0, 1);
        assert!((w1[0].1 - 1.0 / 3.0).abs() < 1e-6 && (w1[1].1 - 2.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn a_flat_picture_stays_flat_and_energy_is_kept() {
        let src = vec![0.75f32; 12 * 9];
        for v in downsample(&src, [12, 9], [8, 6], false) {
            assert!((v - 0.75).abs() < 1e-6);
        }
        // Total light is kept: mean of output (equal-size cells) = mean of source.
        let src: Vec<f32> = (0..16 * 16).map(|i| ((i * 37) % 11) as f32).collect();
        let out = downsample(&src, [16, 16], [8, 8], false);
        let (a, b) = (
            src.iter().sum::<f32>() / src.len() as f32,
            out.iter().sum::<f32>() / out.len() as f32,
        );
        assert!((a - b).abs() < 1e-4, "{a} vs {b}");
    }

    #[test]
    fn gamma_averages_light_not_codes() {
        // A black and a white texel side by side: linear-light mean of
        // 0 and 1 is 0.5 of light, which codes as 0.5^(1/2.2) ~ 0.73.
        let out = downsample(&[0.0, 1.0], [2, 1], [1, 1], true);
        assert!((out[0] - 0.5f32.powf(1.0 / GAMMA)).abs() < 1e-5);
        let out = downsample(&[0.0, 1.0], [2, 1], [1, 1], false);
        assert!((out[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn only_display_referred_unorm_is_gamma_coded() {
        assert!(gamma_coded(false, 70));
        assert!(gamma_coded(false, 90));
        assert!(!gamma_coded(true, 70));
        assert!(!gamma_coded(false, 71)); // sRGB converts itself
        assert!(!gamma_coded(false, 115)); // RGBA16Float
    }
}

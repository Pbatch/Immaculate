//! Fixed-point Triangle (bilinear, widened when shrinking) image resizing for ONNX models.

use std::cell::RefCell;
use std::rc::Rc;

use image::RgbImage;

use crate::side_cache::SideCache;

/// Fractional bits in fixed-point Triangle resize weights.
const RESIZE_PRECISION_BITS: u32 = 14;

/// Fixed-point Triangle filter weights for one output pixel along an axis.
struct TriangleKernel {
    start: usize,
    weights: Vec<i32>,
}

/// Reusable scratch buffers and cached filter kernels for [`resize_exact`].
#[derive(Default)]
struct ResizeScratch {
    horizontal: Vec<u8>,
    acc: Vec<i32>,
    kernels: SideCache<(u32, u32), TriangleKernel>,
}

thread_local! {
    /// Each thread's [`ResizeScratch`], reused across images.
    static RESIZE_SCRATCH: RefCell<ResizeScratch> = RefCell::default();
}

/// Precomputes fixed-point Triangle (bilinear, widened when shrinking) weights for resizing
/// `input` pixels to `output` pixels.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "bounds are clamped to [0, input], and normalized weights fit in i32"
)]
fn triangle_kernels(input: u32, output: u32) -> Vec<TriangleKernel> {
    let scale = f64::from(input) / f64::from(output);
    let filter_scale = scale.max(1.0);
    let support = filter_scale;
    let inv_scale = 1.0 / filter_scale;
    (0..output)
        .map(|out_i| {
            let center = (f64::from(out_i) + 0.5) * scale;
            let start = ((center - support).floor() as i64).max(0) as u32;
            let end = ((center + support).ceil() as i64).min(i64::from(input)) as u32;
            let weights_f: Vec<f64> = (start..end)
                .map(|x| {
                    let distance = ((f64::from(x) + 0.5 - center) * inv_scale).abs();
                    (1.0 - distance).max(0.0)
                })
                .collect();
            let sum: f64 = weights_f.iter().sum();
            let weights = weights_f
                .iter()
                .map(|&weight| {
                    let normalized = if sum == 0.0 { weight } else { weight / sum };
                    (normalized * f64::from(1_u32 << RESIZE_PRECISION_BITS)).round() as i32
                })
                .collect();
            TriangleKernel {
                start: start as usize,
                weights,
            }
        })
        .collect()
}

/// Rounds and clamps a fixed-point weighted sum to 8 bits.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "value is clamped to 0..=255"
)]
fn round_resize_u8(sum: i32) -> u8 {
    (sum >> RESIZE_PRECISION_BITS).clamp(0, i32::from(u8::MAX)) as u8
}

/// Resizes `image` to `new_width` by `new_height` pixels, or returns `None` if either the
/// image or target size is empty.
pub fn resize_exact(image: &RgbImage, new_width: u32, new_height: u32) -> Option<RgbImage> {
    let (width, height) = (image.width(), image.height());
    if width == 0 || height == 0 || new_width == 0 || new_height == 0 {
        return None;
    }
    if new_width == width && new_height == height {
        return Some(image.clone());
    }

    let (in_width, in_height) = (width as usize, height as usize);
    let (out_width, out_height) = (new_width as usize, new_height as usize);
    let half = 1_i32 << (RESIZE_PRECISION_BITS - 1);

    let out =
        RESIZE_SCRATCH.with_borrow_mut(|scratch| {
            let x_kernels: Rc<[TriangleKernel]> = scratch
                .kernels
                .get((width, new_width), || triangle_kernels(width, new_width));
            let y_kernels: Rc<[TriangleKernel]> = scratch.kernels.get((height, new_height), || {
                triangle_kernels(height, new_height)
            });

            let horiz_len = in_height.checked_mul(out_width)?.checked_mul(3)?;
            let out_len = out_height.checked_mul(out_width)?.checked_mul(3)?;
            scratch.horizontal.resize(horiz_len, 0);
            scratch.acc.resize(out_width * 3, 0);

            let raw = image.as_raw();
            for (in_row, out_row) in raw
                .chunks_exact(in_width * 3)
                .zip(scratch.horizontal.chunks_exact_mut(out_width * 3))
            {
                let in_pixels = in_row.as_chunks::<3>().0;
                let out_pixels = out_row.as_chunks_mut::<3>().0;
                for (dst, kernel) in out_pixels.iter_mut().zip(x_kernels.iter()) {
                    let (mut r, mut g, mut b) = (half, half, half);
                    for (&weight, pixel) in kernel.weights.iter().zip(&in_pixels[kernel.start..]) {
                        r += i32::from(pixel[0]) * weight;
                        g += i32::from(pixel[1]) * weight;
                        b += i32::from(pixel[2]) * weight;
                    }
                    dst[0] = round_resize_u8(r);
                    dst[1] = round_resize_u8(g);
                    dst[2] = round_resize_u8(b);
                }
            }

            let mut out = vec![0_u8; out_len];
            for (out_row, kernel) in out.chunks_exact_mut(out_width * 3).zip(y_kernels.iter()) {
                scratch.acc.fill(half);
                for (&weight, src_row) in kernel.weights.iter().zip(
                    scratch.horizontal[kernel.start * out_width * 3..].chunks_exact(out_width * 3),
                ) {
                    for (acc, &src) in scratch.acc.iter_mut().zip(src_row) {
                        *acc += i32::from(src) * weight;
                    }
                }
                for (dst, &acc) in out_row.iter_mut().zip(&scratch.acc) {
                    *dst = round_resize_u8(acc);
                }
            }
            Some(out)
        })?;

    RgbImage::from_raw(new_width, new_height, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_exact_produces_requested_dimensions() {
        let landscape = RgbImage::new(640, 480);
        let size = resize_exact(&landscape, 128, 128).map(|resized| resized.dimensions());
        assert_eq!(size, Some((128, 128)));
    }

    #[test]
    fn resize_rejects_empty_images() {
        assert!(resize_exact(&RgbImage::new(0, 10), 128, 128).is_none());
        assert!(resize_exact(&RgbImage::new(10, 10), 0, 128).is_none());
    }
}

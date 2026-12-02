//! SSCD, Meta's self-supervised copy detection model, following
//! <https://github.com/facebookresearch/sscd-copy-detection>.
//!
//! Each image is embedded as an L2-normalised 512-dimensional vector by `sscd_disc_mixup`,
//! quantised to int8 and run with ONNX Runtime. Images match when their embeddings' cosine
//! similarity is at least `threshold`. Matches chain: if A matches B and B matches C, all three
//! are one set.
//!
//! Embeddings are stored as int8, each with its own scale, and similarities are computed from
//! those. That is four times less memory to read for every pair than f32, so grouping large
//! sets is several times faster. Similarities are within about 0.003 of f32 ones, so the odd
//! pair right at the threshold can land on the other side of it.

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;
use std::sync::{Mutex, PoisonError};

use image::RgbImage;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::TensorRef;

use super::side_cache::SideCache;
use super::{PerceptualHash, group_matching};
use crate::images::DecodedImage;

/// Length images' shorter side is resized to, as SSCD's README recommends.
const SHORT_SIDE: u32 = 288;
/// The threshold SSCD's README gives for `sscd_disc_mixup`: pairs at or above it are copies
/// with 90% precision on DISC2021.
pub const DEFAULT_THRESHOLD: f32 = 0.75;

/// The ONNX Runtime environment, made on first use. ONNX Runtime allows one per process, even
/// after it is dropped, so every [`Sscd`] shares it.
static ENVIRONMENT: Mutex<Option<Environment>> = Mutex::new(None);

/// SSCD, matching embeddings with cosine similarity of at least `threshold`.
pub struct Sscd {
    /// `Session::run` needs exclusive access, so images are embedded one at a time. Each run
    /// uses every thread, and the other threads decode images in the meantime.
    session: Mutex<Session>,
    /// Lowest cosine similarity at which two embeddings match.
    pub threshold: f32,
}

impl Sscd {
    /// Loads ONNX Runtime from `library` (its `onnxruntime` shared library), then the model
    /// from `model`, an ONNX model made by `dev/quantize_sscd_onnx.py` (SSCD) or
    /// `dev/export_mobilenetv4_onnx.py` (the distilled `MobileNetV4` student). It takes 8-bit RGB
    /// pixels already resized for SSCD, as a (1, height, width, 3) tensor, and normalises them
    /// itself.
    ///
    /// ONNX Runtime is loaded once per process; later calls use the library first loaded.
    pub fn new(library: &Path, model: &Path, threads: usize) -> Result<Self, String> {
        let environment = environment(library)?;
        let session = Session::builder(&environment)
            .map_err(|err| err.to_string())?
            .with_intra_threads(threads)
            .map_err(|err| err.to_string())?
            // Idle threads would otherwise busy-wait for the next run, taking CPU from the
            // threads decoding images
            .with_intra_op_spinning(false)
            .map_err(|err| err.to_string())?
            .commit_from_file(model)
            .map_err(|err| err.to_string())?;
        Ok(Self {
            session: Mutex::new(session),
            threshold: DEFAULT_THRESHOLD,
        })
    }
}

/// The process's ONNX Runtime environment, loading ONNX Runtime from `library` and making the
/// environment if this is the first call to succeed.
fn environment(library: &Path) -> Result<Environment, String> {
    // Held while the environment is made, so two threads can't both try to make one
    let mut shared = ENVIRONMENT.lock().unwrap_or_else(PoisonError::into_inner);
    let environment = if let Some(environment) = &*shared {
        environment.clone()
    } else {
        let created = ort::init_from(library)
            .map_err(|err| err.to_string())?
            .with_name("immaculate")
            .build()
            .map_err(|err| err.to_string())?;
        *shared = Some(created.clone());
        created
    };
    drop(shared);
    Ok(environment)
}

/// An embedding quantised to int8: each value is `values[i] * scale`.
pub struct Embedding {
    values: Vec<i8>,
    scale: f32,
}

impl Embedding {
    /// Quantises `embedding`, scaling its largest magnitude to 127.
    fn new(embedding: &[f32]) -> Self {
        let max = embedding
            .iter()
            .fold(0.0_f32, |max, value| max.max(value.abs()));
        let scale = max / 127.0;
        let values = embedding
            .iter()
            .map(|value| {
                if scale > 0.0 {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "values round to within -127..=127"
                    )]
                    let quantised = (value / scale).round() as i8;
                    quantised
                } else {
                    0
                }
            })
            .collect();
        Self { values, scale }
    }

    /// Cosine similarity with `other`, as both are L2-normalised.
    #[expect(
        clippy::cast_precision_loss,
        reason = "the dot product of 512 values is at most 512 * 127^2, exact in an f32"
    )]
    fn similarity(&self, other: &Self) -> f32 {
        dot_i8(&self.values, &other.values) as f32 * self.scale * other.scale
    }
}

impl PerceptualHash for Sscd {
    type Hash = Embedding;
    type Error = ort::Error;

    /// Returns `None` if the image is empty, and an error if the model fails to run.
    fn hash(&self, image: &DecodedImage) -> Result<Option<Embedding>, ort::Error> {
        let Some(resized) = resize(image.rgb()) else {
            return Ok(None);
        };
        let shape = [1, resized.height() as usize, resized.width() as usize, 3];
        let input = TensorRef::from_array_view((shape, resized.as_raw().as_slice()))?;

        // Only poisoned if another thread panicked, which fails the whole search anyway
        let mut session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
        let outputs = session.run(ort::inputs![input])?;
        let (_, embedding) = outputs[0].try_extract_tensor::<f32>()?;
        let embedding = Embedding::new(embedding);
        drop(outputs);
        drop(session);
        Ok(Some(embedding))
    }

    fn group(&self, hashes: &[(usize, &Embedding)]) -> Vec<Vec<usize>> {
        group_matching(hashes, |a, b| a.similarity(b) >= self.threshold)
    }
}

/// Fractional bits in fixed-point Triangle resize weights.
const RESIZE_PRECISION_BITS: u32 = 14;

/// Fixed-point Triangle filter weights for one output pixel along an axis.
struct TriangleKernel {
    start: usize,
    weights: Vec<i32>,
}

/// Reusable scratch buffers and cached filter kernels for [`resize`].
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

/// The image as RGB with its shorter side resized to [`SHORT_SIDE`], as SSCD's README resizes
/// images, or `None` if it is empty.
fn resize(image: &RgbImage) -> Option<RgbImage> {
    let (width, height) = (image.width(), image.height());
    if width == 0 || height == 0 {
        return None;
    }
    // As torchvision's Resize does, the longer side is scaled in proportion and truncated
    let scale = |long: u32, short: u32| {
        u32::try_from(u64::from(SHORT_SIDE) * u64::from(long) / u64::from(short)).ok()
    };
    let (new_width, new_height) = if width <= height {
        (SHORT_SIDE, scale(height, width)?)
    } else {
        (scale(width, height)?, SHORT_SIDE)
    };
    if new_width == width && new_height == height {
        return Some(image.clone());
    }

    let (in_width, in_height) = (width as usize, height as usize);
    let (out_width, out_height) = (new_width as usize, new_height as usize);
    let half = 1_i32 << (RESIZE_PRECISION_BITS - 1);

    let out = RESIZE_SCRATCH.with_borrow_mut(|scratch| {
        let x_kernels: Rc<[TriangleKernel]> = scratch
            .kernels
            .get((width, new_width), || triangle_kernels(width, new_width));
        let y_kernels: Rc<[TriangleKernel]> = scratch
            .kernels
            .get((height, new_height), || triangle_kernels(height, new_height));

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
            for (&weight, src_row) in kernel
                .weights
                .iter()
                .zip(scratch.horizontal[kernel.start * out_width * 3..].chunks_exact(out_width * 3))
            {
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

/// Dot product of int8 vectors.
///
/// Summed in 16 lanes of i16 products, which the compiler vectorises as multiply-adds.
fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    let mut lanes = [0_i32; 16];
    let ((a_chunks, a_tail), (b_chunks, b_tail)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    let tail: i32 = a_tail
        .iter()
        .zip(b_tail)
        .map(|(&x, &y)| i32::from(x) * i32::from(y))
        .sum();
    for (a, b) in a_chunks.iter().zip(b_chunks) {
        for lane in 0..16 {
            lanes[lane] += i32::from(i16::from(a[lane]) * i16::from(b[lane]));
        }
    }
    lanes.iter().sum::<i32>() + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unit vector of `len` values.
    fn unit(len: u16, value: impl Fn(f32) -> f32) -> Vec<f32> {
        let vector: Vec<f32> = (0..len).map(|i| value(f32::from(i))).collect();
        let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
        vector.iter().map(|x| x / norm).collect()
    }

    #[test]
    fn dot_i8_matches_naive_sum() {
        let a: Vec<i8> = (-127..=127).cycle().take(515).collect();
        let b: Vec<i8> = (-127..=127).rev().step_by(7).cycle().take(515).collect();
        let naive: i32 = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| i32::from(x) * i32::from(y))
            .sum();
        assert_eq!(dot_i8(&a, &b), naive);
    }

    #[test]
    fn similarity_is_close_to_f32_cosine() {
        let a = unit(512, f32::sin);
        let b = unit(512, |i| 0.3_f32.mul_add(i.cos(), (i * 1.01).sin()));
        let exact: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let quantised = Embedding::new(&a).similarity(&Embedding::new(&b));
        assert!((quantised - exact).abs() < 0.01, "{quantised} vs {exact}");
        assert!((Embedding::new(&a).similarity(&Embedding::new(&a)) - 1.0).abs() < 0.01);
    }

    #[test]
    fn zero_embedding_matches_nothing() {
        let zero = Embedding::new(&[0.0; 512]);
        assert!(zero.similarity(&Embedding::new(&unit(512, f32::sin))).abs() < f32::EPSILON);
    }

    #[test]
    fn resize_resizes_shorter_side_to_288() {
        let landscape = RgbImage::new(640, 480);
        let size = resize(&landscape).map(|resized| resized.dimensions());
        assert_eq!(size, Some((384, 288)));

        let portrait = RgbImage::new(100, 333);
        let size = resize(&portrait).map(|resized| resized.dimensions());
        // 288 * 333 / 100 = 959.04, truncated
        assert_eq!(size, Some((288, 959)));
    }

    #[test]
    fn resize_rejects_empty_images() {
        assert!(resize(&RgbImage::new(0, 10)).is_none());
    }
}

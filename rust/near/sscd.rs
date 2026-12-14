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

use std::path::Path;

use ort::value::TensorRef;

use super::{PerceptualHash, group_matching};
use crate::images::DecodedImage;
use crate::onnx::SessionPool;
use crate::resize::resize_exact;

/// Width and height images are resized to for SSCD (fixed square avoids dynamic-shape overhead
/// and benchmarks faster with higher F1 on Copydays and DISC2021 than `resize_short_side(288)`).
const INPUT_SIZE: u32 = 224;
/// The threshold SSCD's README gives for `sscd_disc_mixup`: pairs at or above it are copies
/// with 90% precision on DISC2021.
pub const DEFAULT_THRESHOLD: f32 = 0.75;

/// SSCD, matching embeddings with cosine similarity of at least `threshold`.
pub struct Sscd {
    /// Pool of single-threaded sessions so worker threads can embed images concurrently.
    sessions: SessionPool,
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
        let sessions = SessionPool::new(library, model, threads)?;
        Ok(Self {
            sessions,
            threshold: DEFAULT_THRESHOLD,
        })
    }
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
        let Some(resized) = resize_exact(image.rgb(), INPUT_SIZE, INPUT_SIZE) else {
            return Ok(None);
        };
        let shape = [1, INPUT_SIZE as usize, INPUT_SIZE as usize, 3];
        let input = TensorRef::from_array_view((shape, resized.as_raw().as_slice()))?;

        let mut session = self.sessions.checkout()?;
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
}

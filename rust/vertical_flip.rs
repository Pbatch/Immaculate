//! Upside-down (vertically flipped) image detection using a lightweight ONNX classifier.
//!
//! Each image is resized to [`INPUT_SIZE`] by [`INPUT_SIZE`] (stretched to preserve top and
//! bottom edges where orientation cues live) and scored by a `MobileNetV4` Conv-S binary
//! classifier. Images whose predicted flip probability is at least `confidence` are flagged.

use std::path::Path;

use ort::value::TensorRef;
use pyo3::FromPyObject;

use crate::images::DecodedImage;
use crate::onnx::SessionPool;
use crate::resize::resize_exact;

/// Width and height images are resized to for the vertical-flip classifier.
pub const INPUT_SIZE: u32 = 128;
/// Default probability threshold above which an image is flagged as vertically flipped.
pub const DEFAULT_CONFIDENCE: f32 = 0.9;

/// Settings for the vertical-flip check, read from `immaculate.VerticallyFlipped`.
#[derive(Clone, Copy, FromPyObject)]
pub struct Settings {
    /// Minimum predicted probability, from 0 to 1, to flag an image as vertically flipped.
    #[pyo3(attribute)]
    pub confidence: f32,
}

/// Vertical-flip detector backed by a pool of ONNX Runtime sessions.
pub struct VerticalFlip {
    /// Pool of single-threaded sessions so worker threads can score images concurrently.
    sessions: SessionPool,
    /// Minimum probability at which an image is flagged as vertically flipped.
    confidence: f32,
}

impl VerticalFlip {
    /// Loads ONNX Runtime from `library` (if not already loaded) and the classifier from
    /// `model`, an ONNX model made by `dev/export_vertical_flip_onnx.py`. It takes 8-bit RGB
    /// pixels resized to `(1, 128, 128, 3)`, normalises them itself, and outputs a `(1, 1)`
    /// `f32` probability of being vertically flipped.
    pub fn new(
        library: &Path,
        model: &Path,
        confidence: f32,
        threads: usize,
    ) -> Result<Self, String> {
        let sessions = SessionPool::new(library, model, threads)?;
        Ok(Self {
            sessions,
            confidence,
        })
    }

    /// Returns whether `image` is predicted to be vertically flipped with at least
    /// `self.confidence` probability.
    pub fn is_flipped(&self, image: &DecodedImage) -> Result<bool, ort::Error> {
        let Some(resized) = resize_exact(image.rgb(), INPUT_SIZE, INPUT_SIZE) else {
            return Ok(false);
        };
        let shape = [1, INPUT_SIZE as usize, INPUT_SIZE as usize, 3];
        let input = TensorRef::from_array_view((shape, resized.as_raw().as_slice()))?;

        let mut session = self.sessions.checkout()?;
        let outputs = session.run(ort::inputs![input])?;
        let (_, probabilities) = outputs[0].try_extract_tensor::<f32>()?;
        let flipped = probabilities
            .first()
            .is_some_and(|&probability| probability >= self.confidence);
        drop(outputs);
        drop(session);
        Ok(flipped)
    }
}

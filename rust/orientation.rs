//! Misoriented (rotated 90°, 180°, or 270°) image detection using a lightweight ONNX classifier.
//!
//! Each image is resized to [`INPUT_SIZE`] by [`INPUT_SIZE`] (stretched to preserve edges where
//! orientation cues live) and scored by a 4-way `MobileNetV4` Conv-S classifier outputting
//! `[0°, 90° CW, 180°, 270° CW]` probabilities. Images whose highest non-upright probability is
//! at least `confidence` are flagged with their clockwise rotation (`90`, `180`, or `270`, which
//! is also the counter-clockwise rotation needed by Pillow's `Image.rotate(angle, expand=True)`
//! to make the image upright).

use std::path::Path;

use ort::value::TensorRef;
use pyo3::FromPyObject;

use crate::images::DecodedImage;
use crate::onnx::SessionPool;
use crate::resize::resize_exact;

/// Width and height images are resized to for the orientation classifier.
pub const INPUT_SIZE: u32 = 192;
/// Default probability threshold above which an image is flagged as misoriented.
pub const DEFAULT_CONFIDENCE: f32 = 0.9;

/// Settings for the orientation check, read from `immaculate.Misoriented`.
#[derive(Clone, Copy, FromPyObject)]
pub struct Settings {
    /// Minimum predicted probability, from 0 to 1, to flag an image as misoriented.
    #[pyo3(attribute)]
    pub confidence: f32,
}

/// Orientation detector backed by a pool of ONNX Runtime sessions.
pub struct Orientation {
    /// Pool of single-threaded sessions so worker threads can score images concurrently.
    sessions: SessionPool,
    /// Minimum probability at which an image is flagged as misoriented.
    confidence: f32,
}

impl Orientation {
    /// Loads ONNX Runtime from `library` (if not already loaded) and the classifier from
    /// `model`, an ONNX model made by `dev/export_vertical_flip_onnx.py --mode orientation`.
    /// It takes 8-bit RGB pixels resized to `(1, 192, 192, 3)`, normalises them itself, and
    /// outputs `(1, 4)` `f32` probabilities in clockwise order `[0°, 90°, 180°, 270°]`.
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

    /// Returns the predicted clockwise rotation (`90`, `180`, or `270`) if its probability is
    /// at least `self.confidence`, or `None` if the image appears upright or ambiguous.
    pub fn detect(&self, image: &DecodedImage) -> Result<Option<u16>, ort::Error> {
        let Some(resized) = resize_exact(image.rgb(), INPUT_SIZE, INPUT_SIZE) else {
            return Ok(None);
        };
        let shape = [1, INPUT_SIZE as usize, INPUT_SIZE as usize, 3];
        let input = TensorRef::from_array_view((shape, resized.as_raw().as_slice()))?;

        let mut session = self.sessions.checkout()?;
        let outputs = session.run(ort::inputs![input])?;
        let (_, probabilities) = outputs[0].try_extract_tensor::<f32>()?;
        let misoriented = best_wrong_angle(probabilities, self.confidence);
        drop(outputs);
        drop(session);
        Ok(misoriented)
    }
}

/// Picks the highest-probability wrong orientation (`90`, `180`, or `270`) from `[p0, p90, p180, p270]`
/// if it meets `confidence`.
fn best_wrong_angle(probabilities: &[f32], confidence: f32) -> Option<u16> {
    let [_, p90, p180, p270] = probabilities else {
        return None;
    };
    let mut best_angle = 90_u16;
    let mut best_prob = *p90;
    if *p180 > best_prob {
        best_angle = 180;
        best_prob = *p180;
    }
    if *p270 > best_prob {
        best_angle = 270;
        best_prob = *p270;
    }
    (best_prob >= confidence).then_some(best_angle)
}

#[cfg(test)]
mod tests {
    use super::best_wrong_angle;

    #[test]
    fn picks_highest_wrong_angle_meeting_threshold() {
        assert_eq!(best_wrong_angle(&[0.95, 0.02, 0.02, 0.01], 0.9), None);
        assert_eq!(best_wrong_angle(&[0.02, 0.93, 0.03, 0.02], 0.9), Some(90));
        assert_eq!(best_wrong_angle(&[0.02, 0.03, 0.92, 0.03], 0.9), Some(180));
        assert_eq!(best_wrong_angle(&[0.01, 0.02, 0.03, 0.94], 0.9), Some(270));
        // Orientation-invariant images produce uniform ~0.25 and are never flagged
        assert_eq!(best_wrong_angle(&[0.25, 0.25, 0.25, 0.25], 0.5), None);
    }
}

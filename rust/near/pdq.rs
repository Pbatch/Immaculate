//! PDQ, Meta's perceptual hash for photos, following the reference implementation at
//! <https://github.com/facebook/ThreatExchange/tree/main/pdq>.
//!
//! Images match when their 256-bit hashes differ in at most `threshold` bits, comparing every
//! rotation and flip of one image against the other. Matches chain: if A matches B and B
//! matches C, all three are one set.

use std::cell::RefCell;
use std::collections::HashMap;
use std::convert::Infallible;
use std::f64::consts::PI;
use std::rc::Rc;
use std::sync::LazyLock;

use super::multi_index::MultiIndex;
use super::{PerceptualHash, group_matching, group_with};
use crate::images::DecodedImage;
use crate::side_cache::SideCache;
use image::RgbImage;

/// Side length images are filtered and decimated to before the DCT.
const BUFFER_SIZE: usize = 64;
/// Side length of the block of DCT coefficients, giving `DCT_SIZE²` bits.
const DCT_SIZE: usize = 16;
/// Number of times the box filter is applied along rows then columns.
const JAROSZ_PASSES: usize = 2;
/// Meta's recommended match threshold, out of 256 bits.
pub const DEFAULT_THRESHOLD: u32 = 31;
/// Below this many unique hashes, brute-force pairwise comparison beats building a 4 MiB
/// [`MultiIndex`].
const MULTI_INDEX_MIN_HASHES: usize = 1024;

/// A 256-bit hash. Bit `k` is bit `k % 64` of word `k / 64`.
pub type Bits = [u64; 4];
/// An image's hash in each of the 8 rotations and flips, starting with the image as it is.
pub type Orientations = [Bits; 8];

/// 16x64 DCT-II matrix, skipping the DC row: `sqrt(2/64) cos(π/128 (i+1)(2j+1))`.
static DCT_MATRIX: LazyLock<[[f32; BUFFER_SIZE]; DCT_SIZE]> = LazyLock::new(|| {
    let scale = (2.0 / 64.0_f64).sqrt();
    let mut matrix = [[0.0; BUFFER_SIZE]; DCT_SIZE];
    for (row, i) in matrix.iter_mut().zip(1_u32..) {
        for (value, j) in row.iter_mut().zip(0_u32..) {
            let angle = PI / 128.0 * f64::from(i) * f64::from(2 * j + 1);
            // The reference implementation also stores the matrix as floats
            #[expect(clippy::cast_possible_truncation, reason = "values are in [-1, 1]")]
            let value_f32 = (scale * angle.cos()) as f32;
            *value = value_f32;
        }
    }
    matrix
});

/// PDQ, matching hashes within `threshold` bits in any rotation or flip.
pub struct Pdq {
    /// Most bits two hashes can differ in and still match.
    pub threshold: u32,
}

impl Default for Pdq {
    fn default() -> Self {
        Self {
            threshold: DEFAULT_THRESHOLD,
        }
    }
}

impl PerceptualHash for Pdq {
    type Hash = Orientations;
    type Error = Infallible;

    /// Returns `None` if the image is empty.
    fn hash(&self, image: &DecodedImage) -> Result<Option<Orientations>, Infallible> {
        let Some(coefficients) = dct_coefficients(image.rgb()) else {
            return Ok(None);
        };
        // The DCT of a flipped or transposed image is the original DCT with some signs flipped
        // and/or transposed, so the other orientations don't need hashing from scratch. Each
        // coefficient's row (column) frequency is i + 1 (j + 1); flipping vertically
        // (horizontally) negates the coefficients with odd row (column) frequency.
        let mut orientations = [Bits::default(); 8];
        for (orientation, bits) in orientations.iter_mut().enumerate() {
            let transpose = orientation & 4 != 0;
            let flip_vertical = orientation & 2 != 0;
            let flip_horizontal = orientation & 1 != 0;
            let mut oriented = [[0.0; DCT_SIZE]; DCT_SIZE];
            for (i, row) in oriented.iter_mut().enumerate() {
                for (j, value) in row.iter_mut().enumerate() {
                    let (u, v) = if transpose { (j, i) } else { (i, j) };
                    // Frequencies are u + 1 and v + 1, so even u and v are odd frequencies
                    let odd_row_frequency = u % 2 == 0;
                    let odd_column_frequency = v % 2 == 0;
                    let negate = (flip_vertical && odd_row_frequency)
                        != (flip_horizontal && odd_column_frequency);
                    let coefficient = coefficients[u][v];
                    *value = if negate { -coefficient } else { coefficient };
                }
            }
            *bits = to_bits(&oriented);
        }
        Ok(Some(orientations))
    }

    fn group(&self, hashes: &[(usize, &Orientations)]) -> Vec<Vec<usize>> {
        // Deduplicate identical unrotated hashes first so large clusters of identical images
        // collapse to one entry in the index and avoid quadratic duplicate checks.
        let mut by_bits: HashMap<Bits, usize> = HashMap::with_capacity(hashes.len());
        let mut unique: Vec<(usize, &Orientations)> = Vec::with_capacity(hashes.len());
        let mut members: Vec<Vec<usize>> = Vec::with_capacity(hashes.len());
        for &(index, orientations) in hashes {
            if let Some(&uid) = by_bits.get(&orientations[0]) {
                members[uid].push(index);
            } else {
                let uid = unique.len();
                by_bits.insert(orientations[0], uid);
                unique.push((uid, orientations));
                members.push(vec![index]);
            }
        }

        let brute_force = || {
            group_matching(&unique, |orientations, other| {
                orientations
                    .iter()
                    .any(|bits| distance(bits, &other[0]) <= self.threshold)
            })
        };
        let unique_groups = if unique.len() < MULTI_INDEX_MIN_HASHES {
            brute_force()
        } else {
            let unrotated = unique
                .iter()
                .map(|(_, orientations)| orientations[0])
                .collect();
            MultiIndex::new(unrotated, self.threshold).map_or_else(brute_force, |index| {
                // Each unique image's orientations against later unique images as they are
                group_with(&unique, |a, sets| {
                    for bits in unique[a].1 {
                        index.find(bits, a + 1, |b| sets.union(a, b));
                    }
                })
            })
        };

        let mut merged = vec![false; unique.len()];
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for group in unique_groups {
            let mut combined = Vec::new();
            for uid in group {
                merged[uid] = true;
                combined.extend_from_slice(&members[uid]);
            }
            combined.sort_unstable();
            groups.push(combined);
        }
        // Clusters of identical hashes that matched no other unique hash
        for (uid, member_indices) in members.into_iter().enumerate() {
            if !merged[uid] && member_indices.len() > 1 {
                groups.push(member_indices);
            }
        }
        groups.sort_unstable_by_key(|group| group[0]);
        groups
    }
}

/// Number of bits that differ.
pub fn distance(a: &Bits, b: &Bits) -> u32 {
    a.iter().zip(b).map(|(a, b)| (a ^ b).count_ones()).sum()
}

/// Formats a hash as 64 hex digits, as Meta's tools do.
#[expect(
    clippy::format_collect,
    reason = "only used for single hashes; `write!` would need its infallible error handled"
)]
pub fn to_hex(bits: &Bits) -> String {
    // Meta stores the hash as 16-bit words with bit k in word k / 16, printed last word first
    (0..16)
        .rev()
        .map(|word| format!("{:04x}", (bits[word / 4] >> (16 * (word % 4))) & 0xffff))
        .collect()
}

/// The 16x16 low-frequency DCT coefficients of the image's luma, after blurring it with a
/// box filter and decimating it to 64x64, or `None` if the image is empty.
fn dct_coefficients(rgb: &RgbImage) -> Option<[[f32; DCT_SIZE]; DCT_SIZE]> {
    let decimated = decimated_luma(rgb)?;

    // B = D A Dᵀ
    let dct = &*DCT_MATRIX;
    let mut partial = [[0.0f32; BUFFER_SIZE]; DCT_SIZE];
    for (i, row) in partial.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = (0..BUFFER_SIZE).map(|k| dct[i][k] * decimated[k][j]).sum();
        }
    }
    let mut coefficients = [[0.0f32; DCT_SIZE]; DCT_SIZE];
    for (i, row) in coefficients.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = (0..BUFFER_SIZE).map(|k| partial[i][k] * dct[j][k]).sum();
        }
    }
    Some(coefficients)
}

/// The image's luma, blurred and decimated to 64x64, or `None` if the image is empty.
///
/// The reference implementation converts the whole image to luma, blurs it with
/// `JAROSZ_PASSES` box filters along rows and columns, then samples a 64x64 grid. That is
/// linear and separable, so each sample is a weighted sum of luma along each axis
/// ([`axis_taps`]). Applying the weights directly takes one pass over the image and never
/// stores it as floats. The result differs from the reference only by float rounding.
fn decimated_luma(rgb: &RgbImage) -> Option<[[f32; BUFFER_SIZE]; BUFFER_SIZE]> {
    let columns = usize::try_from(rgb.width()).ok()?;
    let rows = usize::try_from(rgb.height()).ok()?;
    if rows == 0 || columns == 0 {
        return None;
    }
    let column_taps = cached_axis_taps(columns);
    let row_taps = cached_axis_taps(rows);
    let mut row_used = vec![false; rows];
    for tap in row_taps.iter() {
        row_used[tap.start..tap.start + tap.weights.len()].fill(true);
    }

    // Each used row, reduced to the 64 sampled columns
    let mut sampled_rows = vec![[0.0f32; BUFFER_SIZE]; rows];
    let mut luma = vec![0.0f32; columns];
    for ((pixels, sampled), _) in rgb
        .rows()
        .zip(&mut sampled_rows)
        .zip(&row_used)
        .filter(|(_, used)| **used)
    {
        for (value, pixel) in luma.iter_mut().zip(pixels) {
            let [r, g, b] = pixel.0.map(f32::from);
            // Separate multiplies and adds, as in the reference implementation. mul_add
            // would also be slow: release builds target CPUs without FMA instructions.
            #[expect(clippy::suboptimal_flops, reason = "see above")]
            let weighted = 0.299 * r + 0.587 * g + 0.114 * b;
            *value = weighted;
        }
        for (value, tap) in sampled.iter_mut().zip(column_taps.iter()) {
            *value = tap.apply(&luma);
        }
    }

    let mut decimated = [[0.0f32; BUFFER_SIZE]; BUFFER_SIZE];
    #[expect(clippy::suboptimal_flops, reason = "mul_add is slow without FMA")]
    for (out, tap) in decimated.iter_mut().zip(row_taps.iter()) {
        for (&weight, sampled) in tap.weights.iter().zip(&sampled_rows[tap.start..]) {
            for (value, &sample) in out.iter_mut().zip(sampled) {
                *value += weight * sample;
            }
        }
    }
    Some(decimated)
}

/// The weights one decimated sample gives a run of consecutive pixels along an axis.
struct Tap {
    start: usize,
    weights: Vec<f32>,
}

/// Running sums [`Tap::apply`] keeps, which the compiler can add in parallel with SIMD.
/// It won't split a single float sum itself, since that changes how the sum rounds.
const TAP_LANES: usize = 8;

impl Tap {
    fn apply(&self, values: &[f32]) -> f32 {
        let values = &values[self.start..self.start + self.weights.len()];
        let (weight_chunks, weight_remainder) = self.weights.as_chunks::<TAP_LANES>();
        let (value_chunks, value_remainder) = values.as_chunks::<TAP_LANES>();
        let mut sums = [0.0f32; TAP_LANES];
        for (weights, values) in weight_chunks.iter().zip(value_chunks) {
            for ((sum, weight), value) in sums.iter_mut().zip(weights).zip(values) {
                *sum += weight * value;
            }
        }
        let remainder: f32 = weight_remainder
            .iter()
            .zip(value_remainder)
            .map(|(weight, value)| weight * value)
            .sum();
        sums.iter().sum::<f32>() + remainder
    }
}

thread_local! {
    /// Each thread's [`axis_taps`] by side length.
    static TAPS: RefCell<SideCache<usize, Tap>> = RefCell::default();
}

/// [`axis_taps`] for `length`, computed once per side length on each thread.
fn cached_axis_taps(length: usize) -> Rc<[Tap]> {
    TAPS.with_borrow_mut(|cache| cache.get(length, || axis_taps(length)))
}

/// The weights each of the 64 samples along an axis of `length` pixels gives each pixel,
/// after `JAROSZ_PASSES` box filters.
///
/// Starting from the sampled pixel, each pass spreads every weight evenly over the inputs
/// the box filter averages for that output (the transposed filter), using a difference array
/// so each pass is linear in the active span rather than quadratic.
fn axis_taps(length: usize) -> Vec<Tap> {
    let window = window_size(length);
    let mut weights = Vec::new();
    let mut diff = Vec::new();
    (0..BUFFER_SIZE)
        .map(|i| {
            let sample = sample_index(i, length);
            let (mut first, mut last) = (sample, sample);
            weights.clear();
            weights.push(1.0_f64);
            for _ in 0..JAROSZ_PASSES {
                let (new_first, _) = box_range(first, length, window);
                let (_, new_last) = box_range(last, length, window);
                let span = new_last - new_first + 1;
                diff.clear();
                diff.resize(span + 1, 0.0_f64);
                for (offset, &weight) in weights.iter().enumerate() {
                    let (low, high) = box_range(first + offset, length, window);
                    #[expect(clippy::cast_precision_loss, reason = "windows are small")]
                    let share = weight / (high - low + 1) as f64;
                    diff[low - new_first] += share;
                    diff[high - new_first + 1] -= share;
                }
                weights.clear();
                let mut running = 0.0_f64;
                for &delta in &diff[..span] {
                    running += delta;
                    weights.push(running);
                }
                (first, last) = (new_first, new_last);
            }
            #[expect(clippy::cast_possible_truncation, reason = "weights are in [0, 1]")]
            let weights = weights.iter().map(|&w| w as f32).collect();
            Tap {
                start: first,
                weights,
            }
        })
        .collect()
}

/// Box filter window size for shrinking `dimension` to 64, rounded up.
const fn window_size(dimension: usize) -> usize {
    dimension.div_ceil(2 * BUFFER_SIZE)
}

/// The first and last inputs the reference box filter averages for `output`: a `window`-wide
/// window roughly centered on it, cut off at the edges.
const fn box_range(output: usize, length: usize, window: usize) -> (usize, usize) {
    let end = output + window / 2 + 1;
    let low = end.saturating_sub(window);
    let high = if end < length { end - 1 } else { length - 1 };
    (low, high)
}

/// The pixel sampled for the `i`th of 64 decimated values: (i + 0.5) * length / 64,
/// rounded down.
const fn sample_index(i: usize, length: usize) -> usize {
    (2 * i + 1) * length / (2 * BUFFER_SIZE)
}

/// Sets each bit where the coefficient is above the median, in row-major order.
fn to_bits(coefficients: &[[f32; DCT_SIZE]; DCT_SIZE]) -> Bits {
    let mut values = [0.0f32; DCT_SIZE * DCT_SIZE];
    for (value, &coefficient) in values.iter_mut().zip(coefficients.iter().flatten()) {
        *value = coefficient;
    }
    // The reference implementation's Torben median picks the lower of the two middle values
    let middle = values.len() / 2 - 1;
    let (_, &mut median, _) = values.select_nth_unstable_by(middle, f32::total_cmp);

    let mut bits = Bits::default();
    for (k, &coefficient) in coefficients.iter().flatten().enumerate() {
        if coefficient > median {
            bits[k / 64] |= 1 << (k % 64);
        }
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::XorShift;

    /// The reference implementation's box filter: the mean of a `window`-wide window around
    /// each value, shrinking at the edges.
    fn box_filter(input: &[f32], window: usize) -> Vec<f32> {
        let half_window = window / 2 + 1;
        let mut output = Vec::with_capacity(input.len());
        let mut sum = 0.0;
        let mut count = 0.0;
        let mut left = 0;
        for (right, &value) in input.iter().enumerate() {
            sum += value;
            if right >= window {
                sum -= input[left];
                left += 1;
            } else {
                count += 1.0;
            }
            if right + 1 >= half_window {
                output.push(sum / count);
            }
        }
        while output.len() < input.len() {
            sum -= input[left];
            left += 1;
            count -= 1.0;
            output.push(sum / count);
        }
        output
    }

    #[test]
    fn group_matches_comparing_every_pair() {
        // Test both below and above `MULTI_INDEX_MIN_HASHES` so both the brute-force and
        // `MultiIndex` paths (plus deduplication of identical hashes) are covered.
        for base_count in [300, 600] {
            let mut rng = XorShift(0x2545_f491_4f6c_dd1d);
            // Unrelated images, near copies of each other, and one large set of identical hashes
            let mut hashes: Vec<Orientations> = (0..base_count)
                .map(|_| [(); 8].map(|()| rng.bits()))
                .collect();
            for position in 0..base_count {
                let mut copy = hashes[position];
                for bit in 0..position % 60 {
                    copy[0][bit / 64] ^= 1 << (bit % 64);
                }
                copy.swap(0, position % 8);
                hashes.push(copy);
            }
            hashes.extend(std::iter::repeat_n(hashes[7], 500));

            let indexed: Vec<(usize, &Orientations)> = hashes.iter().enumerate().collect();
            let pdq = Pdq::default();
            let expected = group_matching(&indexed, |orientations, other| {
                orientations
                    .iter()
                    .any(|bits| distance(bits, &other[0]) <= pdq.threshold)
            });
            assert!(expected.iter().any(|group| group.len() > 500));
            assert_eq!(pdq.group(&indexed), expected);
        }
    }

    #[test]
    fn taps_match_repeated_box_filters() {
        for length in [1, 2, 7, 63, 64, 65, 129, 480, 640, 1001, 2879] {
            #[expect(clippy::cast_precision_loss, reason = "small test values")]
            let values: Vec<f32> = (0..length).map(|i| ((i * 7919) % 256) as f32).collect();
            let mut filtered = values.clone();
            for _ in 0..JAROSZ_PASSES {
                filtered = box_filter(&filtered, window_size(length));
            }
            for (i, tap) in axis_taps(length).iter().enumerate() {
                let expected = filtered[sample_index(i, length)];
                let actual = tap.apply(&values);
                assert!(
                    (expected - actual).abs() <= 1e-3 * expected.abs().max(1.0),
                    "length {length}, sample {i}: {expected} != {actual}"
                );
            }
        }
    }
}

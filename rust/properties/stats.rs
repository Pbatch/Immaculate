//! Statistics the checks share: standard deviations, the Laplacian and percentiles.

use image::GrayImage;

/// The standard deviation of the image's Laplacian, 4 times each inner pixel less its 4
/// nearest neighbours, or `None` if the image has no inner pixels.
pub fn laplacian_spread(image: &GrayImage) -> Option<f64> {
    let (width, height) = (image.width() as usize, image.height() as usize);
    if width < 3 || height < 3 {
        return None;
    }
    let raw = image.as_raw();
    let mut sum = 0_i64;
    let mut sum_squares = 0_u64;
    for y in 1..height - 1 {
        let prev = &raw[(y - 1) * width..y * width];
        let curr = &raw[y * width..(y + 1) * width];
        let next = &raw[(y + 1) * width..(y + 2) * width];
        // A row of up to 256 pixels has at most 256 * 1020^2 < 2^29, fitting in u32,
        // and larger thumbnails are summed in u64 per row.
        let mut row_sum = 0_i64;
        let mut row_squares = 0_u64;
        for x in 1..width - 1 {
            let laplacian = 4 * i32::from(curr[x])
                - i32::from(curr[x - 1])
                - i32::from(curr[x + 1])
                - i32::from(prev[x])
                - i32::from(next[x]);
            row_sum += i64::from(laplacian);
            row_squares += u64::from((laplacian * laplacian).unsigned_abs());
        }
        sum += row_sum;
        sum_squares += row_squares;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "thumbnail pixel counts and Laplacian sums are far below 2^53"
    )]
    let (count, sum, sum_squares) = (
        ((width - 2) * (height - 2)) as f64,
        sum as f64,
        sum_squares as f64,
    );
    let mean = sum / count;
    Some(mean.mul_add(-mean, sum_squares / count).max(0.0).sqrt())
}

/// Running sums for a population standard deviation.
#[derive(Default)]
pub struct Moments {
    count: u64,
    sum: u64,
    sum_squares: u64,
}

impl Moments {
    pub fn add_u8(&mut self, value: u8) {
        let value = u64::from(value);
        self.count += 1;
        self.sum += value;
        self.sum_squares += value * value;
    }

    pub fn std(&self) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "thumbnail pixel counts and sums are far below 2^53"
        )]
        let (count, sum, sum_squares) =
            (self.count as f64, self.sum as f64, self.sum_squares as f64);
        let mean = sum / count;
        mean.mul_add(-mean, sum_squares / count).max(0.0).sqrt()
    }
}

/// The `fraction` percentile of `sorted`, interpolating linearly between the values either
/// side of it, or `None` if `sorted` is empty.
pub fn percentile(sorted: &[f64], fraction: f64) -> Option<f64> {
    let last = sorted.len().checked_sub(1)?;
    #[expect(
        clippy::cast_precision_loss,
        reason = "image counts are far below 2^53"
    )]
    let position = fraction * last as f64;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the position is between 0 and the last index"
    )]
    let below = position.floor() as usize;
    let above = (below + 1).min(last);
    #[expect(
        clippy::cast_precision_loss,
        reason = "image counts are far below 2^53"
    )]
    let weight = position - below as f64;
    Some((sorted[above] - sorted[below]).mul_add(weight, sorted[below]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_interpolates_like_numpy() {
        let sorted = [1.0, 2.0, 4.0, 8.0];
        assert_eq!(percentile(&sorted, 0.25), Some(1.75));
        assert_eq!(percentile(&sorted, 0.75), Some(5.0));
        assert_eq!(percentile(&[3.0], 0.75), Some(3.0));
    }
}

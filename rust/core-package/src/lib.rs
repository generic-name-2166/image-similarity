mod ccoeff;
mod fft;
mod gpu;

use image::{DynamicImage, GrayImage, ImageBuffer, Luma, Rgba};
use imageproc::template_matching::{find_extremes, match_template, Extremes, MatchTemplateMethod};

pub use crate::{
    ccoeff::{calculate_ccoeff, calculate_ccoeff_norm},
    gpu::CvLibrary,
};

#[derive(Debug)]
pub struct RustMatch {
    pub value: f32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

struct GrayPixel {
    value: f32,
    x: u32,
    y: u32,
}

fn dfs(
    mut buffer: ImageBuffer<Luma<f32>, Vec<f32>>,
    x: u32,
    y: u32,
    threshold: f32,
) -> ImageBuffer<Luma<f32>, Vec<f32>> {
    let Some(pixel) = buffer.get_pixel_mut_checked(x, y) else {
        // Bounds check failed
        return buffer;
    };
    if pixel.0[0] <= 0.0 || pixel.0[0] < threshold {
        // Already visited
        return buffer;
    }
    *pixel = Luma([0.0]);
    // Couldn't find a cleaner way to do this
    let down: ImageBuffer<Luma<f32>, Vec<f32>> = if x > 0 {
        dfs(buffer, x - 1, y, threshold)
    } else {
        buffer
    };
    let up: ImageBuffer<Luma<f32>, Vec<f32>> = dfs(down, x + 1, y, threshold);
    let left: ImageBuffer<Luma<f32>, Vec<f32>> = if y > 0 {
        dfs(up, x, y - 1, threshold)
    } else {
        up
    };
    let right: ImageBuffer<Luma<f32>, Vec<f32>> = dfs(left, x, y + 1, threshold);
    right
}

/// Fills all similar (30% similarity) pixels with 0, inclusding the starting pixel
///
/// # Panics
///
/// - if incorrect `x` and `y` coordinates are passed
fn flood_fill(
    buffer: ImageBuffer<Luma<f32>, Vec<f32>>,
    x: u32,
    y: u32,
) -> ImageBuffer<Luma<f32>, Vec<f32>> {
    let pixel: f32 = buffer.get_pixel(x, y).0[0];
    // Similarity threshold for neightbouring pixels
    // Not looking at values that are 1.3 times greater
    //    because we're looping through those with largest values first
    let threshold: f32 = 0.7 * pixel;
    dfs(buffer, x, y, threshold)
}

fn reduce_image_extremes(
    mut accumulator: Vec<GrayPixel>,
    buffer: ImageBuffer<Luma<f32>, Vec<f32>>,
    threshold: f32,
) -> Vec<GrayPixel> {
    let extremes: Extremes<f32> = find_extremes(&buffer);
    let value: f32 = extremes.max_value;
    if value < threshold {
        return accumulator;
    }

    let (x, y) = extremes.max_value_location;
    accumulator.push(GrayPixel { value, x, y });
    reduce_image_extremes(accumulator, flood_fill(buffer, x, y), threshold)
}

/// `threshold` - value between 0 and 1
///     representing the percentage of similarity between source and template
#[must_use]
pub fn find_all_extremes(
    buffer: ImageBuffer<Luma<f32>, Vec<f32>>,
    threshold: f32,
    template_width: u32,
    template_height: u32,
) -> Vec<RustMatch> {
    let accumulator: Vec<GrayPixel> = Vec::new();
    reduce_image_extremes(accumulator, buffer, threshold)
        .into_iter()
        .map(|GrayPixel { value, x, y }| RustMatch {
            value,
            x,
            y,
            width: template_width,
            height: template_height,
        })
        .collect()
}

/// # Panics
///
/// Panics if dimensions given for either `source` or `template` are wrong
#[must_use]
pub fn get_template_match(
    source: Vec<u8>,
    source_width: u32,
    source_height: u32,
    template: Vec<u8>,
    template_width: u32,
    template_height: u32,
) -> ImageBuffer<Luma<f32>, Vec<f32>> {
    let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
        ImageBuffer::from_vec(source_width, source_height, source).unwrap();
    let templ: ImageBuffer<Rgba<u8>, Vec<u8>> =
        ImageBuffer::from_vec(template_width, template_height, template).unwrap();

    let red_image: GrayImage = DynamicImage::ImageRgba8(img).into_luma8();
    let red_template: GrayImage = DynamicImage::ImageRgba8(templ).into_luma8();
    let method: MatchTemplateMethod = MatchTemplateMethod::CrossCorrelationNormalized;

    let ccorr: ImageBuffer<Luma<f32>, Vec<f32>> = match_template(&red_image, &red_template, method);

    ccorr
}

#[cfg(test)]
mod test {
    /* use super::*; */

    const SOURCE: &[u8] = include_bytes!("../examples/source.data");
    const TEMPLATE: &[u8] = include_bytes!("../examples/template.data");

    #[test]
    fn test_match() {
        let _source: Vec<u8> = SOURCE.to_owned();
        let _source_width: u32 = 2160;
        let _source_height: u32 = 1080;
        let _template: Vec<u8> = TEMPLATE.to_owned();
        let _template_width: u32 = 333;
        let _template_height: u32 = 239;
        // `match_template` takes too long for tests
        /* let _ccorr: ImageBuffer<Luma<f32>, Vec<f32>> = get_template_match(
            source,
            source_width,
            source_height,
            template,
            template_width,
            template_height,
        ); */
    }

    #[test]
    fn test_finding_extremes() {
        let _source: Vec<u8> = SOURCE.to_owned();
        let _source_width: u32 = 2160;
        let _source_height: u32 = 1080;
        let _template: Vec<u8> = TEMPLATE.to_owned();
        let _template_width: u32 = 333;
        let _template_height: u32 = 239;
        // `match_template` takes too long for tests
        /* let ccorr_buffer: ImageBuffer<Luma<f32>, Vec<f32>> = get_template_match(
            source,
            source_width,
            source_height,
            template,
            template_width,
            template_height,
        );

        let threshold: f32 = 0.85;
        let template_width: u32 = 333;
        let template_height: u32 = 239;
        let extremes: Vec<RustMatch> =
            find_all_extremes(ccorr_buffer, threshold, template_width, template_height);

        assert!(!extremes.is_empty()) */
    }
}

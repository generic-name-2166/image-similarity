use image::{ImageBuffer, Luma};
use imageproc::integral_image::integral_image;

#[allow(clippy::cast_precision_loss)]
fn calculate_area(width: u32, height: u32) -> f32 {
    width as f32 * height as f32
}

fn calculate_window(
    x: u32,
    y: u32,
    (width, height): (u32, u32),
    summed_area_table: &ImageBuffer<Luma<f32>, Vec<f32>>,
) -> f32 {
    let top_left: f32 = summed_area_table.get_pixel(x, y)[0];
    let top_right: f32 = summed_area_table.get_pixel(x + width, y)[0];
    let bottom_left: f32 = summed_area_table.get_pixel(x, y + height)[0];
    let bottom_right: f32 = summed_area_table.get_pixel(x + width, y + height)[0];
    top_left + bottom_right - top_right - bottom_left
}

/// R(x, y)
fn calculate_ccoeff_at(
    x: u32,
    y: u32,
    image: &ImageBuffer<Luma<u8>, Vec<u8>>,
    template: &ImageBuffer<Luma<u8>, Vec<u8>>,
    template_mean: f32,
    summed_area_table: &ImageBuffer<Luma<f32>, Vec<f32>>,
) -> f32 {
    let image_window_sum: f32 = calculate_window(x, y, template.dimensions(), summed_area_table);

    let product: f32 = template
        .enumerate_pixels()
        .map(|(x_prime, y_prime, template_pixel)| -> f32 {
            let template_pixel: f32 = f32::from(template_pixel[0]);
            let image_pixel: f32 = f32::from(image.get_pixel(x + x_prime, y + y_prime)[0]);

            template_pixel * image_pixel
        })
        .sum();

    let image_window_product: f32 = template_mean * image_window_sum;

    product - image_window_product
}

/// ```latex
/// $$
/// R(x, y) = \sum_{x',y'} T'(x',y') \cdot I'(x+x',y+y')
///
/// \\
///
/// = \sum_{x',y'} \big((T(x',y') - \mu_T) \cdot (I(x+x',y+y') - \mu_{I_w})\big)
///
/// \\
///
/// = \sum_{x',y'} \big(
///   (T(x',y') \cdot I(x+x',y+y') -
///   (T(x',y') \cdot \mu_{I_w}) -
///   (I(x+x',y+y') \cdot \mu_T) +
///   (\mu_T \cdot \mu_{I_w})
/// \big)
///
/// \\
///
/// = \sum_{x',y'} \big(
///   (T(x',y') \cdot I(x+x',y+y') -
///   (T(x',y') \cdot \mu_{I_w}) -
///   (I(x+x',y+y') \cdot \mu_T)
/// \big) + \mu_T \mu_{I_w} \text{Area}
///
/// \\
///
/// = \sum_{x',y'} \big(T(x',y') \cdot I(x+x',y+y')\big)
/// - \mu_{I_w} \sum_{t \in T} t
/// - \mu_T \sum_{x',y'} I(x+x',y+y')
/// + \mu_{I_w} \sum_{t \in T} t
/// $$
/// ```
#[must_use]
pub fn calculate_ccoeff(
    image: &ImageBuffer<Luma<u8>, Vec<u8>>,
    template: &ImageBuffer<Luma<u8>, Vec<u8>>,
) -> ImageBuffer<Luma<f32>, Vec<f32>> {
    let template_width: u32 = template.width();
    let template_height: u32 = template.height();

    let area: f32 = calculate_area(template_width, template_height);
    let template_mean: f32 = template
        .iter()
        .map(|pixel: &u8| f32::from(*pixel))
        .sum::<f32>()
        / area;

    let summed_area_table: ImageBuffer<Luma<f32>, Vec<f32>> =
        integral_image::<Luma<u8>, f32>(image);

    let output_width: u32 = image.width() - template_width + 1;
    let output_height: u32 = image.height() - template_height + 1;

    let f = |x: u32, y: u32| -> Luma<f32> {
        Luma([calculate_ccoeff_at(
            x,
            y,
            image,
            template,
            template_mean,
            &summed_area_table,
        )])
    };
    ImageBuffer::from_fn(output_width, output_height, f)
}

#[allow(clippy::too_many_arguments)]
fn calculate_ccoeff_norm_at(
    x: u32,
    y: u32,
    image: &ImageBuffer<Luma<u8>, Vec<u8>>,
    template: &ImageBuffer<Luma<u8>, Vec<u8>>,
    area: f32,
    template_mean: f32,
    summed_area_table: &ImageBuffer<Luma<f32>, Vec<f32>>,
    template_squared_sum: f32,
) -> f32 {
    let image_window_sum: f32 = calculate_window(x, y, template.dimensions(), summed_area_table);
    let image_window_mean: f32 = image_window_sum / area;

    /*
    Benchmark showed

    .map(|(x, y)| (x * x, x * y))
    .fold((0_f32, 0_f32), |(a, b), (x, y)| (a + x, b + y))

    is 10 times faster than

    .fold((0_f32, 0_f32), |(a, b), (x, y)| (x.mul_add(x, a), x.mul_add(y, b)))
    */
    let (numerator, image_window_squared_sum) = template
        .enumerate_pixels()
        .map(|(x_prime, y_prime, template_pixel)| -> (f32, f32) {
            let template_pixel: f32 = f32::from(template_pixel[0]);
            let image_pixel: f32 = f32::from(image.get_pixel(x + x_prime, y + y_prime)[0]);

            let template_prime: f32 = template_pixel - template_mean;
            let image_prime: f32 = image_pixel - image_window_mean;

            let product: f32 = template_prime * image_prime;
            let window_squared: f32 = image_prime * image_prime;

            (product, window_squared)
        })
        .fold((0_f32, 0_f32), |(num, win_sq), (product, img_win_sq)| {
            (num + product, win_sq + img_win_sq)
        });

    let denominator: f32 = (template_squared_sum * image_window_squared_sum).sqrt();

    if denominator > 0.0 {
        numerator / denominator
    } else {
        numerator
    }
}

#[must_use]
pub fn calculate_ccoeff_norm(
    image: &ImageBuffer<Luma<u8>, Vec<u8>>,
    template: &ImageBuffer<Luma<u8>, Vec<u8>>,
) -> ImageBuffer<Luma<f32>, Vec<f32>> {
    let template_width: u32 = template.width();
    let template_height: u32 = template.height();

    let area: f32 = calculate_area(template_width, template_height);
    let template_mean: f32 = template
        .iter()
        .map(|pixel: &u8| f32::from(*pixel))
        .sum::<f32>()
        / area;
    let template_squared_sum: f32 = template
        .iter()
        .map(|pixel: &u8| f32::from(*pixel))
        .map(|pixel: f32| pixel - template_mean)
        .map(|pixel: f32| pixel * pixel)
        .sum();

    let summed_area_table: ImageBuffer<Luma<f32>, Vec<f32>> =
        integral_image::<Luma<u8>, f32>(image);

    let output_width: u32 = image.width() - template_width + 1;
    let output_height: u32 = image.height() - template_height + 1;

    let f = |x: u32, y: u32| {
        Luma([calculate_ccoeff_norm_at(
            x,
            y,
            image,
            template,
            area,
            template_mean,
            &summed_area_table,
            template_squared_sum,
        )])
    };
    ImageBuffer::from_fn(output_width, output_height, f)
}

#[cfg(test)]
mod test {
    use image::GrayImage;
    use imageproc::template_matching::{find_extremes, Extremes};

    use super::*;

    /* const GRAY: &[u8] = include_bytes!("../examples/gray.data"); */

    #[test]
    fn test_ccoeff() {
        let image: GrayImage =
            GrayImage::from_raw(3, 3, vec![1, 1, 1, 1, 200, 100, 1, 100, 100]).unwrap();
        let template: GrayImage = GrayImage::from_raw(2, 2, vec![200, 100, 100, 100]).unwrap();

        let ccoeff: ImageBuffer<Luma<f32>, Vec<f32>> = calculate_ccoeff(&image, &template);

        let max: f32 = find_extremes(&ccoeff).max_value;

        assert_eq!(max, 7500.0, "{ccoeff:?}");
    }

    #[test]
    fn test_ccoeff_norm() {
        let image: GrayImage =
            GrayImage::from_raw(3, 3, vec![1, 1, 1, 1, 200, 100, 1, 100, 100]).unwrap();
        let template: GrayImage = GrayImage::from_raw(2, 2, vec![200, 100, 100, 100]).unwrap();

        let ccoeff: ImageBuffer<Luma<f32>, Vec<f32>> = calculate_ccoeff_norm(&image, &template);

        let max: Extremes<f32> = find_extremes(&ccoeff);

        assert_eq!(max.max_value, 1.0, "{ccoeff:?}");
        assert_eq!(max.max_value_location, (1, 1));
    }
}

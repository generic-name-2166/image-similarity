use core_package::get_template_match;

const SOURCE: &[u8] = include_bytes!("./source.data");
const TEMPLATE: &[u8] = include_bytes!("./template.data");

fn main() {
    let source: Vec<u8> = SOURCE.to_owned();
    let source_width: u32 = 2160;
    let source_height: u32 = 1080;
    let template: Vec<u8> = TEMPLATE.to_owned();
    let template_width: u32 = 333;
    let template_height: u32 = 239;
    let _ccorr: image::ImageBuffer<image::Luma<f32>, Vec<f32>> = get_template_match(
        source,
        source_width,
        source_height,
        template,
        template_width,
        template_height,
    );
    /* let buffer: ImageBuffer<image::Luma<f32>, Vec<f32>> = ImageBuffer::from_vec(source_width, source_height, ccoeff).unwrap();
    println!("{:?}", find_extremes(&buffer)); */
}

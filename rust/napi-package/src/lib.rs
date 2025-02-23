use image::{GrayImage, ImageBuffer, Luma, Rgba};
use imageproc::template_matching::{find_extremes, Extremes};
use napi::bindgen_prelude::Buffer;
use napi_derive::napi;

use core_package::CvLibrary as GpuLibrary;

#[napi]
pub struct CvLibrary {
    inner: GpuLibrary,
}

#[napi]
impl CvLibrary {
    #[must_use]
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: GpuLibrary::new(),
        }
    }
    /// # Panics
    ///
    /// Panics if the dimensions are incorrect
    #[napi]
    pub fn match_template(
        &self,
        signal: Buffer,
        signal_width: u32,
        signal_height: u32,
        template: Buffer,
        template_width: u32,
        template_heigth: u32,
    ) -> String {
        let signal_image: GrayImage = self.inner.convert_luma8_gpu(
            ImageBuffer::from_vec(signal_width, signal_height, signal.into()).unwrap(),
        );
        let template_image: GrayImage = self.inner.convert_luma8_gpu(
            ImageBuffer::from_vec(template_width, template_heigth, template.into()).unwrap(),
        );
        let output: ImageBuffer<Luma<f32>, Vec<f32>> =
            self.inner.match_template(signal_image, template_image);
        let extremes: Extremes<f32> = find_extremes(&output);
        format!("{extremes:?}")
    }
    #[napi]
    pub fn luma_vk(&self, input: Buffer, input_width: u32, input_height: u32) -> Buffer {
        let input_image: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_vec(input_width, input_height, input.into()).unwrap();
        let output_image = self.inner.convert_luma8_gpu(input_image);
        Buffer::from(output_image.into_vec())
    }
    #[napi]
    pub fn luma_ocl(&self, input: Buffer, input_width: u32, input_height: u32) -> Buffer {
        let input_image: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_vec(input_width, input_height, input.into()).unwrap();
        let output_image = self.inner.convert_luma8_ocl(&input_image);
        Buffer::from(output_image.into_vec())
    }
}

impl Default for CvLibrary {
    fn default() -> Self {
        Self::new()
    }
}

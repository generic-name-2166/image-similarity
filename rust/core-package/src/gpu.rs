mod ccoeff;
mod integral_image;
mod into_luma;
mod util;

use std::sync::Arc;

use image::{GrayImage, ImageBuffer, Luma, Rgba};
use vulkano::{
    device::{
        physical::PhysicalDeviceType, Device, DeviceCreateInfo, DeviceExtensions, Queue,
        QueueCreateInfo, QueueFlags,
    },
    instance::{Instance, InstanceCreateFlags, InstanceCreateInfo},
    memory::allocator::{FreeListAllocator, GenericMemoryAllocator, StandardMemoryAllocator},
    VulkanLibrary,
};

use crate::gpu::{
    ccoeff::MatchingShader, integral_image::IntegralShader, into_luma::GrayscaleShader,
};

pub struct CvLibrary {
    memory_allocator: Arc<GenericMemoryAllocator<FreeListAllocator>>,
    device: Arc<Device>,
    queue: Arc<Queue>,
    grayscale_shader: GrayscaleShader,
    integral_shader: IntegralShader,
    matching_shader: MatchingShader,
}

impl CvLibrary {
    /// # Panics
    ///
    /// Panics if Vulkan is unavailable
    #[must_use]
    pub fn new() -> Self {
        let library: Arc<VulkanLibrary> = VulkanLibrary::new().unwrap();
        let instance: Arc<Instance> = Instance::new(
            library,
            InstanceCreateInfo {
                flags: InstanceCreateFlags::ENUMERATE_PORTABILITY,
                ..Default::default()
            },
        )
        .unwrap();
        let device_extensions: DeviceExtensions = DeviceExtensions {
            khr_storage_buffer_storage_class: true,
            ..DeviceExtensions::empty()
        };
        let (physical_device, queue_family_index) = instance
            .enumerate_physical_devices()
            .unwrap()
            .filter(|p| p.supported_extensions().contains(&device_extensions))
            .filter_map(|p| {
                // The Vulkan specs guarantee that a compliant implementation must provide at least one
                // queue that supports compute operations.
                p.queue_family_properties()
                    .iter()
                    .position(|q| q.queue_flags.intersects(QueueFlags::COMPUTE))
                    .map(|i| (p, u32::try_from(i).unwrap()))
            })
            .min_by_key(|(p, _)| match p.properties().device_type {
                PhysicalDeviceType::DiscreteGpu => 0,
                PhysicalDeviceType::IntegratedGpu => 1,
                PhysicalDeviceType::VirtualGpu => 2,
                PhysicalDeviceType::Cpu => 3,
                PhysicalDeviceType::Other => 4,
                _ => 5,
            })
            .unwrap();

        let device_extensions = DeviceExtensions {
            khr_storage_buffer_storage_class: true,
            ..DeviceExtensions::empty()
        };

        let (device, mut queues) = Device::new(
            physical_device,
            DeviceCreateInfo {
                enabled_extensions: device_extensions,
                queue_create_infos: vec![QueueCreateInfo {
                    queue_family_index,
                    ..Default::default()
                }],
                ..Default::default()
            },
        )
        .unwrap();
        let queue: Arc<Queue> = queues.next().unwrap();

        let memory_allocator: Arc<GenericMemoryAllocator<FreeListAllocator>> =
            Arc::new(StandardMemoryAllocator::new_default(device.clone()));

        let grayscale_shader: GrayscaleShader = GrayscaleShader::new(device.clone());
        let integral_shader: IntegralShader = IntegralShader::new(device.clone());
        let matching_shader: MatchingShader = MatchingShader::new(device.clone());

        Self {
            memory_allocator,
            device,
            queue,
            grayscale_shader,
            integral_shader,
            matching_shader,
        }
    }
    /// # Panics
    ///
    /// Panics if `Vulkan` is unavailable
    #[must_use]
    pub fn convert_luma8_gpu(&self, input_image: ImageBuffer<Rgba<u8>, Vec<u8>>) -> GrayImage {
        let memory_allocator: Arc<GenericMemoryAllocator<FreeListAllocator>> =
            self.memory_allocator.clone();
        let device: Arc<Device> = self.device.clone();
        let queue: Arc<Queue> = self.queue.clone();
        self.grayscale_shader
            .convert_luma8_gpu(memory_allocator, device, queue, input_image)
    }
    /// # Panics
    ///
    /// Panics if `OpenCL` is unavailable
    #[must_use]
    pub fn convert_luma8_ocl(&self, input_image: &ImageBuffer<Rgba<u8>, Vec<u8>>) -> GrayImage {
        GrayscaleShader::convert_luma8_ocl(input_image)
    }
    #[must_use]
    pub fn compute_integral_image(
        &self,
        input_image: GrayImage,
    ) -> ImageBuffer<Luma<f32>, Vec<f32>> {
        let memory_allocator: Arc<GenericMemoryAllocator<FreeListAllocator>> =
            self.memory_allocator.clone();
        let device: Arc<Device> = self.device.clone();
        let queue: Arc<Queue> = self.queue.clone();
        self.integral_shader
            .compute_integral_image(memory_allocator, device, queue, input_image)
    }
    #[must_use]
    pub fn match_template(
        &self,
        image: GrayImage,
        template: GrayImage,
    ) -> ImageBuffer<Luma<f32>, Vec<f32>> {
        let memory_allocator: Arc<GenericMemoryAllocator<FreeListAllocator>> =
            self.memory_allocator.clone();
        let device: Arc<Device> = self.device.clone();
        let queue: Arc<Queue> = self.queue.clone();
        self.matching_shader
            .match_template(memory_allocator, device, queue, image, template)
    }
}

impl Default for CvLibrary {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod test_gpu {
    use image::{DynamicImage, GrayImage};
    use imageproc::{
        integral_image::integral_image,
        template_matching::{find_extremes, match_template, MatchTemplateMethod},
    };

    use crate::calculate_ccoeff;

    use super::*;

    const SIGNAL: &[u8] = include_bytes!("../examples/source.data");
    const TEMPLATE: &[u8] = include_bytes!("../examples/template.data");

    #[test]
    fn test_into_luma8_gpu() {
        let library: CvLibrary = CvLibrary::new();
        let buf: Vec<u8> = SIGNAL.to_owned();
        let input_image: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_vec(2160, 1080, buf).unwrap();
        let output_image: GrayImage = library.convert_luma8_gpu(input_image);

        let first: &u8 = output_image.first().unwrap();
        // Check it's not all monocolour
        assert!(!output_image.into_iter().all(|pixel| pixel == first))
    }

    fn calculate_similarity<const SAVE: bool>(first: GrayImage, second: GrayImage) -> f32 {
        let ccorr: ImageBuffer<Luma<f32>, Vec<f32>> = match_template(
            &first,
            &second,
            MatchTemplateMethod::CrossCorrelationNormalized,
        );
        let similarity: f32 = find_extremes(&ccorr).max_value;

        if SAVE {
            first.save("first.png").unwrap();
            second.save("second.png").unwrap();
        }

        similarity
    }

    #[test]
    fn test_into_luma8_gpu_parity() {
        let library: CvLibrary = CvLibrary::new();
        let buf: Vec<u8> = SIGNAL.to_owned();
        let original: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_vec(2160, 1080, buf).unwrap();
        let cpu: GrayImage = DynamicImage::ImageRgba8(original.clone()).into_luma8();
        let gpu: GrayImage = library.convert_luma8_gpu(original);

        assert_eq!(cpu, gpu);
        if gpu != cpu {
            let similarity: f32 = calculate_similarity::<false>(cpu, gpu);
            assert!(similarity > 0.99999, "{similarity} <= 0.99999");
        }
    }

    #[test]
    fn test_into_luma8_ocl_parity() {
        let library: CvLibrary = CvLibrary::new();
        let buf: Vec<u8> = SIGNAL.to_owned();
        const WIDTH: u32 = 2160;
        const HEIGHT: u32 = 1080;
        let original: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_vec(WIDTH, HEIGHT, buf).unwrap();
        let gpu: GrayImage = library.convert_luma8_ocl(&original);
        let cpu: GrayImage = DynamicImage::ImageRgba8(original).into_luma8();

        assert_eq!(cpu, gpu);
        if gpu != cpu {
            let similarity: f32 = calculate_similarity::<false>(cpu, gpu);
            assert!(similarity > 0.99999, "{similarity} <= 0.99999");
        }
    }

    #[test]
    fn test_run_gpu_twice() {
        let library: CvLibrary = CvLibrary::new();
        let buf: Vec<u8> = SIGNAL.to_owned();
        let input_image: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_vec(2160, 1080, buf).unwrap();

        let first: GrayImage = library.convert_luma8_gpu(input_image.clone());
        let second: GrayImage = library.convert_luma8_gpu(input_image);

        assert_eq!(first, second);
    }

    #[test]
    fn test_run_gpu_diffent_sizes() {
        let library: CvLibrary = CvLibrary::new();
        let buf: Vec<u8> = SIGNAL.to_owned();
        let signal: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_vec(2160, 1080, buf).unwrap();
        let buf: Vec<u8> = TEMPLATE.to_owned();
        let template: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_vec(333, 239, buf).unwrap();

        let _first: GrayImage = library.convert_luma8_gpu(signal);
        let gpu: GrayImage = library.convert_luma8_gpu(template.clone());
        let cpu: GrayImage = DynamicImage::ImageRgba8(template).into_luma8();

        assert_eq!(gpu.len(), cpu.len());

        assert_eq!(cpu, gpu);
    }

    #[test]
    fn test_integral_image_gpu() {
        let buf: Vec<u8> = SIGNAL.to_owned();
        let signal: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_vec(2160, 1080, buf).unwrap();
        let library: CvLibrary = CvLibrary::new();
        let input_image: GrayImage = library.convert_luma8_gpu(signal);

        let _summed_area_table: ImageBuffer<Luma<f32>, Vec<f32>> =
            library.compute_integral_image(input_image);
    }

    #[test]
    fn test_integral_image_parity() {
        let buf: Vec<u8> = SIGNAL.to_owned();
        let signal: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_vec(2160, 1080, buf).unwrap();
        let library: CvLibrary = CvLibrary::new();
        let input_image: GrayImage = library.convert_luma8_gpu(signal);

        let cpu: ImageBuffer<Luma<f32>, Vec<f32>> = integral_image(&input_image);
        let gpu: ImageBuffer<Luma<f32>, Vec<f32>> = library.compute_integral_image(input_image);

        assert_eq!(cpu.dimensions(), gpu.dimensions());
        assert_eq!(cpu, gpu);
    }

    #[test]
    fn test_ccoeff_gpu() {
        let buf: Vec<u8> = SIGNAL.to_owned();
        let signal: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_vec(2160, 1080, buf).unwrap();
        let buf: Vec<u8> = TEMPLATE.to_owned();
        let template: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_vec(333, 239, buf).unwrap();

        let library: CvLibrary = CvLibrary::new();
        let signal: GrayImage = library.convert_luma8_gpu(signal);
        let template: GrayImage = library.convert_luma8_gpu(template);

        let _: ImageBuffer<Luma<f32>, Vec<f32>> = library.match_template(signal, template);
    }

    #[test]
    fn test_ccoeff_gpu_parity() {
        let image: GrayImage =
            GrayImage::from_raw(3, 3, vec![1, 1, 1, 1, 200, 100, 1, 100, 100]).unwrap();
        let template: GrayImage = GrayImage::from_raw(2, 2, vec![200, 100, 100, 100]).unwrap();

        let library: CvLibrary = CvLibrary::new();

        let cpu: ImageBuffer<Luma<f32>, Vec<f32>> = calculate_ccoeff(&image, &template);
        let gpu: ImageBuffer<Luma<f32>, Vec<f32>> = library.match_template(image, template);

        assert_eq!(cpu, gpu);
    }
}

use std::sync::Arc;

use image::{GrayImage, ImageBuffer, Luma};
use imageproc::integral_image::integral_image;
use vulkano::{
    buffer::BufferReadGuard,
    command_buffer::{
        allocator::StandardCommandBufferAllocator, AutoCommandBufferBuilder,
        CommandBufferExecFuture, CopyBufferToImageInfo, CopyImageToBufferInfo,
        PrimaryAutoCommandBuffer,
    },
    descriptor_set::{allocator::StandardDescriptorSetAllocator, DescriptorSet},
    device::{Device, Queue},
    memory::allocator::{FreeListAllocator, GenericMemoryAllocator},
    pipeline::{ComputePipeline, Pipeline, PipelineBindPoint, PipelineLayout},
    shader::ShaderModule,
    sync::{
        self,
        future::{FenceSignalFuture, NowFuture},
        GpuFuture,
    },
};

use crate::gpu::util::{
    create_allocators, create_buffer_image_dst, create_buffer_image_src, create_builder,
    create_descriptor_set, create_pipeline,
};

#[allow(clippy::cast_precision_loss)]
fn calculate_area(width: u32, height: u32) -> f32 {
    width as f32 * height as f32
}

mod cs_matching {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/gpu/ccoeff.glsl",
    }
}

pub struct MatchingShader {
    compute_pipeline: Arc<ComputePipeline>,
    descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
}

impl MatchingShader {
    pub fn new(device: Arc<Device>) -> Self {
        let shader: Arc<ShaderModule> = cs_matching::load(device.clone()).unwrap();
        let compute_pipeline: Arc<ComputePipeline> =
            create_pipeline::<8>(&shader, device.clone(), vec![0, 1, 2, 3]);
        let (descriptor_set_allocator, command_buffer_allocator) = create_allocators(device);

        Self {
            compute_pipeline,
            descriptor_set_allocator,
            command_buffer_allocator,
        }
    }
    pub fn match_template(
        &self,
        memory_allocator: Arc<GenericMemoryAllocator<FreeListAllocator>>,
        device: Arc<Device>,
        queue: Arc<Queue>,
        signal_image: GrayImage,
        template_image: GrayImage,
    ) -> ImageBuffer<Luma<f32>, Vec<f32>> {
        let (width, height) = signal_image.dimensions();
        let output_width: u32 = width - template_image.width() + 1;
        let output_height: u32 = height - template_image.height() + 1;
        let group_counts: [u32; 3] = [output_width.div_ceil(8), output_height.div_ceil(8), 1];

        let summed_area_table: ImageBuffer<Luma<f32>, Vec<f32>> = integral_image(&signal_image);
        let area: f32 = calculate_area(template_image.width(), template_image.height());
        let template_mean: f32 = template_image
            .iter()
            .map(|pixel: &u8| f32::from(*pixel))
            .sum::<f32>()
            / area;
        let push_constants: cs_matching::PushConstantData = cs_matching::PushConstantData {
            template_mean,
            padding: 0,
        };

        let (src_buffer, src_image) =
            create_buffer_image_src::<0, u8, Luma<u8>>(signal_image, memory_allocator.clone());
        let (templ_buffer, templ_image) =
            create_buffer_image_src::<0, u8, Luma<u8>>(template_image, memory_allocator.clone());
        let (intgrl_buffer, intgrl_image) = create_buffer_image_src::<1, f32, Luma<f32>>(
            summed_area_table,
            memory_allocator.clone(),
        );
        let (dst_buffer, dst_image) =
            create_buffer_image_dst::<1, f32>(output_width, output_height, memory_allocator);
        let set: Arc<DescriptorSet> = create_descriptor_set(
            [
                (0, src_image.clone()),
                (1, templ_image.clone()),
                (2, intgrl_image.clone()),
                (3, dst_image.clone()),
            ],
            self.descriptor_set_allocator.clone(),
            &self.compute_pipeline,
        );

        let pipeline_layout: &Arc<PipelineLayout> = self.compute_pipeline.layout();

        let mut builder: AutoCommandBufferBuilder<PrimaryAutoCommandBuffer> =
            create_builder(self.command_buffer_allocator.clone(), &queue);

        builder
            .bind_pipeline_compute(self.compute_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(PipelineBindPoint::Compute, pipeline_layout.clone(), 0, set)
            .unwrap()
            .push_constants(pipeline_layout.clone(), 0, push_constants)
            .unwrap()
            .copy_buffer_to_image(CopyBufferToImageInfo::buffer_image(src_buffer, src_image))
            .unwrap()
            .copy_buffer_to_image(CopyBufferToImageInfo::buffer_image(
                templ_buffer,
                templ_image,
            ))
            .unwrap()
            .copy_buffer_to_image(CopyBufferToImageInfo::buffer_image(
                intgrl_buffer,
                intgrl_image,
            ))
            .unwrap();

        unsafe { builder.dispatch(group_counts) }.unwrap();

        builder
            .copy_image_to_buffer(CopyImageToBufferInfo::image_buffer(
                dst_image,
                dst_buffer.clone(),
            ))
            .unwrap();

        let command_buffer: Arc<PrimaryAutoCommandBuffer> = builder.build().unwrap();

        let future: FenceSignalFuture<CommandBufferExecFuture<NowFuture>> = sync::now(device)
            .then_execute(queue, command_buffer)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();

        future.wait(None).unwrap();

        let buffer_content: BufferReadGuard<'_, [f32]> = dst_buffer.read().unwrap();

        let image_buffer: ImageBuffer<Luma<f32>, Vec<f32>> =
            ImageBuffer::from_vec(output_width, output_height, buffer_content.to_vec()).unwrap();

        image_buffer
    }
}

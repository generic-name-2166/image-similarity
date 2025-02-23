use std::sync::Arc;

use image::{GrayImage, ImageBuffer, Luma};
use vulkano::{
    buffer::BufferReadGuard,
    command_buffer::{
        allocator::StandardCommandBufferAllocator, AutoCommandBufferBuilder,
        CommandBufferExecFuture, CopyBufferToImageInfo, CopyImageToBufferInfo,
        PrimaryAutoCommandBuffer,
    },
    descriptor_set::{allocator::StandardDescriptorSetAllocator, DescriptorSet},
    device::{Device, Queue},
    image::Image,
    memory::allocator::{FreeListAllocator, GenericMemoryAllocator},
    pipeline::{ComputePipeline, Pipeline, PipelineBindPoint},
    shader::ShaderModule,
    sync::future::{FenceSignalFuture, NowFuture},
};

use crate::gpu::util::{
    create_allocators, create_buffer_image_dst, create_buffer_image_src, create_builder,
    create_descriptor_set, create_image_srcdst, create_pipeline, sync_device,
};

mod cs_integral_row {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/gpu/integral_row.glsl",
    }
}

mod cs_integral_col {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/gpu/integral_col.glsl",
    }
}

pub struct IntegralShader {
    rowwise_pipeline: Arc<ComputePipeline>,
    colwise_pipeline: Arc<ComputePipeline>,
    descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
}

impl IntegralShader {
    #[must_use]
    pub fn new(device: Arc<Device>) -> Self {
        let rowwise_shader: Arc<ShaderModule> = cs_integral_row::load(device.clone()).unwrap();
        let rowwise_pipeline: Arc<ComputePipeline> =
            create_pipeline::<0>(&rowwise_shader, device.clone(), vec![0, 1]);

        let colwise_shader: Arc<ShaderModule> = cs_integral_col::load(device.clone()).unwrap();
        let colwise_pipeline: Arc<ComputePipeline> =
            create_pipeline::<0>(&colwise_shader, device.clone(), vec![0, 1]);
        let (descriptor_set_allocator, command_buffer_allocator) = create_allocators(device);

        Self {
            rowwise_pipeline,
            colwise_pipeline,
            descriptor_set_allocator,
            command_buffer_allocator,
        }
    }
    pub fn compute_integral_image(
        &self,
        memory_allocator: Arc<GenericMemoryAllocator<FreeListAllocator>>,
        device: Arc<Device>,
        queue: Arc<Queue>,
        input_image: GrayImage,
    ) -> ImageBuffer<Luma<f32>, Vec<f32>> {
        let (input_width, input_height) = input_image.dimensions();
        let output_width = input_width + 1;
        let output_height = input_height + 1;
        let rowwise_group_counts: [u32; 3] = [input_width.div_ceil(8), input_height.div_ceil(8), 1];
        let colwise_group_counts: [u32; 3] =
            [output_width.div_ceil(8), input_height.div_ceil(8), 1];

        let (src_buffer, src_image) =
            create_buffer_image_src::<0, u8, Luma<u8>>(input_image, memory_allocator.clone());
        let temp_image: Arc<Image> =
            create_image_srcdst(output_width, input_height, memory_allocator.clone());
        let (dst_buffer, dst_image) =
            create_buffer_image_dst::<1, f32>(output_width, output_height, memory_allocator);

        let rowwise_set: Arc<DescriptorSet> = create_descriptor_set(
            [(0, src_image.clone()), (1, temp_image.clone())],
            self.descriptor_set_allocator.clone(),
            &self.rowwise_pipeline,
        );
        let colwise_set: Arc<DescriptorSet> = create_descriptor_set(
            [(0, temp_image), (1, dst_image.clone())],
            self.descriptor_set_allocator.clone(),
            &self.colwise_pipeline,
        );

        let mut rowwise: AutoCommandBufferBuilder<PrimaryAutoCommandBuffer> =
            create_builder(self.command_buffer_allocator.clone(), &queue);

        rowwise
            .bind_pipeline_compute(self.rowwise_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.rowwise_pipeline.layout().clone(),
                0,
                rowwise_set,
            )
            .unwrap()
            .copy_buffer_to_image(CopyBufferToImageInfo::buffer_image(src_buffer, src_image))
            .unwrap();

        unsafe { rowwise.dispatch(rowwise_group_counts) }.unwrap();

        let rowwise_command_buffer: Arc<PrimaryAutoCommandBuffer> = rowwise.build().unwrap();
        let future: FenceSignalFuture<CommandBufferExecFuture<NowFuture>> =
            sync_device(device.clone(), queue.clone(), rowwise_command_buffer);
        future.wait(None).unwrap();

        let mut colwise: AutoCommandBufferBuilder<PrimaryAutoCommandBuffer> =
            create_builder(self.command_buffer_allocator.clone(), &queue);

        colwise
            .bind_pipeline_compute(self.colwise_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.colwise_pipeline.layout().clone(),
                0,
                colwise_set,
            )
            .unwrap();

        unsafe { colwise.dispatch(colwise_group_counts) }.unwrap();

        colwise
            .copy_image_to_buffer(CopyImageToBufferInfo::image_buffer(
                dst_image,
                dst_buffer.clone(),
            ))
            .unwrap();

        let colwise_command_buffer = colwise.build().unwrap();
        let future: FenceSignalFuture<CommandBufferExecFuture<NowFuture>> =
            sync_device(device, queue, colwise_command_buffer);
        future.wait(None).unwrap();

        let buffer_content: BufferReadGuard<'_, [f32]> = dst_buffer.read().unwrap();

        let image_buffer: ImageBuffer<Luma<f32>, Vec<f32>> =
            ImageBuffer::from_vec(output_width, output_height, buffer_content.to_vec()).unwrap();

        image_buffer
    }
}

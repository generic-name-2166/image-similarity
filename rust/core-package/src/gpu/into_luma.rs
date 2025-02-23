use std::sync::Arc;

use image::{GrayImage, ImageBuffer, Rgba};
use ocl::{
    core::{ImageChannelDataType, ImageChannelOrder, MemObjectType},
    Image, Kernel, ProQue,
};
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
    pipeline::{ComputePipeline, Pipeline, PipelineBindPoint},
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

mod cs_gray {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/gpu/into_luma.glsl",
    }
}

pub struct GrayscaleShader {
    compute_pipeline: Arc<ComputePipeline>,
    descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
}

impl GrayscaleShader {
    #[must_use]
    pub fn new(device: Arc<Device>) -> Self {
        let shader: Arc<ShaderModule> = cs_gray::load(device.clone()).unwrap();
        let compute_pipeline: Arc<ComputePipeline> =
            create_pipeline::<0>(&shader, device.clone(), vec![0, 1]);
        let (descriptor_set_allocator, command_buffer_allocator) = create_allocators(device);

        Self {
            compute_pipeline,
            descriptor_set_allocator,
            command_buffer_allocator,
        }
    }
    pub fn convert_luma8_gpu(
        &self,
        memory_allocator: Arc<GenericMemoryAllocator<FreeListAllocator>>,
        device: Arc<Device>,
        queue: Arc<Queue>,
        input_image: ImageBuffer<Rgba<u8>, Vec<u8>>,
    ) -> GrayImage {
        let (width, height) = input_image.dimensions();
        let group_counts: [u32; 3] = [width.div_ceil(8), height.div_ceil(8), 1];

        let (src_buffer, src_image) =
            create_buffer_image_src::<2, u8, Rgba<u8>>(input_image, memory_allocator.clone());
        let (dst_buffer, dst_image) =
            create_buffer_image_dst::<0, u8>(width, height, memory_allocator);
        let set: Arc<DescriptorSet> = create_descriptor_set(
            [(0, src_image.clone()), (1, dst_image.clone())],
            self.descriptor_set_allocator.clone(),
            &self.compute_pipeline,
        );

        let mut builder: AutoCommandBufferBuilder<PrimaryAutoCommandBuffer> =
            create_builder(self.command_buffer_allocator.clone(), &queue);

        builder
            .bind_pipeline_compute(self.compute_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.compute_pipeline.layout().clone(),
                0,
                set,
            )
            .unwrap()
            .copy_buffer_to_image(CopyBufferToImageInfo::buffer_image(src_buffer, src_image))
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

        let buffer_content: BufferReadGuard<'_, [u8]> = dst_buffer.read().unwrap();

        let image_buffer: GrayImage =
            ImageBuffer::from_vec(width, height, buffer_content.to_vec()).unwrap();

        image_buffer
    }
    pub fn convert_luma8_ocl(input_image: &ImageBuffer<Rgba<u8>, Vec<u8>>) -> GrayImage {
        const SRC: &str = include_str!("into_luma.ocl");

        let dims: (u32, u32) = input_image.dimensions();
        // Need to fill the length for read operation
        let mut output_buffer: Vec<u8> = vec![0; input_image.len() / 4];

        let pro_que: ProQue = ProQue::builder().src(SRC).dims(dims).build().unwrap();

        let src_image: Image<u8> = Image::<u8>::builder()
            .channel_order(ImageChannelOrder::Rgba)
            .channel_data_type(ImageChannelDataType::UnsignedInt8)
            .image_type(MemObjectType::Image2d)
            .dims(dims)
            .flags(
                ocl::flags::MEM_READ_ONLY
                    | ocl::flags::MEM_HOST_WRITE_ONLY
                    | ocl::flags::MEM_COPY_HOST_PTR,
            )
            .copy_host_slice(input_image)
            .context(pro_que.context())
            .build()
            .unwrap();

        let dst_image: Image<u8> = Image::<u8>::builder()
            .channel_order(ImageChannelOrder::Luminance)
            .channel_data_type(ImageChannelDataType::UnsignedInt8)
            .image_type(MemObjectType::Image2d)
            .dims(dims)
            .flags(
                ocl::flags::MEM_WRITE_ONLY
                    | ocl::flags::MEM_HOST_READ_ONLY
                    | ocl::flags::MEM_COPY_HOST_PTR,
            )
            .copy_host_slice(&output_buffer)
            .queue(pro_que.queue().clone())
            .build()
            .unwrap();
        // You can't enqueue `dst_image.read` with only the context
        // so cloning the queue

        let kernel: Kernel = pro_que
            .kernel_builder("into_luma")
            .arg(&src_image)
            .arg(&dst_image)
            .build()
            .unwrap();
        unsafe { kernel.enq() }.unwrap();

        dst_image.read(&mut output_buffer).enq().unwrap();

        let output_image: GrayImage = GrayImage::from_vec(dims.0, dims.1, output_buffer).unwrap();
        output_image
    }
}

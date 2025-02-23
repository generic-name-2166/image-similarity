use std::{collections::BTreeMap, sync::Arc};

use image::{ImageBuffer, Pixel};
use vulkano::{
    buffer::{Buffer, BufferContents, BufferCreateInfo, BufferUsage, Subbuffer},
    command_buffer::{
        allocator::{StandardCommandBufferAllocator, StandardCommandBufferAllocatorCreateInfo},
        AutoCommandBufferBuilder, CommandBufferExecFuture, CommandBufferUsage,
        PrimaryAutoCommandBuffer,
    },
    descriptor_set::{
        allocator::{StandardDescriptorSetAllocator, StandardDescriptorSetAllocatorCreateInfo},
        layout::{
            DescriptorSetLayout, DescriptorSetLayoutBinding, DescriptorSetLayoutCreateInfo,
            DescriptorType,
        },
        DescriptorSet, WriteDescriptorSet,
    },
    device::{Device, Queue},
    format::Format,
    image::{view::ImageView, Image, ImageCreateInfo, ImageType, ImageUsage},
    memory::allocator::{
        AllocationCreateInfo, FreeListAllocator, GenericMemoryAllocator, MemoryTypeFilter,
    },
    pipeline::{
        compute::ComputePipelineCreateInfo,
        layout::{PipelineLayoutCreateInfo, PushConstantRange},
        ComputePipeline, Pipeline, PipelineLayout, PipelineShaderStageCreateInfo,
    },
    shader::{EntryPoint, ShaderModule, ShaderStages},
    sync::{
        self,
        future::{FenceSignalFuture, NowFuture},
        GpuFuture,
    },
};

pub fn create_pipeline_layout<const PUSH_BYTES: u32>(
    device: Arc<Device>,
    bindings: Vec<u32>,
) -> Arc<PipelineLayout> {
    let descriptor_count: u32 = 1;
    let stages: ShaderStages = ShaderStages::COMPUTE;
    // The layout bindings are the same for all the images used
    let bindings: BTreeMap<u32, DescriptorSetLayoutBinding> = bindings
        .into_iter()
        .map(|binding| {
            (
                binding,
                DescriptorSetLayoutBinding {
                    descriptor_count,
                    stages,
                    ..DescriptorSetLayoutBinding::descriptor_type(DescriptorType::StorageImage)
                },
            )
        })
        .collect();
    let set_layout: Arc<DescriptorSetLayout> = DescriptorSetLayout::new(
        device.clone(),
        DescriptorSetLayoutCreateInfo {
            bindings,
            ..Default::default()
        },
    )
    .unwrap();
    let push_constant_ranges: Vec<PushConstantRange> = if PUSH_BYTES > 0 {
        let push_constant_range: PushConstantRange = PushConstantRange {
            stages,
            offset: 0,
            size: PUSH_BYTES,
        };
        vec![push_constant_range]
    } else {
        Vec::new()
    };

    let create_info: PipelineLayoutCreateInfo = PipelineLayoutCreateInfo {
        set_layouts: vec![set_layout],
        push_constant_ranges,
        ..Default::default()
    };
    PipelineLayout::new(device, create_info).unwrap()
}

pub fn create_pipeline<const PUSH_BYTES: u32>(
    shader: &Arc<ShaderModule>,
    device: Arc<Device>,
    bindings: Vec<u32>,
) -> Arc<ComputePipeline> {
    let entry_point: EntryPoint = shader.entry_point("main").unwrap();
    let stage: PipelineShaderStageCreateInfo = PipelineShaderStageCreateInfo::new(entry_point);
    let layout: Arc<PipelineLayout> =
        create_pipeline_layout::<PUSH_BYTES>(device.clone(), bindings);

    let compute_pipeline: Arc<ComputePipeline> = ComputePipeline::new(
        device,
        None,
        ComputePipelineCreateInfo::stage_layout(stage, layout),
    )
    .unwrap();

    compute_pipeline
}

pub fn create_allocators(
    device: Arc<Device>,
) -> (
    Arc<StandardDescriptorSetAllocator>,
    Arc<StandardCommandBufferAllocator>,
) {
    let descriptor_set_allocator: StandardDescriptorSetAllocator =
        StandardDescriptorSetAllocator::new(
            device.clone(),
            StandardDescriptorSetAllocatorCreateInfo::default(),
        );

    let command_buffer_allocator: StandardCommandBufferAllocator =
        StandardCommandBufferAllocator::new(
            device,
            StandardCommandBufferAllocatorCreateInfo::default(),
        );

    (
        Arc::new(descriptor_set_allocator),
        Arc::new(command_buffer_allocator),
    )
}

pub fn create_buffer_image_src<const FORMAT: u8, B: BufferContents, P: Pixel<Subpixel = B>>(
    image: ImageBuffer<P, Vec<B>>,
    memory_allocator: Arc<GenericMemoryAllocator<FreeListAllocator>>,
) -> (Subbuffer<[B]>, Arc<Image>) {
    let format = match FORMAT {
        0 => Format::R8_UINT,
        1 => Format::R32_SFLOAT,
        2 => Format::R8G8B8A8_UINT,
        _ => unreachable!(),
    };

    let (width, height) = image.dimensions();

    let src_buffer: Subbuffer<[B]> = Buffer::from_iter(
        memory_allocator.clone(),
        BufferCreateInfo {
            usage: BufferUsage::TRANSFER_SRC,
            ..Default::default()
        },
        AllocationCreateInfo {
            memory_type_filter: MemoryTypeFilter::PREFER_HOST
                | MemoryTypeFilter::HOST_RANDOM_ACCESS,
            ..Default::default()
        },
        image.into_vec(),
    )
    .unwrap();

    let src_image: Arc<Image> = Image::new(
        memory_allocator,
        ImageCreateInfo {
            image_type: ImageType::Dim2d,
            format,
            extent: [width, height, 1],
            usage: ImageUsage::STORAGE | ImageUsage::TRANSFER_DST,
            ..Default::default()
        },
        AllocationCreateInfo {
            memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
            ..Default::default()
        },
    )
    .unwrap();

    (src_buffer, src_image)
}

pub fn create_buffer_image_dst<const FORMAT: u8, B: BufferContents>(
    width: u32,
    height: u32,
    memory_allocator: Arc<GenericMemoryAllocator<FreeListAllocator>>,
) -> (Subbuffer<[B]>, Arc<Image>) {
    let format = match FORMAT {
        0 => Format::R8_UINT,
        1 => Format::R32_SFLOAT,
        _ => unreachable!(),
    };

    let dst_image: Arc<Image> = Image::new(
        memory_allocator.clone(),
        ImageCreateInfo {
            image_type: ImageType::Dim2d,
            format,
            extent: [width, height, 1],
            usage: ImageUsage::TRANSFER_SRC | ImageUsage::STORAGE,
            ..Default::default()
        },
        AllocationCreateInfo {
            memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
            ..Default::default()
        },
    )
    .unwrap();

    let dst_buffer: Subbuffer<[B]> = Buffer::new_slice(
        memory_allocator,
        BufferCreateInfo {
            usage: BufferUsage::TRANSFER_DST,
            ..Default::default()
        },
        AllocationCreateInfo {
            memory_type_filter: MemoryTypeFilter::PREFER_HOST
                | MemoryTypeFilter::HOST_RANDOM_ACCESS,
            ..Default::default()
        },
        u64::from(width * height),
    )
    .unwrap();

    (dst_buffer, dst_image)
}

pub fn create_image_srcdst(
    width: u32,
    height: u32,
    memory_allocator: Arc<GenericMemoryAllocator<FreeListAllocator>>,
) -> Arc<Image> {
    let image: Arc<Image> = Image::new(
        memory_allocator,
        ImageCreateInfo {
            image_type: ImageType::Dim2d,
            format: Format::R32_SFLOAT,
            extent: [width, height, 1],
            usage: ImageUsage::TRANSFER_SRC | ImageUsage::TRANSFER_DST | ImageUsage::STORAGE,
            ..Default::default()
        },
        AllocationCreateInfo {
            memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
            ..Default::default()
        },
    )
    .unwrap();
    image
}

pub fn create_descriptor_set(
    images: impl IntoIterator<Item = (u32, Arc<Image>)>,
    descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,
    pipeline: &Arc<ComputePipeline>,
) -> Arc<DescriptorSet> {
    let descriptor_writes = images
        .into_iter()
        .map(|(binding, image)| (binding, ImageView::new_default(image).unwrap()))
        .map(|(binding, view)| WriteDescriptorSet::image_view(binding, view));

    let set: Arc<DescriptorSet> = DescriptorSet::new(
        descriptor_set_allocator,
        pipeline.layout().set_layouts().first().unwrap().clone(),
        descriptor_writes,
        [],
    )
    .unwrap();

    set
}

pub fn create_builder(
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    queue: &Arc<Queue>,
) -> AutoCommandBufferBuilder<PrimaryAutoCommandBuffer> {
    AutoCommandBufferBuilder::primary(
        command_buffer_allocator,
        queue.queue_family_index(),
        CommandBufferUsage::OneTimeSubmit,
    )
    .unwrap()
}

pub fn sync_device(
    device: Arc<Device>,
    queue: Arc<Queue>,
    command_buffer: Arc<PrimaryAutoCommandBuffer>,
) -> FenceSignalFuture<CommandBufferExecFuture<NowFuture>> {
    sync::now(device)
        .then_execute(queue, command_buffer)
        .unwrap()
        .then_signal_fence_and_flush()
        .unwrap()
}

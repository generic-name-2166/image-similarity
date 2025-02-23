#version 460

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(binding = 0, rgba8ui) uniform restrict readonly uimage2D input_image;
layout(binding = 1, r8ui) uniform restrict writeonly uimage2D output_image;

const int SRGB_LUMA_R = 2126;
const int SRGB_LUMA_G = 7152;
const int SRGB_LUMA_B = 722;
const int SRGB_LUMA_DIV = 10000;


void main(void) {
    ivec2 coords = ivec2(gl_GlobalInvocationID.xy);
    uvec4 pixel = imageLoad(input_image, coords);
    // That's how image crate does this
    // https://github.com/image-rs/image/blob/main/src/color.rs#L535 
    uint l = (
        SRGB_LUMA_R * pixel.r +
        SRGB_LUMA_G * pixel.g +
        SRGB_LUMA_B * pixel.b
    );
    uint luma = l / SRGB_LUMA_DIV;
    imageStore(output_image, coords, uvec4(luma, 0, 0, 255));
}

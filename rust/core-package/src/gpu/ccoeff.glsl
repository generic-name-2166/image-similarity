#version 460

const int LOCAL_SIZE = 4;
layout(local_size_x = LOCAL_SIZE, local_size_y = LOCAL_SIZE, local_size_z = 1) in;

layout(binding = 0, r8ui) uniform restrict readonly uimage2D signal_image;
layout(binding = 1, r8ui) uniform restrict readonly uimage2D template_image;
layout(binding = 2, r32f) uniform restrict readonly image2D summed_area_table;
layout(binding = 3, r32f) uniform restrict writeonly image2D output_image;

// For some reason Vulkan wants 64 bytes of push constants
layout(push_constant) uniform PushConstantData {
    float template_mean;
    int padding;
} pc;

void main(void) {
    ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
    ivec2 dimensions = imageSize(template_image);
    uint x = xy.x;
    uint y = xy.y;
    uint width = dimensions.x;
    uint height = dimensions.y;

    float top_left = imageLoad(
        summed_area_table,
        ivec2(x, y)
    ).r;
    float top_right = imageLoad(
        summed_area_table,
        ivec2(x + width, y)
    ).r;
    float bottom_left = imageLoad(
        summed_area_table,
        ivec2(x, y + height)
    ).r;
    float bottom_right = imageLoad(
        summed_area_table,
        ivec2(x + width, y + height)
    ).r;
    float image_window_sum = top_left + bottom_right - top_right - bottom_left;

    float product = 0.0;
    for (int x_prime = 0; x_prime < width; x_prime++) {
        for (int y_prime = 0; y_prime < height; y_prime++) {
            float template_pixel = imageLoad(template_image, ivec2(x_prime, y_prime)).r;
            float image_pixel = imageLoad(
                signal_image,
                ivec2(x + x_prime, y + y_prime)
            ).r;

            product += template_pixel * image_pixel;
        }
    }

    float image_window_product = pc.template_mean * image_window_sum;

    vec4 result = vec4(
        product - image_window_product,
        0, 0, 0
    );

    imageStore(output_image, xy, result);
}

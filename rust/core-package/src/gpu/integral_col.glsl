#version 460

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(binding = 0, r32f) uniform restrict readonly image2D input_image;
layout(binding = 1, r32f) uniform restrict writeonly image2D output_image;

void main(void) {
    uint x = gl_GlobalInvocationID.x;
    uint y = gl_GlobalInvocationID.y;

    float csum = 0.0;
    for (int i = 0; i <= y; i++) {
        ivec2 coords = ivec2(x, i);
        float pixel = imageLoad(input_image, coords).r;
        csum += pixel;
    }

    ivec2 coords = ivec2(x, y + 1);
    imageStore(output_image, coords, vec4(csum, 0, 0, 1.0));

    // Explicitly zero-out the first row, otherwise it's undefined
    if (y == 0) {
        imageStore(output_image, ivec2(x, 0), vec4(0, 0, 0, 1.0));
    }
}

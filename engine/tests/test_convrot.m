#include "h3_gpu.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define fail(message) do { \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (message)); \
    exit(1); \
} while (0)
#define require(condition, message) \
    do { if (!(condition)) fail(message); } while (0)

static float bf16_to_f32(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static uint16_t f32_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static int bf16_ordered(uint16_t value) {
    int magnitude = (int)(value & 0x7fffu);
    return (value & 0x8000u) ? -magnitude : magnitude;
}

static float *build_hadamard_256(void) {
    static const float h4[16] = {
         1.0f,  1.0f,  1.0f, -1.0f,
         1.0f,  1.0f, -1.0f,  1.0f,
         1.0f, -1.0f,  1.0f,  1.0f,
        -1.0f,  1.0f,  1.0f,  1.0f
    };
    float *current = malloc(sizeof(h4));
    require(current != NULL, "cannot allocate base Hadamard matrix");
    memcpy(current, h4, sizeof(h4));
    int size = 4;
    while (size < 256) {
        int next_size = size * 4;
        float *next = malloc((size_t)next_size * (size_t)next_size *
                             sizeof(float));
        require(next != NULL, "cannot allocate expanded Hadamard matrix");
        for (int block_row = 0; block_row < 4; block_row++) {
            for (int block_column = 0; block_column < 4; block_column++) {
                float factor = h4[block_row * 4 + block_column];
                for (int row = 0; row < size; row++) {
                    for (int column = 0; column < size; column++) {
                        int output_row = block_row * size + row;
                        int output_column = block_column * size + column;
                        next[output_row * next_size + output_column] =
                            factor * current[row * size + column];
                    }
                }
            }
        }
        free(current);
        current = next;
        size = next_size;
    }
    return current;
}

static void oracle_convrot(const uint16_t *input, uint16_t *output,
                           uint32_t rows, uint32_t columns,
                           const float *h256) {
    uint32_t groups_per_row = columns / 256u;
    for (uint32_t row = 0; row < rows; row++) {
        for (uint32_t group = 0; group < groups_per_row; group++) {
            const uint16_t *source = input + row * columns + group * 256u;
            uint16_t *destination =
                output + row * columns + group * 256u;
            for (uint32_t output_column = 0; output_column < 256u;
                 output_column++) {
                double sum = 0.0;
                for (uint32_t input_column = 0; input_column < 256u;
                     input_column++) {
                    sum += (double)bf16_to_f32(source[input_column]) *
                           (double)h256[input_column * 256u + output_column];
                }
                destination[output_column] =
                    f32_to_bf16((float)(sum / 16.0));
            }
        }
    }
}

static void test_random_rotation(h3_gpu *gpu) {
    enum { ROWS = 7, COLUMNS = 5376 };
    const size_t elements = (size_t)ROWS * COLUMNS;
    uint16_t *input = malloc(elements * sizeof(*input));
    uint16_t *expected = malloc(elements * sizeof(*expected));
    uint16_t *actual = malloc(elements * sizeof(*actual));
    require(input && expected && actual, "cannot allocate ConvRot test arrays");

    uint32_t state = 0x6d2b79f5u;
    for (size_t index = 0; index < elements; index++) {
        state = state * 1664525u + 1013904223u;
        int value = (int)(state % 2001u) - 1000;
        input[index] = f32_to_bf16((float)value / 411.0f);
    }
    float *h256 = build_hadamard_256();
    oracle_convrot(input, expected, ROWS, COLUMNS, h256);

    h3_gpu_tensor *tensor = h3_gpu_tensor_from_bf16(gpu, input, elements);
    require(tensor != NULL, "cannot allocate ConvRot GPU input");
    char error[512];
    require(h3_gpu_begin(gpu), "cannot begin ConvRot command stream");
    if (!h3_gpu_convrot_bf16(gpu, tensor, ROWS, COLUMNS)) {
        snprintf(error, sizeof(error), "ConvRot dispatch failed: %s",
                 h3_gpu_error(gpu));
        fail(error);
    }
    if (!h3_gpu_submit(gpu)) {
        snprintf(error, sizeof(error), "ConvRot submit failed: %s",
                 h3_gpu_error(gpu));
        fail(error);
    }
    require(h3_gpu_tensor_read_bf16(tensor, actual, elements),
            "cannot read ConvRot GPU output");

    size_t mismatches = 0;
    int max_ulp = 0;
    double before_energy = 0.0;
    double after_energy = 0.0;
    for (size_t row = 0; row < ROWS; row++) {
        for (size_t group = 0; group < COLUMNS / 256u; group++) {
            double group_before = 0.0;
            double group_after = 0.0;
            size_t base = row * COLUMNS + group * 256u;
            for (size_t lane = 0; lane < 256u; lane++) {
                size_t index = base + lane;
                int ulp = abs(bf16_ordered(actual[index]) -
                              bf16_ordered(expected[index]));
                if (ulp) mismatches++;
                if (ulp > max_ulp) max_ulp = ulp;
                double source = bf16_to_f32(input[index]);
                double rotated = bf16_to_f32(actual[index]);
                group_before += source * source;
                group_after += rotated * rotated;
            }
            before_energy += group_before;
            after_energy += group_after;
        }
    }
    printf("ConvRot oracle: %zu/%zu differing BF16 values, max ULP %d\n",
           mismatches, elements, max_ulp);
    printf("ConvRot energy: before %.9f after %.9f relative %.3g\n",
           before_energy, after_energy,
           fabs(after_energy - before_energy) / before_energy);
    require(max_ulp <= 1, "ConvRot differs from direct H256 oracle by >1 ULP");
    require(fabs(after_energy - before_energy) / before_energy < 0.002,
            "ConvRot changed activation energy unexpectedly");

    free(h256);
    free(actual);
    free(expected);
    free(input);
    h3_gpu_tensor_free(tensor);
}

static void test_constant_vector(h3_gpu *gpu) {
    enum { ROWS = 2, COLUMNS = 512 };
    const size_t elements = (size_t)ROWS * COLUMNS;
    uint16_t *input = malloc(elements * sizeof(*input));
    uint16_t *output = malloc(elements * sizeof(*output));
    require(input && output, "cannot allocate constant ConvRot arrays");
    for (size_t index = 0; index < elements; index++)
        input[index] = f32_to_bf16(1.0f);
    h3_gpu_tensor *tensor = h3_gpu_tensor_from_bf16(gpu, input, elements);
    require(tensor != NULL, "cannot allocate constant ConvRot GPU input");
    require(h3_gpu_begin(gpu), "cannot begin constant ConvRot command stream");
    require(h3_gpu_convrot_bf16(gpu, tensor, ROWS, COLUMNS),
            "constant ConvRot dispatch failed");
    require(h3_gpu_submit(gpu), "constant ConvRot submit failed");
    require(h3_gpu_tensor_read_bf16(tensor, output, elements),
            "cannot read constant ConvRot output");
    for (size_t index = 0; index < elements; index++)
        require(output[index] == f32_to_bf16(1.0f),
                "regular Hadamard did not preserve an all-ones group");
    free(output);
    free(input);
    h3_gpu_tensor_free(tensor);
}

static void test_int8_weight_layout(h3_gpu *gpu) {
    if (!h3_gpu_has_int8_mlp(gpu)) {
        printf("INT8 layout test skipped: TensorOps unavailable\n");
        return;
    }
    enum { ROWS = 128, INPUT_DIM = 256, OUTPUT_DIM = 128 };
    const size_t weight_count = (size_t)INPUT_DIM * OUTPUT_DIM;
    int8_t *weights = calloc(weight_count, sizeof(*weights));
    uint16_t *input = malloc((size_t)ROWS * INPUT_DIM * sizeof(*input));
    uint16_t *output =
        malloc((size_t)ROWS * OUTPUT_DIM * sizeof(*output));
    require(weights && input && output, "cannot allocate INT8 layout arrays");
    for (int column = 0; column < OUTPUT_DIM; column++)
        weights[column * INPUT_DIM + column] = 127;
    for (size_t index = 0; index < (size_t)ROWS * INPUT_DIM; index++)
        input[index] = f32_to_bf16(1.0f);

    h3_gpu_tensor *tensor = h3_gpu_tensor_new_i8(gpu, weight_count);
    require(tensor != NULL, "cannot allocate INT8 weight tensor");
    require(h3_gpu_tensor_write_i8(tensor, weights, weight_count),
            "cannot upload row-major INT8 weight tensor");
    require(!h3_gpu_tensor_write_i8(tensor, weights, weight_count + 1u),
            "INT8 writer accepted an oversized payload");
    require(!h3_gpu_tensor_write_i8(NULL, weights, 1u),
            "INT8 writer accepted a null tensor");

    float scales[OUTPUT_DIM];
    for (size_t index = 0; index < OUTPUT_DIM; index++)
        scales[index] = 1.0f / 127.0f;
    h3_gpu_tensor *scale_tensor =
        h3_gpu_tensor_from_f32(gpu, scales, OUTPUT_DIM);
    h3_gpu_tensor *input_tensor =
        h3_gpu_tensor_from_bf16(gpu, input, (size_t)ROWS * INPUT_DIM);
    h3_gpu_tensor *output_tensor =
        h3_gpu_tensor_new_bf16(gpu, (size_t)ROWS * OUTPUT_DIM);
    h3_gpu_tensor *quantized =
        h3_gpu_tensor_new_i8(gpu, (size_t)ROWS * INPUT_DIM);
    h3_gpu_tensor *input_scales = h3_gpu_tensor_new_f32(gpu, ROWS);
    require(scale_tensor && input_tensor && output_tensor && quantized &&
            input_scales, "cannot allocate INT8 layout tensors");

    require(h3_gpu_begin(gpu), "cannot begin INT8 layout command stream");
    if (!h3_gpu_linear_int8_bf16(
            gpu, output_tensor, quantized, input_scales, input_tensor,
            tensor, scale_tensor, ROWS, INPUT_DIM, OUTPUT_DIM, 0)) {
        char error[512];
        snprintf(error, sizeof(error), "INT8 layout linear failed: %s",
                 h3_gpu_error(gpu));
        fail(error);
    }
    require(h3_gpu_submit(gpu), "INT8 layout linear submit failed");
    require(h3_gpu_tensor_read_bf16(output_tensor, output,
                                    (size_t)ROWS * OUTPUT_DIM),
            "cannot read INT8 layout output");
    double maximum_error = 0.0;
    for (size_t index = 0; index < (size_t)ROWS * OUTPUT_DIM; index++) {
        double error = fabs((double)bf16_to_f32(output[index]) - 1.0);
        if (error > maximum_error) maximum_error = error;
    }
    printf("INT8 row-major weight/scale max error: %.6g\n", maximum_error);
    require(maximum_error < 0.01,
            "INT8 row-major weight/scale layout did not preserve identity");

    h3_gpu_tensor_free(input_scales);
    h3_gpu_tensor_free(quantized);
    h3_gpu_tensor_free(output_tensor);
    h3_gpu_tensor_free(input_tensor);
    h3_gpu_tensor_free(scale_tensor);
    h3_gpu_tensor_free(tensor);
    free(output);
    free(input);
    free(weights);
}

static void test_mlp_convrot(h3_gpu *gpu) {
    if (!h3_gpu_has_int8_mlp(gpu)) {
        printf("MLP ConvRot test skipped: TensorOps unavailable\n");
        return;
    }
    enum {
        ROWS = 128,
        INPUT_DIM = 128,
        HIDDEN_DIM = 1024,
        OUTPUT_DIM = 128
    };
    const size_t fc1_count = (size_t)HIDDEN_DIM * 2u * INPUT_DIM;
    const size_t fc2_count = (size_t)OUTPUT_DIM * HIDDEN_DIM;
    int8_t *fc1_weights = calloc(fc1_count, sizeof(*fc1_weights));
    int8_t *fc2_weights = malloc(fc2_count * sizeof(*fc2_weights));
    float *fc1_scales =
        malloc((size_t)HIDDEN_DIM * 2u * sizeof(*fc1_scales));
    float *fc2_scales = malloc(OUTPUT_DIM * sizeof(*fc2_scales));
    uint16_t *input = malloc((size_t)ROWS * INPUT_DIM * sizeof(*input));
    require(fc1_weights && fc2_weights && fc1_scales && fc2_scales && input,
            "cannot allocate MLP ConvRot hosts");
    uint32_t state = 0xa341316cu;
    for (size_t index = 0; index < fc2_count; index++) {
        state = state * 1664525u + 1013904223u;
        fc2_weights[index] = (int8_t)((int)(state % 81u) - 40);
    }
    for (uint32_t hidden = 0; hidden < HIDDEN_DIM; hidden++) {
        fc1_weights[(size_t)hidden * INPUT_DIM] = 127;
        fc1_weights[(size_t)(HIDDEN_DIM + hidden) * INPUT_DIM +
                    hidden % INPUT_DIM] = 127;
    }
    for (size_t index = 0; index < (size_t)HIDDEN_DIM * 2u; index++)
        fc1_scales[index] = 1.0f / 127.0f;
    for (size_t index = 0; index < OUTPUT_DIM; index++)
        fc2_scales[index] = 1.0f / 4096.0f;
    for (uint32_t row = 0; row < ROWS; row++) {
        for (uint32_t column = 0; column < INPUT_DIM; column++) {
            float value = 0.25f + (float)(column % 17u) * 0.0625f +
                          (float)(row % 7u) * 0.015625f;
            input[(size_t)row * INPUT_DIM + column] = f32_to_bf16(value);
        }
    }

    h3_gpu_tensor *input_tensor =
        h3_gpu_tensor_from_bf16(gpu, input, (size_t)ROWS * INPUT_DIM);
    h3_gpu_tensor *fc1_tensor = h3_gpu_tensor_new_i8(gpu, fc1_count);
    h3_gpu_tensor *fc2_tensor = h3_gpu_tensor_new_i8(gpu, fc2_count);
    h3_gpu_tensor *fc1_scale_tensor =
        h3_gpu_tensor_from_f32(gpu, fc1_scales, (size_t)HIDDEN_DIM * 2u);
    h3_gpu_tensor *fc2_scale_tensor =
        h3_gpu_tensor_from_f32(gpu, fc2_scales, OUTPUT_DIM);
    h3_gpu_tensor *activated_tensor =
        h3_gpu_tensor_new_bf16(gpu, (size_t)ROWS * HIDDEN_DIM);
    h3_gpu_tensor *quantized_tensor = h3_gpu_tensor_new_i8(
        gpu, (size_t)ROWS * HIDDEN_DIM);
    h3_gpu_tensor *activation_scale_tensor =
        h3_gpu_tensor_new_f32(gpu, ROWS);
    h3_gpu_tensor *output_tensor =
        h3_gpu_tensor_new_bf16(gpu, (size_t)ROWS * OUTPUT_DIM);
    require(input_tensor && fc1_tensor && fc2_tensor &&
            fc1_scale_tensor && fc2_scale_tensor && activated_tensor &&
            quantized_tensor && activation_scale_tensor && output_tensor,
            "cannot allocate MLP ConvRot tensors");
    require(h3_gpu_tensor_write_i8(fc1_tensor, fc1_weights, fc1_count),
            "cannot write FC1 ConvRot test weights");
    require(h3_gpu_tensor_write_i8(fc2_tensor, fc2_weights, fc2_count),
            "cannot write FC2 ConvRot test weights");

    uint16_t *plain_activated =
        malloc((size_t)ROWS * HIDDEN_DIM * sizeof(*plain_activated));
    uint16_t *rotated_activated =
        malloc((size_t)ROWS * HIDDEN_DIM * sizeof(*rotated_activated));
    uint16_t *expected_rotation =
        malloc((size_t)ROWS * HIDDEN_DIM * sizeof(*expected_rotation));
    uint16_t *actual_output =
        malloc((size_t)ROWS * OUTPUT_DIM * sizeof(*actual_output));
    require(plain_activated && rotated_activated && expected_rotation &&
            actual_output, "cannot allocate MLP ConvRot comparison arrays");

    setenv("H3_INT8_GROUP_FC2_THREADGROUP", "1", 1);
    require(h3_gpu_begin(gpu), "cannot begin MLP ConvRot baseline");
    if (!h3_gpu_mlp_int8_bf16(
            gpu, output_tensor, activated_tensor, quantized_tensor,
            activation_scale_tensor, input_tensor, fc1_tensor,
            fc1_scale_tensor, fc2_tensor, fc2_scale_tensor, NULL, NULL,
            ROWS, INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM, 1, 0, 0, 0, 0)) {
        char error[512];
        snprintf(error, sizeof(error), "baseline INT8 MLP failed: %s",
                 h3_gpu_error(gpu));
        fail(error);
    }
    require(h3_gpu_submit(gpu), "cannot submit baseline INT8 MLP");
    require(h3_gpu_tensor_read_bf16(
                activated_tensor, plain_activated,
                (size_t)ROWS * HIDDEN_DIM),
            "cannot read baseline MLP activation");

    require(h3_gpu_begin(gpu), "cannot begin rotated MLP");
    if (!h3_gpu_mlp_int8_bf16(
            gpu, output_tensor, activated_tensor, quantized_tensor,
            activation_scale_tensor, input_tensor, fc1_tensor,
            fc1_scale_tensor, fc2_tensor, fc2_scale_tensor, NULL, NULL,
            ROWS, INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM, 1, 0, 0, 0, 1)) {
        char error[512];
        snprintf(error, sizeof(error), "rotated INT8 MLP failed: %s",
                 h3_gpu_error(gpu));
        fail(error);
    }
    require(h3_gpu_submit(gpu), "cannot submit rotated INT8 MLP");
    require(h3_gpu_tensor_read_bf16(
                activated_tensor, rotated_activated,
                (size_t)ROWS * HIDDEN_DIM),
            "cannot read rotated MLP activation");
    require(h3_gpu_tensor_read_bf16(
                output_tensor, actual_output,
                (size_t)ROWS * OUTPUT_DIM),
            "cannot read rotated MLP output");

    float *h256 = build_hadamard_256();
    oracle_convrot(plain_activated, expected_rotation,
                   ROWS, HIDDEN_DIM, h256);
    int activation_ulp = 0;
    for (size_t index = 0; index < (size_t)ROWS * HIDDEN_DIM; index++) {
        int ulp = abs(bf16_ordered(rotated_activated[index]) -
                      bf16_ordered(expected_rotation[index]));
        if (ulp > activation_ulp) activation_ulp = ulp;
    }
    require(activation_ulp <= 1,
            "MLP did not rotate SwiGLU activation before FC2 quantization");

    int output_ulp = 0;
    for (uint32_t row = 0; row < ROWS; row++) {
        const uint16_t *source =
            expected_rotation + (size_t)row * HIDDEN_DIM;
        float maximum = 0.0f;
        for (uint32_t column = 0; column < HIDDEN_DIM; column++) {
            float magnitude = fabsf(bf16_to_f32(source[column]));
            if (magnitude > maximum) maximum = magnitude;
        }
        float input_scale =
            maximum > 0.0f ? maximum / 127.0f : 1.0f / 127.0f;
        float inverse = maximum > 0.0f ? 127.0f / maximum : 127.0f;
        for (uint32_t output_column = 0; output_column < OUTPUT_DIM;
             output_column++) {
            int32_t dot = 0;
            const int8_t *weights =
                fc2_weights + (size_t)output_column * HIDDEN_DIM;
            for (uint32_t column = 0; column < HIDDEN_DIM; column++) {
                long rounded =
                    lrintf(bf16_to_f32(source[column]) * inverse);
                int quantized = (int)rounded;
                if (quantized > 127) quantized = 127;
                if (quantized < -127) quantized = -127;
                dot += quantized * (int)weights[column];
            }
            float value = (float)dot * input_scale *
                          fc2_scales[output_column];
            uint16_t expected = f32_to_bf16(value);
            uint16_t actual = actual_output[
                (size_t)row * OUTPUT_DIM + output_column];
            int ulp =
                abs(bf16_ordered(actual) - bf16_ordered(expected));
            if (ulp > output_ulp) output_ulp = ulp;
        }
    }
    printf("MLP ConvRot: activation max ULP %d, FC2 output max ULP %d\n",
           activation_ulp, output_ulp);
    require(output_ulp <= 2,
            "rotated MLP FC2 output differs from independent grouped oracle");

    free(h256);
    free(actual_output);
    free(expected_rotation);
    free(rotated_activated);
    free(plain_activated);
    h3_gpu_tensor_free(output_tensor);
    h3_gpu_tensor_free(activation_scale_tensor);
    h3_gpu_tensor_free(quantized_tensor);
    h3_gpu_tensor_free(activated_tensor);
    h3_gpu_tensor_free(fc2_scale_tensor);
    h3_gpu_tensor_free(fc1_scale_tensor);
    h3_gpu_tensor_free(fc2_tensor);
    h3_gpu_tensor_free(fc1_tensor);
    h3_gpu_tensor_free(input_tensor);
    free(input);
    free(fc2_scales);
    free(fc1_scales);
    free(fc2_weights);
    free(fc1_weights);
}

int main(void) {
    char error[512];
    h3_gpu *gpu = h3_gpu_create("h3_shaders.metal", error, sizeof(error));
    if (!gpu) {
        fprintf(stderr, "FAIL Metal setup: %s\n", error);
        return 1;
    }
    test_random_rotation(gpu);
    test_constant_vector(gpu);
    test_int8_weight_layout(gpu);
    test_mlp_convrot(gpu);
    h3_gpu_free(gpu);
    printf("PASS ConvRot and INT8 layout\n");
    return 0;
}

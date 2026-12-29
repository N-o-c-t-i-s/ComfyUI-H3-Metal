#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* The dequantization helper is translation-unit private. Including the
 * implementation keeps this a focused white-box regression test without
 * widening the public encoder API. */
#define H3_TE_CONVROT_TEST
#include "../h3_text_encoder.c"

static int h4_value(size_t row, size_t column) {
    static const int matrix[4][4] = {
        {1, 1, 1, -1},
        {1, 1, -1, 1},
        {1, -1, 1, 1},
        {-1, 1, 1, 1}
    };
    return matrix[row][column];
}

static int hadamard_sign(size_t output, size_t input) {
    int sign = 1;
    for (unsigned factor = 0; factor < 4; factor++) {
        unsigned shift = (3u - factor) * 2u;
        sign *= h4_value((output >> shift) & 3u, (input >> shift) & 3u);
    }
    return sign;
}

static int check_group(const int8_t source[TEXT_INT8_GROUP], float scale,
                       const char *label) {
    uint16_t actual[TEXT_INT8_GROUP];
    text_int8_group_to_bf16(source, actual, scale);
    for (size_t output = 0; output < TEXT_INT8_GROUP; output++) {
        int sum = 0;
        for (size_t input = 0; input < TEXT_INT8_GROUP; input++)
            sum += (int)source[input] * hadamard_sign(output, input);
        float expected = round_bf16((float)sum * (scale * 0.0625f));
        uint32_t bits;
        memcpy(&bits, &expected, sizeof(bits));
        uint16_t expected_bf16 = (uint16_t)(bits >> 16);
        if (actual[output] != expected_bf16) {
            fprintf(stderr,
                    "%s mismatch at %zu: actual %04x expected %04x\n",
                    label, output, actual[output], expected_bf16);
            return 0;
        }
    }
    return 1;
}

int main(void) {
    int8_t values[TEXT_INT8_GROUP];
    uint32_t state = UINT32_C(0x4d595df4);
    for (size_t index = 0; index < TEXT_INT8_GROUP; index++) {
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        values[index] = (int8_t)((int)(state >> 24) - 128);
    }
    if (!check_group(values, 0.013754321f, "pseudo-random group"))
        return 1;

    for (size_t index = 0; index < TEXT_INT8_GROUP; index++) {
        values[index] = (int8_t)(127 * hadamard_sign(0, index));
    }
    if (!check_group(values, 0.001234567f, "maximum-magnitude group"))
        return 1;
    for (size_t index = 0; index < TEXT_INT8_GROUP; index++)
        values[index] = (int8_t)(-128 * hadamard_sign(15, index));
    if (!check_group(values, 0.03125f, "negative extreme group"))
        return 1;

    puts("ok: ConvRot inverse Hadamard and BF16 rounding match the direct oracle");
    return 0;
}

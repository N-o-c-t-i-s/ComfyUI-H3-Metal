#include "h3_lora.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define require(ok, why) do { \
    if (!(ok)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (why)); \
        exit(1); \
    } \
} while (0)

static void hadamard_row0(float *row) {
    static const int h4[4][4] = {
        {1, 1, 1, -1}, {1, 1, -1, 1}, {1, -1, 1, 1}, {-1, 1, 1, 1},
    };
    for (size_t column = 0; column < 256; column++) {
        int value = 1;
        size_t index = column;
        for (int stage = 0; stage < 4; stage++) {
            value *= h4[0][index & 3];
            index >>= 2;
        }
        row[column] = (float)value;
    }
}

static void test_accumulation_and_requantization(void) {
    enum { ROWS = 2, COLUMNS = 256 };
    float a[COLUMNS];
    hadamard_row0(a);
    float b0[ROWS] = {1.5f, 0}, b1[ROWS] = {-2, 0};
    h3_lora_factor factors[] = {
        {a, b0, H3_DTYPE_F32, H3_DTYPE_F32, 1, 1.0f},
        {a, b1, H3_DTYPE_F32, H3_DTYPE_F32, 1, 0.5f},
    };
    h3_lora_target target = {
        .name = "blocks.0.mlp.fc2.weight",
        .rows = ROWS,
        .columns = COLUMNS,
        .dtype = H3_DTYPE_BF16,
        .factors = factors,
        .factor_count = 2,
    };
    int8_t values[ROWS * COLUMNS] = {0};
    float scales[ROWS] = {0};
    values[1] = 127;
    scales[0] = 0.1f;
    char error[256];
    require(h3_lora_merge_convrot(&target, values, scales, error, sizeof(error)),
            error);

    /* Two factors cancel to +8 at column zero; column one keeps base 12.7. */
    double expected_max = 12.7;
    double expected_scale = expected_max / 127.0;
    require(fabs((double)scales[0] - expected_scale) < 1e-6,
            "single row scale after accumulating both adapters");
    require(values[0] == 80, "two adapters accumulated before one quantization");
    require(values[1] == 127, "accepted value maximum uses symmetric 127");
    for (size_t column = 2; column < COLUMNS; column++)
        require(values[column] == 0, "Kronecker Hadamard rotation localization");
    require(scales[0] > 0 && values[0] != 0,
            "adapters changed the quantized base instead of no-op metadata");
    for (size_t column = 0; column < COLUMNS; column++)
        require(values[COLUMNS + column] == 0, "zero row stays zero");
    require(scales[1] == 0, "zero row receives zero scale");
    for (size_t column = 0; column < COLUMNS; column++)
        require(a[column] == ((((column >> 0) & 3) == 3 ? -1 : 1) *
                              (((column >> 2) & 3) == 3 ? -1 : 1) *
                              (((column >> 4) & 3) == 3 ? -1 : 1) *
                              (((column >> 6) & 3) == 3 ? -1 : 1)),
                "caller-owned A factor remains unchanged");
}

static void test_interleaved_qkv_rows(void) {
    enum { ROWS = 12, COLUMNS = 256, HEADS = 2, HEAD_DIM = 2 };
    float a[COLUMNS], b[ROWS];
    hadamard_row0(a);
    for (size_t row = 0; row < ROWS; row++)
        b[row] = (float)(row + 1);
    h3_lora_factor factor = {a, b, H3_DTYPE_F32, H3_DTYPE_F32, 1, 0.25f};
    h3_lora_target target = {
        .name = "blocks.49.attn.qkv_proj.weight",
        .rows = ROWS,
        .columns = COLUMNS,
        .dtype = H3_DTYPE_BF16,
        .heads = HEADS,
        .head_dim = HEAD_DIM,
        .factors = &factor,
        .factor_count = 1,
    };
    int8_t values[ROWS * COLUMNS] = {0};
    float scales[ROWS];
    for (size_t row = 0; row < ROWS; row++)
        scales[row] = 1;
    char error[256];
    require(h3_lora_merge_convrot(&target, values, scales, error, sizeof(error)),
            error);

    for (size_t native = 0; native < ROWS; native++) {
        size_t head = native / (3 * HEAD_DIM);
        size_t q = (native / HEAD_DIM) % 3;
        size_t d = native % HEAD_DIM;
        size_t packed = (q * HEADS + head) * HEAD_DIM + d;
        double expected = 16.0 * 0.25 * (double)(packed + 1);
        require(fabs((double)values[native * COLUMNS] * scales[native] - expected) <
                    0.5 * scales[native],
                "B keeps native interleaved QKV row mapping");
        for (size_t column = 1; column < COLUMNS; column++)
            require(values[native * COLUMNS + column] == 0,
                    "rotated QKV adapter stays at column zero");
    }
}

static double hadamard_entry(size_t row, size_t column) {
    static const int h4[4][4] = {
        {1, 1, 1, -1}, {1, 1, -1, 1}, {1, -1, 1, 1}, {-1, 1, 1, 1},
    };
    double value = 1;
    for (int stage = 0; stage < 4; stage++) {
        value *= (double)h4[(row >> (2 * stage)) & 3][(column >> (2 * stage)) & 3];
    }
    return value / 16.0;
}

static uint32_t random_state = 0x12345678u;
static float random_value(int scale) {
    random_state = random_state * 1664525u + 1013904223u;
    return (float)((int)(random_state >> 8) % (2 * scale + 1) - scale) /
           (float)scale;
}

static void test_random_dense_oracle(void) {
    enum { ROWS = 3, COLUMNS = 256 };
    float a0[2 * COLUMNS], a1[COLUMNS], b0[ROWS * 2], b1[ROWS];
    for (size_t i = 0; i < 2 * COLUMNS; i++)
        a0[i] = random_value(8);
    for (size_t i = 0; i < COLUMNS; i++)
        a1[i] = random_value(8);
    for (size_t i = 0; i < ROWS * 2; i++)
        b0[i] = random_value(8);
    for (size_t i = 0; i < ROWS; i++)
        b1[i] = random_value(8);
    h3_lora_factor factors[] = {
        {a0, b0, H3_DTYPE_F32, H3_DTYPE_F32, 2, 0.375f},
        {a1, b1, H3_DTYPE_F32, H3_DTYPE_F32, 1, -0.625f},
    };
    h3_lora_target target = {
        .name = "blocks.17.mlp.fc2.weight",
        .rows = ROWS,
        .columns = COLUMNS,
        .dtype = H3_DTYPE_BF16,
        .factors = factors,
        .factor_count = 2,
    };
    int8_t base[ROWS * COLUMNS], values[ROWS * COLUMNS];
    float original_scale[ROWS];
    for (size_t row = 0; row < ROWS; row++) {
        random_state = 0x91e10da5u + (uint32_t)row * 31337u;
        original_scale[row] = 0.03125f + random_value(32) * 0.01f;
        for (size_t column = 0; column < COLUMNS; column++)
            base[row * COLUMNS + column] =
                (int8_t)((int)(random_state >> 8) % 101 - 50);
    }
    memcpy(values, base, sizeof(values));
    float scales[ROWS];
    memcpy(scales, original_scale, sizeof(scales));
    char error[256];
    require(h3_lora_merge_convrot(&target, values, scales, error, sizeof(error)),
            error);

    int exact = 0;
    for (size_t row = 0; row < ROWS; row++) {
        for (size_t column = 0; column < COLUMNS; column++) {
            double expected = 0;
            for (size_t k = 0; k < COLUMNS; k++) {
                expected += hadamard_entry(k, column) *
                            ((double)b0[row * 2] * a0[k] +
                             (double)b0[row * 2 + 1] * a0[COLUMNS + k]);
            }
            expected *= 0.375;
            double second = 0;
            for (size_t k = 0; k < COLUMNS; k++)
                second += hadamard_entry(k, column) * a1[k];
            expected += -0.625 * b1[row] * second;
            expected += original_scale[row] *
                        (double)base[row * COLUMNS + column];
            double actual = (double)values[row * COLUMNS + column] * scales[row];
            require(fabs(actual - expected) <= 0.5001 * scales[row] + 1e-6,
                    "dense Kronecker oracle within one symmetric quant step");
            long oracle = lrintf((float)(expected / scales[row]));
            if (oracle == values[row * COLUMNS + column])
                exact++;
        }
    }
    require(exact > ROWS * COLUMNS * 98 / 100,
            "random dense oracle matches nearly every rounded coefficient");
}

static void test_validation(void) {
    float a[256] = {1}, b[2] = {1, 1};
    h3_lora_factor factor = {a, b, H3_DTYPE_F32, H3_DTYPE_F32, 1, 1};
    int8_t values[2 * 256] = {0};
    float scales[2] = {1, 1};
    char error[256];
    h3_lora_target target = {
        .name = "blocks.0.mlp.fc2.weight",
        .rows = 2,
        .columns = 256,
        .dtype = H3_DTYPE_F32,
        .factors = &factor,
        .factor_count = 1,
    };

    target.name = "blocks.50.mlp.fc2.weight";
    require(!h3_lora_merge_convrot(&target, values, scales, error, sizeof(error)),
            "main blocks outside zero-based 0..49 rejected");
    target.name = "token_refiner.blocks.0.mlp.fc2.weight";
    require(!h3_lora_merge_convrot(&target, values, scales, error, sizeof(error)),
            "token refiner stays on its BF16 path");
    target.name = "blocks.0.adaln_proj.linear.weight";
    require(!h3_lora_merge_convrot(&target, values, scales, error, sizeof(error)),
            "non-ConvRot projection rejected");
    target.name = "blocks.0.mlp.fc2.weight";
    target.columns = 128;
    target.factors = &factor;
    require(!h3_lora_merge_convrot(&target, values, scales, error, sizeof(error)),
            "non-256-aligned input rejected");
    target.columns = 256;
    scales[1] = NAN;
    require(!h3_lora_merge_convrot(&target, values, scales, error, sizeof(error)),
            "nonfinite scale rejected");
    scales[1] = -1;
    require(!h3_lora_merge_convrot(&target, values, scales, error, sizeof(error)),
            "negative scale rejected");
}

int main(void) {
    test_accumulation_and_requantization();
    test_interleaved_qkv_rows();
    test_random_dense_oracle();
    test_validation();
    puts("ConvRot LoRA tests passed");
    return 0;
}

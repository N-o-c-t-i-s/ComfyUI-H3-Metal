#include "h3_text_encoder.h"

#include "h3_weights.h"

#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

enum {
    TEXT_LAYERS = 50,
    TEXT_VOCAB = 151936,
    TEXT_HIDDEN = 5120,
    TEXT_INTERMEDIATE = 25600,
    TEXT_QUERY_HEADS = 64,
    TEXT_KV_HEADS = 8,
    TEXT_HEAD_DIM = 128,
    TEXT_QUERY_DIM = TEXT_QUERY_HEADS * TEXT_HEAD_DIM,
    TEXT_KV_DIM = TEXT_KV_HEADS * TEXT_HEAD_DIM,
    TEXT_ROPE_HALF = TEXT_HEAD_DIM / 2,
    TEXT_DEFERRED_WEIGHTS = 1 + TEXT_LAYERS * 11,
    TEXT_INT8_GROUP = 256,
    TEXT_INT8_MAX_WORKERS = 4,
    TEXT_INT8_MAX_TILE_ROWS = 8,
    TEXT_INT8_QUANT_BYTES = 72
};

static const float TEXT_RMS_EPSILON = 1e-6f;
static const float TEXT_ROPE_THETA = 5000000.0f;
static const char TEXT_INT8_QUANT_CONFIG[] =
    "{\"format\": \"int8_tensorwise\", \"convrot\": true, "
    "\"convrot_groupsize\": 256}";
_Static_assert(sizeof(TEXT_INT8_QUANT_CONFIG) - 1 == TEXT_INT8_QUANT_BYTES,
               "unexpected Comfy INT8 quantization config length");

static float round_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    bits &= UINT32_C(0xffff0000);
    memcpy(&value, &bits, sizeof(value));
    return value;
}

/* qdata is W_rot quantized rowwise as int8. ConvRot has a regular
 * normalized symmetric Hadamard H256 = kron(H4, H4, H4, H4), so the
 * inverse rotation is H256 * q / 16. Every intermediate remains within
 * int16 for int8 inputs, making the four butterfly stages exact. */
static void text_int8_group_to_bf16(const int8_t *source,
                                    uint16_t *destination,
                                    float row_scale) {
    const float scale = row_scale * 0.0625f;
    int16_t work[TEXT_INT8_GROUP];
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (size_t index = 0; index < TEXT_INT8_GROUP; index += 16) {
        int8x16_t packed = vld1q_s8(source + index);
        vst1q_s16(work + index, vmovl_s8(vget_low_s8(packed)));
        vst1q_s16(work + index + 8, vmovl_s8(vget_high_s8(packed)));
    }
    for (size_t base = 0; base < TEXT_INT8_GROUP; base += 16) {
        int16x4x4_t input = vld4_s16(work + base);
        int16x4_t x0 = input.val[0], x1 = input.val[1];
        int16x4_t x2 = input.val[2], x3 = input.val[3];
        int16x4_t sum01 = vadd_s16(x0, x1);
        int16x4_t diff01 = vsub_s16(x0, x1);
        int16x4_t sum23 = vadd_s16(x2, x3);
        int16x4_t diff23 = vsub_s16(x2, x3);
        int16x4x4_t output;
        output.val[0] = vadd_s16(sum01, diff23);
        output.val[1] = vsub_s16(sum01, diff23);
        output.val[2] = vadd_s16(diff01, sum23);
        output.val[3] = vsub_s16(sum23, diff01);
        vst4_s16(work + base, output);
    }
    for (size_t stride = 4; stride < TEXT_INT8_GROUP; stride *= 4) {
        const size_t block = stride * 4;
        for (size_t base = 0; base < TEXT_INT8_GROUP; base += block) {
            for (size_t offset = 0; offset < stride; offset += 4) {
                int16_t *pointer = work + base + offset;
                int16x4_t x0 = vld1_s16(pointer);
                int16x4_t x1 = vld1_s16(pointer + stride);
                int16x4_t x2 = vld1_s16(pointer + 2 * stride);
                int16x4_t x3 = vld1_s16(pointer + 3 * stride);
                int16x4_t sum01 = vadd_s16(x0, x1);
                int16x4_t diff01 = vsub_s16(x0, x1);
                int16x4_t sum23 = vadd_s16(x2, x3);
                int16x4_t diff23 = vsub_s16(x2, x3);
                vst1_s16(pointer, vadd_s16(sum01, diff23));
                vst1_s16(pointer + stride, vsub_s16(sum01, diff23));
                vst1_s16(pointer + 2 * stride, vadd_s16(diff01, sum23));
                vst1_s16(pointer + 3 * stride, vsub_s16(sum23, diff01));
            }
        }
    }
    const float32x4_t vector_scale = vdupq_n_f32(scale);
    const uint32x4_t rounding_bias = vdupq_n_u32(0x7fffu);
    const uint32x4_t one = vdupq_n_u32(1u);
    for (size_t index = 0; index < TEXT_INT8_GROUP; index += 8) {
        int16x8_t values = vld1q_s16(work + index);
        float32x4_t low = vmulq_f32(
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(values))), vector_scale);
        float32x4_t high = vmulq_f32(
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(values))), vector_scale);
        uint32x4_t low_bits = vreinterpretq_u32_f32(low);
        uint32x4_t high_bits = vreinterpretq_u32_f32(high);
        uint32x4_t low_lsb = vandq_u32(vshrq_n_u32(low_bits, 16), one);
        uint32x4_t high_lsb = vandq_u32(vshrq_n_u32(high_bits, 16), one);
        uint16x4_t low_bf16 = vshrn_n_u32(
            vaddq_u32(low_bits, vaddq_u32(rounding_bias, low_lsb)), 16);
        uint16x4_t high_bf16 = vshrn_n_u32(
            vaddq_u32(high_bits, vaddq_u32(rounding_bias, high_lsb)), 16);
        vst1_u16(destination + index, low_bf16);
        vst1_u16(destination + index + 4, high_bf16);
    }
#else
    for (size_t index = 0; index < TEXT_INT8_GROUP; index++)
        work[index] = (int16_t)source[index];
    for (size_t base = 0; base < TEXT_INT8_GROUP; base += 4) {
        int x0 = work[base], x1 = work[base + 1];
        int x2 = work[base + 2], x3 = work[base + 3];
        int sum01 = x0 + x1, diff01 = x0 - x1;
        int sum23 = x2 + x3, diff23 = x2 - x3;
        work[base] = (int16_t)(sum01 + diff23);
        work[base + 1] = (int16_t)(sum01 - diff23);
        work[base + 2] = (int16_t)(diff01 + sum23);
        work[base + 3] = (int16_t)(sum23 - diff01);
    }
    for (size_t stride = 4; stride < TEXT_INT8_GROUP; stride *= 4) {
        const size_t block = stride * 4;
        for (size_t base = 0; base < TEXT_INT8_GROUP; base += block) {
            for (size_t offset = 0; offset < stride; offset++) {
                size_t at = base + offset;
                int x0 = work[at], x1 = work[at + stride];
                int x2 = work[at + 2 * stride], x3 = work[at + 3 * stride];
                int sum01 = x0 + x1, diff01 = x0 - x1;
                int sum23 = x2 + x3, diff23 = x2 - x3;
                work[at] = (int16_t)(sum01 + diff23);
                work[at + stride] = (int16_t)(sum01 - diff23);
                work[at + 2 * stride] = (int16_t)(diff01 + sum23);
                work[at + 3 * stride] = (int16_t)(sum23 - diff01);
            }
        }
    }
    for (size_t index = 0; index < TEXT_INT8_GROUP; index++) {
        float value = round_bf16((float)work[index] * scale);
        uint32_t bits;
        memcpy(&bits, &value, sizeof(bits));
        destination[index] = (uint16_t)(bits >> 16);
    }
#endif
}

#ifndef H3_TE_CONVROT_TEST

typedef struct {
    h3_gpu_tensor *input_norm;
    h3_gpu_tensor *query;
    h3_gpu_tensor *key;
    h3_gpu_tensor *value;
    h3_gpu_tensor *query_norm;
    h3_gpu_tensor *key_norm;
    h3_gpu_tensor *attention_output;
    h3_gpu_tensor *post_norm;
    h3_gpu_tensor *gate;
    h3_gpu_tensor *up;
    h3_gpu_tensor *down;
} text_layer_weights;

typedef struct {
    const h3_weight_store *store;
    h3_gpu *gpu;
    h3_gpu_tensor *deferred[TEXT_DEFERRED_WEIGHTS];
    size_t deferred_count;
    char *error;
    size_t error_size;
} load_context;

typedef struct {
    const h3_weight_store *store;
    int layer;
    text_layer_weights *weights;
    int lane;
    int lanes;
    int ok;
    char error[512];
} text_layer_prefetch;

typedef struct {
    int occupied;
    int active;
    int layer;
    int lanes;
    load_context load;
    text_layer_weights weights;
    text_layer_prefetch prefetch[8];
    pthread_t threads[8];
    int started[8];
} text_prefetch_slot;

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static h3_gpu_tensor *defer(load_context *load, h3_gpu_tensor *tensor) {
    if (!tensor) return NULL;
    if (load->deferred_count >= TEXT_DEFERRED_WEIGHTS) {
        fail(load->error, load->error_size, "Qwen deferred weight registry overflow");
        h3_gpu_tensor_free(tensor);
        return NULL;
    }
    load->deferred[load->deferred_count++] = tensor;
    return tensor;
}

static void retire_deferred(load_context *load) {
    for (size_t index = 0; index < load->deferred_count; index++)
        h3_gpu_tensor_free(load->deferred[index]);
    load->deferred_count = 0;
}

static h3_gpu_tensor *allocate_bf16(load_context *load, size_t elements);

typedef struct {
    int descriptor;
    const h3_st_tensor *source;
    const float *scales;
    h3_gpu_tensor *destination;
    size_t columns, tile_rows;
    size_t first_row, end_row;
    int ok;
    char error[512];
} text_int8_job;

static int text_int8_read_exact(int descriptor, void *destination,
                                size_t bytes, uint64_t offset) {
    unsigned char *cursor = destination;
    size_t completed = 0;
    while (completed < bytes) {
        size_t remaining = bytes - completed;
        size_t request = remaining > (size_t)SSIZE_MAX ?
            (size_t)SSIZE_MAX : remaining;
        ssize_t count = pread(descriptor, cursor + completed, request,
                              (off_t)(offset + completed));
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) {
            if (count == 0) errno = 0;
            return 0;
        }
        completed += (size_t)count;
    }
    return 1;
}

static int text_int8_workers(void) {
    const char *value = getenv("H3_QWEN_INT8_THREADS");
    if (!value || !*value) return TEXT_INT8_MAX_WORKERS;
    char *tail = NULL;
    long parsed = strtol(value, &tail, 10);
    if (!tail || *tail || parsed < 1) parsed = 1;
    if (parsed > TEXT_INT8_MAX_WORKERS) parsed = TEXT_INT8_MAX_WORKERS;
    return (int)parsed;
}

static void text_int8_job_run(void *opaque) {
    text_int8_job *job = opaque;
    if (!job || job->end_row <= job->first_row) {
        if (job) job->ok = 1;
        return;
    }
    if (job->tile_rows > SIZE_MAX / job->columns) {
        fail(job->error, sizeof(job->error), "INT8 tile size overflow");
        return;
    }
    size_t elements = job->tile_rows * job->columns;
    if (elements > SIZE_MAX / sizeof(uint16_t)) {
        fail(job->error, sizeof(job->error), "INT8 output tile overflow");
        return;
    }
    int8_t *input = malloc(elements);
    uint16_t *output = malloc(elements * sizeof(*output));
    if (!input || !output) {
        free(input);
        free(output);
        fail(job->error, sizeof(job->error),
             "out of memory allocating INT8 dequantization tile");
        return;
    }
    for (size_t row = job->first_row; row < job->end_row;
         row += job->tile_rows) {
        size_t count = job->end_row - row;
        if (count > job->tile_rows) count = job->tile_rows;
        size_t input_bytes = count * job->columns;
        uint64_t offset = job->source->file_offset +
            (uint64_t)row * (uint64_t)job->columns;
        if (!text_int8_read_exact(job->descriptor, input, input_bytes,
                                  offset)) {
            fail(job->error, sizeof(job->error),
                 "cannot read INT8 rows %zu..%zu from %s: %s",
                 row, row + count, job->source->name,
                 errno ? strerror(errno) : "unexpected end of file");
            goto failed;
        }
        for (size_t local = 0; local < count; local++) {
            size_t source_row = row + local;
            float scaled = job->scales[source_row];
            const int8_t *input_row = input + local * job->columns;
            uint16_t *output_row = output + local * job->columns;
            for (size_t column = 0; column < job->columns;
                 column += TEXT_INT8_GROUP) {
                text_int8_group_to_bf16(
                    input_row + column, output_row + column, scaled);
            }
        }
        if (!h3_gpu_tensor_write_bf16_range(
                job->destination, row * job->columns, output,
                count * job->columns)) {
            fail(job->error, sizeof(job->error),
                 "cannot write INT8 rows %zu..%zu into BF16 buffer",
                 row, row + count);
            goto failed;
        }
    }
    job->ok = 1;
failed:
    free(input);
    free(output);
}

static void *text_int8_job_main(void *opaque) {
    text_int8_job_run(opaque);
    return NULL;
}

static int text_int8_dequantize(const h3_weight_store *store,
                                const char *name, uint64_t rows_u64,
                                uint64_t columns_u64,
                                const float *scales,
                                h3_gpu_tensor *destination,
                                char *error, size_t error_size) {
    if (!store || !name || !scales || !destination) {
        fail(error, error_size, "invalid INT8 text weight request");
        return 0;
    }
    const h3_st_header *header = NULL;
    const h3_st_tensor *source = h3_weight_find(store, name, &header);
    if (!source || !header) {
        fail(error, error_size, "required weight is absent: %s", name);
        return 0;
    }
    if (source->dtype != H3_DTYPE_I8 || source->ndim != 2 ||
        source->shape[0] != rows_u64 || source->shape[1] != columns_u64) {
        fail(error, error_size,
             "INT8 weight %s has dtype/rank/shape %s/%d/[%llu,%llu], "
             "expected I8/2/[%llu,%llu]",
             name, h3_dtype_name(source->dtype), source->ndim,
             (unsigned long long)source->shape[0],
             (unsigned long long)source->shape[1],
             (unsigned long long)rows_u64,
             (unsigned long long)columns_u64);
        return 0;
    }
    if (!rows_u64 || !columns_u64 ||
        rows_u64 > SIZE_MAX || columns_u64 > SIZE_MAX ||
        columns_u64 % TEXT_INT8_GROUP != 0 ||
        source->data_end < source->data_begin ||
        rows_u64 > UINT64_MAX / columns_u64) {
        fail(error, error_size,
             "unsupported INT8 ConvRot weight shape for %s", name);
        return 0;
    }
    uint64_t expected_bytes = rows_u64 * columns_u64;
    if (source->data_end - source->data_begin != expected_bytes) {
        fail(error, error_size, "INT8 weight %s payload size mismatch", name);
        return 0;
    }
    if (h3_gpu_tensor_dtype(destination) != H3_GPU_BF16 ||
        h3_gpu_tensor_elements(destination) != (size_t)expected_bytes) {
        fail(error, error_size,
             "INT8 weight %s destination is not the expected BF16 matrix",
             name);
        return 0;
    }
    if (source->file_offset > (uint64_t)INT64_MAX ||
        expected_bytes > (uint64_t)INT64_MAX - source->file_offset) {
        fail(error, error_size, "INT8 weight %s file range overflows", name);
        return 0;
    }

    size_t rows = (size_t)rows_u64;
    size_t columns = (size_t)columns_u64;
    size_t tile_rows = (256u * 1024u) / columns;
    if (!tile_rows) tile_rows = 1;
    if (tile_rows > TEXT_INT8_MAX_TILE_ROWS)
        tile_rows = TEXT_INT8_MAX_TILE_ROWS;
    size_t tiles = rows / tile_rows + (rows % tile_rows != 0);
    int worker_limit = text_int8_workers();
    size_t workers = tiles < (size_t)worker_limit ?
        tiles : (size_t)worker_limit;
    if (!workers) workers = 1;

    int descriptor = open(header->path, O_RDONLY | O_CLOEXEC);
    if (descriptor < 0) {
        fail(error, error_size, "cannot open %s: %s",
             header->path, strerror(errno));
        return 0;
    }
#ifdef F_NOCACHE
    (void)fcntl(descriptor, F_NOCACHE, 1);
#endif
    text_int8_job jobs[TEXT_INT8_MAX_WORKERS];
    memset(jobs, 0, sizeof(jobs));
    for (size_t worker = 0; worker < workers; worker++) {
        size_t first_tile = tiles * worker / workers;
        size_t end_tile = tiles * (worker + 1) / workers;
        jobs[worker].descriptor = descriptor;
        jobs[worker].source = source;
        jobs[worker].scales = scales;
        jobs[worker].destination = destination;
        jobs[worker].columns = columns;
        jobs[worker].tile_rows = tile_rows;
        jobs[worker].first_row = first_tile * tile_rows;
        jobs[worker].end_row = end_tile * tile_rows;
        if (jobs[worker].end_row > rows)
            jobs[worker].end_row = rows;
    }
    pthread_t threads[TEXT_INT8_MAX_WORKERS];
    int started[TEXT_INT8_MAX_WORKERS] = {0};
    for (size_t worker = 1; worker < workers; worker++) {
        if (pthread_create(&threads[worker], NULL,
                           text_int8_job_main, &jobs[worker]) == 0) {
            started[worker] = 1;
        } else {
            text_int8_job_run(&jobs[worker]);
        }
    }
    text_int8_job_run(&jobs[0]);
    for (size_t worker = 1; worker < workers; worker++) {
        if (started[worker])
            pthread_join(threads[worker], NULL);
    }
    close(descriptor);
    for (size_t worker = 0; worker < workers; worker++) {
        if (!jobs[worker].ok) {
            fail(error, error_size, "Qwen INT8 weight %s failed: %s",
                 name, jobs[worker].error[0] ? jobs[worker].error :
                                               "unknown error");
            return 0;
        }
    }
    return 1;
}

static int read_weight_i8_convrot(const h3_weight_store *store,
                                  const char *name, uint64_t rows,
                                  uint64_t columns,
                                  h3_gpu_tensor *destination,
                                  char *error, size_t error_size) {
    const h3_st_header *main_header = NULL;
    const h3_st_tensor *main_tensor =
        h3_weight_find(store, name, &main_header);
    if (!main_tensor || !main_header) {
        fail(error, error_size, "required weight is absent: %s", name);
        return 0;
    }
    size_t name_length = strlen(name);
    if (name_length <= strlen(".weight") ||
        strcmp(name + name_length - strlen(".weight"), ".weight")) {
        fail(error, error_size, "INT8 weight name has no .weight suffix: %s",
             name);
        return 0;
    }
    char scale_name[256];
    char quant_name[256];
    int scale_length = snprintf(scale_name, sizeof(scale_name),
                                "%s_scale", name);
    size_t stem_length = name_length - strlen(".weight");
    int quant_length = snprintf(quant_name, sizeof(quant_name), "%.*s%s",
                                (int)stem_length, name, ".comfy_quant");
    if (scale_length < 0 || (size_t)scale_length >= sizeof(scale_name) ||
        quant_length < 0 || (size_t)quant_length >= sizeof(quant_name)) {
        fail(error, error_size, "INT8 weight auxiliary name is too long: %s",
             name);
        return 0;
    }

    const h3_st_header *scale_header = NULL;
    const h3_st_tensor *scale_tensor =
        h3_weight_find(store, scale_name, &scale_header);
    if (!scale_tensor || !scale_header || scale_tensor->dtype != H3_DTYPE_F32 ||
        scale_tensor->ndim != 2 || scale_tensor->shape[0] != rows ||
        scale_tensor->shape[1] != 1 || rows > SIZE_MAX / sizeof(float) ||
        scale_tensor->data_end < scale_tensor->data_begin ||
        scale_tensor->data_end - scale_tensor->data_begin !=
            rows * sizeof(float)) {
        fail(error, error_size,
             "INT8 weight %s scale must be F32 [rows,1], expected %s",
             name, scale_name);
        return 0;
    }

    const h3_st_header *quant_header = NULL;
    const h3_st_tensor *quant_tensor =
        h3_weight_find(store, quant_name, &quant_header);
    if (!quant_tensor || !quant_header || quant_tensor->dtype != H3_DTYPE_U8 ||
        quant_tensor->ndim != 1 || quant_tensor->shape[0] !=
            TEXT_INT8_QUANT_BYTES ||
        quant_tensor->data_end < quant_tensor->data_begin ||
        quant_tensor->data_end - quant_tensor->data_begin !=
            TEXT_INT8_QUANT_BYTES) {
        fail(error, error_size,
             "INT8 weight %s needs 72-byte U8 ConvRot config %s",
             name, quant_name);
        return 0;
    }
    unsigned char config[TEXT_INT8_QUANT_BYTES];
    if (!h3_st_read_data(quant_header, quant_tensor, config,
                         sizeof(config), error, error_size)) {
        return 0;
    }
    if (memcmp(config, TEXT_INT8_QUANT_CONFIG,
               TEXT_INT8_QUANT_BYTES) != 0) {
        fail(error, error_size,
             "INT8 weight %s has unsupported comfy_quant config "
             "(expected int8_tensorwise ConvRot group 256)",
             name);
        return 0;
    }

    size_t rows_size = (size_t)rows;
    size_t scale_bytes = rows_size * sizeof(float);
    float *scales = malloc(scale_bytes);
    if (!scales) {
        fail(error, error_size,
             "out of memory reading INT8 row scales for %s", name);
        return 0;
    }
    if (!h3_st_read_data(scale_header, scale_tensor, scales, scale_bytes,
                         error, error_size)) {
        free(scales);
        return 0;
    }
    for (size_t row = 0; row < rows_size; row++) {
        if (!isfinite(scales[row]) || !(scales[row] > 0.0f) ||
            scales[row] > FLT_MAX / 4096.0f) {
            fail(error, error_size,
                 "INT8 weight %s has invalid row scale at row %zu",
                 name, row);
            free(scales);
            return 0;
        }
    }
    int ok = text_int8_dequantize(store, name, rows, columns, scales,
                                  destination, error, error_size);
    free(scales);
    return ok;
}

static h3_gpu_tensor *load_1d(load_context *load, const char *name,
                              uint64_t width) {
    uint64_t shape[] = {width};
    return defer(load, h3_weight_load_bf16(load->store, load->gpu, name, 1,
                                            shape, load->error,
                                            load->error_size));
}

static h3_gpu_tensor *load_2d(load_context *load, const char *name,
                              uint64_t rows, uint64_t columns) {
    const h3_st_tensor *probe = h3_weight_find(load->store, name, NULL);
    if (probe && probe->dtype == H3_DTYPE_I8) {
        if (!rows || !columns || rows > SIZE_MAX || columns > SIZE_MAX ||
            rows > SIZE_MAX / columns) {
            fail(load->error, load->error_size,
                 "Qwen INT8 weight shape overflows: %s", name);
            return NULL;
        }
        h3_gpu_tensor *tensor = allocate_bf16(
            load, (size_t)rows * (size_t)columns);
        if (!tensor) return NULL;
        if (!read_weight_i8_convrot(load->store, name, rows, columns,
                                    tensor, load->error,
                                    load->error_size)) return NULL;
        return tensor;
    }
    uint64_t shape[] = {rows, columns};
    return defer(load, h3_weight_load_bf16(load->store, load->gpu, name, 2,
                                            shape, load->error,
                                            load->error_size));
}

static int text_prefetch_threads(void) {
    const char *value = getenv("H3_QWEN_PREFETCH");
    if (!value || !*value) return 8;
    if (!strcmp(value, "0")) return 0;
    char *tail = NULL;
    long threads = strtol(value, &tail, 10);
    if (!tail || *tail || threads < 1) threads = 1;
    if (threads > 8) threads = 8;
    return (int)threads;
}

static int text_prefetch_depth(const h3_gpu *gpu) {
    const char *value = getenv("H3_QWEN_PREFETCH_DEPTH");
    if (!value || !*value) return h3_gpu_is_m5(gpu) ? 2 : 1;
    char *tail = NULL;
    long depth = strtol(value, &tail, 10);
    if (!tail || *tail || depth < 1) depth = 1;
    if (depth > 2) depth = 2;
    return (int)depth;
}

static int layer_weights_load(load_context *load, int layer,
                              text_layer_weights *weights) {
    char prefix[96];
    int length = snprintf(prefix, sizeof(prefix),
                          "model.language_model.layers.%d.", layer);
    if (length < 0 || (size_t)length >= sizeof(prefix)) {
        fail(load->error, load->error_size, "cannot format Qwen layer name");
        return 0;
    }
#define LOAD_1D(field, suffix, width) do {                                      \
    char name[192];                                                             \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                     \
    weights->field = load_1d(load, name, width);                                \
    if (!weights->field) return 0;                                              \
} while (0)
#define LOAD_2D(field, suffix, rows, columns) do {                              \
    char name[192];                                                             \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                     \
    weights->field = load_2d(load, name, rows, columns);                        \
    if (!weights->field) return 0;                                              \
} while (0)
    LOAD_1D(input_norm, "input_layernorm.weight", TEXT_HIDDEN);
    LOAD_2D(query, "self_attn.q_proj.weight", TEXT_QUERY_DIM, TEXT_HIDDEN);
    LOAD_2D(key, "self_attn.k_proj.weight", TEXT_KV_DIM, TEXT_HIDDEN);
    LOAD_2D(value, "self_attn.v_proj.weight", TEXT_KV_DIM, TEXT_HIDDEN);
    LOAD_1D(query_norm, "self_attn.q_norm.weight", TEXT_HEAD_DIM);
    LOAD_1D(key_norm, "self_attn.k_norm.weight", TEXT_HEAD_DIM);
    LOAD_2D(attention_output, "self_attn.o_proj.weight", TEXT_HIDDEN,
            TEXT_QUERY_DIM);
    LOAD_1D(post_norm, "post_attention_layernorm.weight", TEXT_HIDDEN);
    LOAD_2D(gate, "mlp.gate_proj.weight", TEXT_INTERMEDIATE, TEXT_HIDDEN);
    LOAD_2D(up, "mlp.up_proj.weight", TEXT_INTERMEDIATE, TEXT_HIDDEN);
    LOAD_2D(down, "mlp.down_proj.weight", TEXT_HIDDEN, TEXT_INTERMEDIATE);
#undef LOAD_1D
#undef LOAD_2D
    return 1;
}

static h3_gpu_tensor *allocate_bf16(load_context *load, size_t elements) {
    h3_gpu_tensor *tensor = defer(
        load, h3_gpu_tensor_new_bf16(load->gpu, elements));
    if (!tensor) {
        fail(load->error, load->error_size,
             "cannot allocate prefetched Qwen weight: %s",
             h3_gpu_error(load->gpu));
    }
    return tensor;
}

static int layer_weights_allocate(load_context *load,
                                  text_layer_weights *weights) {
#define ALLOCATE(field, elements) do {                                         \
    weights->field = allocate_bf16(load, (elements));                          \
    if (!weights->field) return 0;                                              \
} while (0)
    ALLOCATE(input_norm, TEXT_HIDDEN);
    ALLOCATE(query, (size_t)TEXT_QUERY_DIM * TEXT_HIDDEN);
    ALLOCATE(key, (size_t)TEXT_KV_DIM * TEXT_HIDDEN);
    ALLOCATE(value, (size_t)TEXT_KV_DIM * TEXT_HIDDEN);
    ALLOCATE(query_norm, TEXT_HEAD_DIM);
    ALLOCATE(key_norm, TEXT_HEAD_DIM);
    ALLOCATE(attention_output, (size_t)TEXT_HIDDEN * TEXT_QUERY_DIM);
    ALLOCATE(post_norm, TEXT_HIDDEN);
    ALLOCATE(gate, (size_t)TEXT_INTERMEDIATE * TEXT_HIDDEN);
    ALLOCATE(up, (size_t)TEXT_INTERMEDIATE * TEXT_HIDDEN);
    ALLOCATE(down, (size_t)TEXT_HIDDEN * TEXT_INTERMEDIATE);
#undef ALLOCATE
    return 1;
}

static int read_weight_bf16(const h3_weight_store *store, const char *name,
                            int ndim, const uint64_t *shape,
                            h3_gpu_tensor *destination,
                            char *error, size_t error_size) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(store, name, &header);
    if (!tensor) {
        fail(error, error_size, "required weight is absent: %s", name);
        return 0;
    }
    if (tensor->dtype != H3_DTYPE_BF16 || tensor->ndim != ndim) {
        fail(error, error_size,
             "weight %s has dtype/rank %s/%d, expected BF16/%d", name,
             h3_dtype_name(tensor->dtype), tensor->ndim, ndim);
        return 0;
    }
    uint64_t elements = 1;
    for (int dimension = 0; dimension < ndim; dimension++) {
        if (tensor->shape[dimension] != shape[dimension]) {
            fail(error, error_size,
                 "weight %s shape mismatch at dimension %d", name,
                 dimension);
            return 0;
        }
        if (shape[dimension] && elements > UINT64_MAX / shape[dimension]) {
            fail(error, error_size, "weight %s shape overflows", name);
            return 0;
        }
        elements *= shape[dimension];
    }
    if (elements > SIZE_MAX ||
        !h3_gpu_tensor_read_file_bf16(destination, header->path,
                                      tensor->file_offset, (size_t)elements,
                                      error, error_size)) {
        if (error && error_size && !error[0])
            fail(error, error_size, "cannot prefetch %s", name);
        return 0;
    }
    return 1;
}

static int read_weight_2d_into(const h3_weight_store *store, const char *name,
                               uint64_t rows, uint64_t columns,
                               h3_gpu_tensor *destination,
                               char *error, size_t error_size) {
    const h3_st_tensor *tensor = h3_weight_find(store, name, NULL);
    if (tensor && tensor->dtype == H3_DTYPE_I8)
        return read_weight_i8_convrot(store, name, rows, columns,
                                      destination, error, error_size);
    uint64_t shape[] = {rows, columns};
    return read_weight_bf16(store, name, 2, shape, destination,
                            error, error_size);
}

static int layer_weights_read_lane(const h3_weight_store *store, int layer,
                                   text_layer_weights *weights,
                                   int lane, int lanes,
                                   char *error, size_t error_size) {
    char prefix[96];
    int length = snprintf(prefix, sizeof(prefix),
                          "model.language_model.layers.%d.", layer);
    if (length < 0 || (size_t)length >= sizeof(prefix)) {
        fail(error, error_size, "cannot format Qwen layer name");
        return 0;
    }
#define READ_1D(field, suffix, width) do {                                     \
    int selected = item++ % lanes == lane;                                     \
    char name[192];                                                             \
    uint64_t shape[] = {width};                                                 \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    if (selected && !read_weight_bf16(                                         \
                          store, name, 1, shape, weights->field,               \
                          error, error_size)) return 0;                         \
} while (0)
#define READ_2D(field, suffix, rows, columns) do {                             \
    int selected = item++ % lanes == lane;                                     \
    char name[192];                                                             \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    if (selected && !read_weight_2d_into(                                       \
                          store, name, rows, columns, weights->field,           \
                          error, error_size)) return 0;                         \
} while (0)
    int item = 0;
    READ_1D(input_norm, "input_layernorm.weight", TEXT_HIDDEN);
    READ_2D(query, "self_attn.q_proj.weight", TEXT_QUERY_DIM, TEXT_HIDDEN);
    READ_2D(key, "self_attn.k_proj.weight", TEXT_KV_DIM, TEXT_HIDDEN);
    READ_2D(value, "self_attn.v_proj.weight", TEXT_KV_DIM, TEXT_HIDDEN);
    READ_1D(query_norm, "self_attn.q_norm.weight", TEXT_HEAD_DIM);
    READ_1D(key_norm, "self_attn.k_norm.weight", TEXT_HEAD_DIM);
    READ_2D(attention_output, "self_attn.o_proj.weight", TEXT_HIDDEN,
            TEXT_QUERY_DIM);
    READ_1D(post_norm, "post_attention_layernorm.weight", TEXT_HIDDEN);
    READ_2D(gate, "mlp.gate_proj.weight", TEXT_INTERMEDIATE, TEXT_HIDDEN);
    READ_2D(up, "mlp.up_proj.weight", TEXT_INTERMEDIATE, TEXT_HIDDEN);
    READ_2D(down, "mlp.down_proj.weight", TEXT_HIDDEN, TEXT_INTERMEDIATE);
#undef READ_1D
#undef READ_2D
    return 1;
}

static void *layer_prefetch_main(void *opaque) {
    text_layer_prefetch *prefetch = opaque;
    prefetch->ok = layer_weights_read_lane(
        prefetch->store, prefetch->layer, prefetch->weights,
        prefetch->lane, prefetch->lanes,
        prefetch->error, sizeof(prefetch->error));
    return NULL;
}

static void prefetch_slot_retire(text_prefetch_slot *slot) {
    if (!slot || !slot->occupied) return;
    if (slot->active) {
        for (int lane = 0; lane < slot->lanes; lane++) {
            if (slot->started[lane])
                pthread_join(slot->threads[lane], NULL);
        }
    }
    retire_deferred(&slot->load);
    memset(slot, 0, sizeof(*slot));
}

static int prefetch_slot_start(text_prefetch_slot *slot,
                               const h3_weight_store *store, h3_gpu *gpu,
                               int layer, int lanes,
                               char *error, size_t error_size) {
    if (!slot || slot->occupied || lanes < 1 || lanes > 8) return 0;
    memset(slot, 0, sizeof(*slot));
    slot->occupied = 1;
    slot->active = 1;
    slot->layer = layer;
    slot->lanes = lanes;
    slot->load.store = store;
    slot->load.gpu = gpu;
    slot->load.error = error;
    slot->load.error_size = error_size;
    if (!layer_weights_allocate(&slot->load, &slot->weights)) {
        prefetch_slot_retire(slot);
        return 0;
    }
    for (int lane = 0; lane < lanes; lane++) {
        text_layer_prefetch *prefetch = &slot->prefetch[lane];
        prefetch->store = store;
        prefetch->layer = layer;
        prefetch->weights = &slot->weights;
        prefetch->lane = lane;
        prefetch->lanes = lanes;
        if (pthread_create(&slot->threads[lane], NULL,
                           layer_prefetch_main, prefetch) == 0) {
            slot->started[lane] = 1;
        } else {
            prefetch->ok = layer_weights_read_lane(
                store, layer, &slot->weights, lane, lanes,
                prefetch->error, sizeof(prefetch->error));
        }
    }
    return 1;
}

static int prefetch_slot_take(text_prefetch_slot *slot,
                              load_context *load,
                              text_layer_weights *weights,
                              char *error, size_t error_size) {
    if (!slot || !slot->occupied || !load || !weights) return 0;
    if (slot->active) {
        for (int lane = 0; lane < slot->lanes; lane++) {
            if (slot->started[lane])
                pthread_join(slot->threads[lane], NULL);
        }
        slot->active = 0;
    }
    for (int lane = 0; lane < slot->lanes; lane++) {
        if (!slot->prefetch[lane].ok) {
            fail(error, error_size,
                 "Qwen layer %d prefetch lane %d failed: %s",
                 slot->layer, lane,
                 slot->prefetch[lane].error[0] ?
                     slot->prefetch[lane].error : "unknown error");
            prefetch_slot_retire(slot);
            return 0;
        }
    }
    *load = slot->load;
    *weights = slot->weights;
    slot->load.deferred_count = 0;
    memset(slot, 0, sizeof(*slot));
    return 1;
}

static void prefetch_slots_retire(text_prefetch_slot *slots, int count) {
    for (int index = 0; index < count; index++)
        prefetch_slot_retire(&slots[index]);
}

static int gpu_operation(h3_gpu *gpu, int ok, char *error, size_t error_size,
                         const char *operation, int layer) {
    if (ok) return 1;
    if (layer >= 0) {
        fail(error, error_size, "Qwen layer %d %s failed: %s", layer,
             operation, h3_gpu_error(gpu));
    } else {
        fail(error, error_size, "Qwen %s failed: %s", operation,
             h3_gpu_error(gpu));
    }
    return 0;
}

static int encode_layer(h3_gpu *gpu, const text_layer_weights *weight,
                        uint32_t tokens, h3_gpu_tensor *hidden,
                        h3_gpu_tensor *norm, h3_gpu_tensor *query,
                        h3_gpu_tensor *key, h3_gpu_tensor *value,
                        h3_gpu_tensor *attention_heads,
                        h3_gpu_tensor *attention_output,
                        h3_gpu_tensor *gate, h3_gpu_tensor *up,
                        h3_gpu_tensor *mlp_output,
                        h3_gpu_tensor *rope_cos, h3_gpu_tensor *rope_sin,
                        int layer, char *error, size_t error_size) {
#define OP(call, label) do {                                                    \
    if (!gpu_operation(gpu, (call), error, error_size, label, layer)) return 0; \
} while (0)
    OP(h3_gpu_rms_norm_bf16(gpu, norm, hidden, weight->input_norm,
                             tokens, TEXT_HIDDEN, TEXT_RMS_EPSILON),
       "input RMSNorm");
    OP(h3_gpu_linear_bf16(gpu, query, norm, weight->query, NULL, tokens,
                           TEXT_HIDDEN, TEXT_QUERY_DIM), "query projection");
    OP(h3_gpu_linear_bf16(gpu, key, norm, weight->key, NULL, tokens,
                           TEXT_HIDDEN, TEXT_KV_DIM), "key projection");
    OP(h3_gpu_linear_bf16(gpu, value, norm, weight->value, NULL, tokens,
                           TEXT_HIDDEN, TEXT_KV_DIM), "value projection");
    OP(h3_gpu_head_rms_norm_bf16(gpu, query, weight->query_norm, tokens,
                                  TEXT_QUERY_HEADS, TEXT_HEAD_DIM,
                                  TEXT_RMS_EPSILON), "query RMSNorm");
    OP(h3_gpu_head_rms_norm_bf16(gpu, key, weight->key_norm, tokens,
                                  TEXT_KV_HEADS, TEXT_HEAD_DIM,
                                  TEXT_RMS_EPSILON), "key RMSNorm");
    OP(h3_gpu_rope_text_bf16(gpu, query, key, rope_cos, rope_sin, tokens,
                              TEXT_QUERY_HEADS, TEXT_KV_HEADS, TEXT_HEAD_DIM),
       "RoPE");
    OP(h3_gpu_gqa_causal_bf16(gpu, attention_heads, query, key, value, tokens,
                               TEXT_QUERY_HEADS, TEXT_KV_HEADS, TEXT_HEAD_DIM,
                               1.0f / sqrtf((float)TEXT_HEAD_DIM)),
       "causal GQA");
    OP(h3_gpu_linear_bf16(gpu, attention_output, attention_heads,
                           weight->attention_output, NULL, tokens,
                           TEXT_QUERY_DIM, TEXT_HIDDEN),
       "attention output projection");
    OP(h3_gpu_add_bf16(gpu, hidden, hidden, attention_output,
                        tokens * TEXT_HIDDEN), "attention residual");
    OP(h3_gpu_rms_norm_bf16(gpu, norm, hidden, weight->post_norm, tokens,
                             TEXT_HIDDEN, TEXT_RMS_EPSILON),
       "post-attention RMSNorm");
    OP(h3_gpu_linear_bf16(gpu, gate, norm, weight->gate, NULL, tokens,
                           TEXT_HIDDEN, TEXT_INTERMEDIATE), "MLP gate");
    OP(h3_gpu_linear_bf16(gpu, up, norm, weight->up, NULL, tokens,
                           TEXT_HIDDEN, TEXT_INTERMEDIATE), "MLP up");
    OP(h3_gpu_silu_mul_bf16(gpu, gate, gate, up,
                             tokens * TEXT_INTERMEDIATE), "fused SwiGLU");
    OP(h3_gpu_linear_bf16(gpu, mlp_output, gate, weight->down, NULL, tokens,
                           TEXT_INTERMEDIATE, TEXT_HIDDEN), "MLP down");
    OP(h3_gpu_add_bf16(gpu, hidden, hidden, mlp_output,
                        tokens * TEXT_HIDDEN), "MLP residual");
#undef OP
    return 1;
}

void h3_text_embedding_free(h3_text_embedding *embedding) {
    if (!embedding) return;
    free(embedding->values);
    free(embedding->tags);
    memset(embedding, 0, sizeof(*embedding));
}

static int text_encode_bf16_impl(
                        const char *weight_directory,
                        const char *shader_source_path,
                        const uint32_t *token_ids, size_t token_count,
                        const h3_text_vision_span *spans, size_t span_count,
                        const uint32_t *position_ids, const uint8_t *tags,
                        int layer_count,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size) {
    if (output) memset(output, 0, sizeof(*output));
    if (!weight_directory || !shader_source_path || !token_ids || !token_count ||
        !output || token_count > UINT32_MAX ||
        layer_count < 1 || layer_count > TEXT_LAYERS ||
        token_count > UINT32_MAX / TEXT_HIDDEN ||
        token_count > UINT32_MAX / TEXT_INTERMEDIATE) {
        fail(error, error_size, "invalid Qwen text encoder arguments");
        return 0;
    }
    for (size_t index = 0; index < token_count; index++) {
        if (token_ids[index] >= TEXT_VOCAB) {
            fail(error, error_size, "Qwen token ID %u is outside the vocabulary",
                 token_ids[index]);
            return 0;
        }
        if (tags && tags[index] > 2) {
            fail(error, error_size, "Qwen presentation tag is invalid");
            return 0;
        }
    }
    size_t span_cursor = 0;
    for (size_t index = 0; index < span_count; index++) {
        const h3_text_vision_span *span = &spans[index];
        if (!span->tokens || span->start < span_cursor ||
            span->start > token_count || span->tokens > token_count - span->start ||
            !span->embeddings || !span->deepstack[0] || !span->deepstack[1] ||
            !span->deepstack[2]) {
            fail(error, error_size, "invalid Qwen vision presentation span");
            return 0;
        }
        span_cursor = span->start + span->tokens;
    }

    h3_weight_store *store = h3_weight_store_open(weight_directory, error,
                                                   error_size);
    if (!store) return 0;
    h3_gpu *gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (!gpu) {
        h3_weight_store_free(store);
        return 0;
    }
    h3_gpu_profile_set_label(gpu, "Qwen text encoder");
    load_context load = {store, gpu, {NULL}, 0, error, error_size};
    uint32_t tokens = (uint32_t)token_count;
    size_t hidden_count = token_count * TEXT_HIDDEN;
    size_t query_count = token_count * TEXT_QUERY_DIM;
    size_t kv_count = token_count * TEXT_KV_DIM;
    size_t intermediate_count = token_count * TEXT_INTERMEDIATE;

    float *cosines = malloc(token_count * TEXT_ROPE_HALF * sizeof(*cosines));
    float *sines = malloc(token_count * TEXT_ROPE_HALF * sizeof(*sines));
    if (!cosines || !sines) {
        fail(error, error_size, "out of memory allocating Qwen RoPE tables");
        free(cosines);
        free(sines);
        h3_gpu_free(gpu);
        h3_weight_store_free(store);
        return 0;
    }
    float inverse_frequency[TEXT_ROPE_HALF];
    for (size_t index = 0; index < TEXT_ROPE_HALF; index++) {
        inverse_frequency[index] = 1.0f /
            powf(TEXT_ROPE_THETA,
                 (float)(index * 2) / (float)TEXT_HEAD_DIM);
    }
    for (size_t position = 0; position < token_count; position++) {
        for (size_t index = 0; index < TEXT_ROPE_HALF; index++) {
            size_t axis = 0;
            if (position_ids && index < 60 && index % 3 == 1) axis = 1;
            else if (position_ids && index < 60 && index % 3 == 2) axis = 2;
            float coordinate = position_ids ?
                (float)position_ids[axis * token_count + position] :
                (float)position;
            float angle = coordinate * inverse_frequency[index];
            float cosine = cosf(angle);
            float sine = sinf(angle);
            /* The explicit Qwen mRoPE path casts its tables to the BF16
             * embedding dtype. Keep F32 storage for the fused Metal kernel,
             * but pin the values to that same operation boundary. */
            cosines[position * TEXT_ROPE_HALF + index] =
                position_ids ? round_bf16(cosine) : cosine;
            sines[position * TEXT_ROPE_HALF + index] =
                position_ids ? round_bf16(sine) : sine;
        }
    }

    h3_gpu_tensor *ids = h3_gpu_tensor_from_u32(gpu, token_ids, token_count);
    h3_gpu_tensor *rope_cos = h3_gpu_tensor_from_f32(
        gpu, cosines, token_count * TEXT_ROPE_HALF);
    h3_gpu_tensor *rope_sin = h3_gpu_tensor_from_f32(
        gpu, sines, token_count * TEXT_ROPE_HALF);
    free(cosines);
    free(sines);
    h3_gpu_tensor *hidden = h3_gpu_tensor_new_bf16(gpu, hidden_count);
    h3_gpu_tensor *norm = h3_gpu_tensor_new_bf16(gpu, hidden_count);
    h3_gpu_tensor *query = h3_gpu_tensor_new_bf16(gpu, query_count);
    h3_gpu_tensor *key = h3_gpu_tensor_new_bf16(gpu, kv_count);
    h3_gpu_tensor *value = h3_gpu_tensor_new_bf16(gpu, kv_count);
    h3_gpu_tensor *attention_heads = h3_gpu_tensor_new_bf16(gpu, query_count);
    h3_gpu_tensor *attention_output = h3_gpu_tensor_new_bf16(gpu, hidden_count);
    h3_gpu_tensor *gate = h3_gpu_tensor_new_bf16(gpu, intermediate_count);
    h3_gpu_tensor *up = h3_gpu_tensor_new_bf16(gpu, intermediate_count);
    h3_gpu_tensor *mlp_output = h3_gpu_tensor_new_bf16(gpu, hidden_count);
    h3_gpu_tensor *deepstack[3] = {NULL, NULL, NULL};
    if (span_count) {
        uint16_t *values = calloc(hidden_count, sizeof(*values));
        if (!values) {
            fail(error, error_size, "out of memory packing Qwen deepstack rows");
            goto early_cleanup;
        }
        for (size_t layer = 0; layer < 3; layer++) {
            memset(values, 0, hidden_count * sizeof(*values));
            for (size_t index = 0; index < span_count; index++) {
                const h3_text_vision_span *span = &spans[index];
                memcpy(values + span->start * TEXT_HIDDEN,
                       span->deepstack[layer],
                       span->tokens * TEXT_HIDDEN * sizeof(*values));
            }
            deepstack[layer] = h3_gpu_tensor_from_bf16(gpu, values,
                                                        hidden_count);
        }
        free(values);
    }
    h3_gpu_tensor *activations[] = {
        ids, rope_cos, rope_sin, hidden, norm, query, key, value,
        attention_heads, attention_output, gate, up, mlp_output,
        deepstack[0], deepstack[1], deepstack[2]
    };
    int ok = 1;
    for (size_t index = 0; index < sizeof(activations) / sizeof(*activations);
         index++) {
        if (!activations[index] && (index < 13 || span_count)) ok = 0;
    }
    if (!ok) {
        fail(error, error_size, "cannot allocate Qwen activations: %s",
             h3_gpu_error(gpu));
        goto cleanup;
    }

    h3_gpu_tensor *embedding_weight = load_2d(
        &load, "model.language_model.embed_tokens.weight", TEXT_VOCAB,
        TEXT_HIDDEN);
    if (!embedding_weight) goto cleanup;
    if (!gpu_operation(gpu, h3_gpu_begin(gpu), error, error_size,
                       "command stream begin", -1) ||
        !gpu_operation(gpu, h3_gpu_embedding_bf16(
                                 gpu, hidden, embedding_weight, ids, tokens,
                                 TEXT_VOCAB, TEXT_HIDDEN),
                       error, error_size, "embedding lookup", -1) ||
        !gpu_operation(gpu, h3_gpu_submit(gpu), error, error_size,
                       "embedding stream submit", -1)) {
        goto cleanup;
    }
    retire_deferred(&load);
    for (size_t index = 0; index < span_count; index++) {
        const h3_text_vision_span *span = &spans[index];
        if (!h3_gpu_tensor_write_bf16_range(
                hidden, span->start * TEXT_HIDDEN, span->embeddings,
                span->tokens * TEXT_HIDDEN)) {
            fail(error, error_size, "cannot splice Qwen vision embeddings");
            goto cleanup;
        }
    }

    int prefetch_threads = text_prefetch_threads();
    int prefetch_layers = prefetch_threads > 0 && layer_count > 1;
    int prefetch_depth = prefetch_layers ? text_prefetch_depth(gpu) : 0;
    text_prefetch_slot slots[6];
    memset(slots, 0, sizeof(slots));
    text_layer_weights weights;
    memset(&weights, 0, sizeof(weights));
    if (!layer_weights_load(&load, 0, &weights)) goto cleanup;
    int next_prefetch_layer = 1;
    for (int index = 0;
         index < prefetch_depth && next_prefetch_layer < layer_count;
         index++, next_prefetch_layer++) {
        if (!prefetch_slot_start(&slots[index], store, gpu,
                                 next_prefetch_layer, prefetch_threads,
                                 error, error_size)) {
            prefetch_slots_retire(slots, prefetch_depth);
            goto cleanup;
        }
    }
    for (int layer = 0; layer < layer_count; layer++) {
        int layer_ok =
            gpu_operation(gpu, h3_gpu_begin(gpu), error, error_size,
                          "layer stream begin", layer) &&
            encode_layer(gpu, &weights, tokens, hidden, norm, query, key,
                         value, attention_heads, attention_output, gate, up,
                         mlp_output, rope_cos, rope_sin, layer,
                         error, error_size) &&
            (!(layer < 3 && span_count) ||
             gpu_operation(gpu, h3_gpu_add_bf16(
                 gpu, hidden, hidden, deepstack[layer],
                 tokens * TEXT_HIDDEN), error, error_size,
                 "deepstack residual", layer)) &&
            gpu_operation(gpu, h3_gpu_submit(gpu), error, error_size,
                          "layer stream submit", layer);

        retire_deferred(&load);
        if (!layer_ok) {
            prefetch_slots_retire(slots, prefetch_depth);
            goto cleanup;
        }
        if (progress) progress(layer + 1, TEXT_LAYERS, progress_opaque);
        if (layer + 1 >= layer_count) continue;

        memset(&weights, 0, sizeof(weights));
        if (prefetch_layers) {
            text_prefetch_slot *next = NULL;
            for (int index = 0; index < prefetch_depth; index++) {
                if (slots[index].occupied &&
                    slots[index].layer == layer + 1) {
                    next = &slots[index];
                    break;
                }
            }
            if (!next || !prefetch_slot_take(next, &load, &weights,
                                              error, error_size)) {
                if (!next)
                    fail(error, error_size,
                         "Qwen layer %d is absent from the prefetch ring",
                         layer + 1);
                prefetch_slots_retire(slots, prefetch_depth);
                goto cleanup;
            }
            if (next_prefetch_layer < layer_count) {
                if (!prefetch_slot_start(
                        next, store, gpu, next_prefetch_layer,
                        prefetch_threads, error, error_size)) {
                    prefetch_slots_retire(slots, prefetch_depth);
                    goto cleanup;
                }
                next_prefetch_layer++;
            }
        } else if (!layer_weights_load(&load, layer + 1, &weights)) {
            goto cleanup;
        }
    }

    output->values = malloc(hidden_count * sizeof(*output->values));
    if (!output->values) {
        fail(error, error_size, "out of memory reading Qwen output");
        goto cleanup;
    }
    if (!h3_gpu_tensor_read_bf16(hidden, output->values, hidden_count) ||
        !h3_gpu_get_stats(gpu, &output->gpu_stats)) {
        h3_text_embedding_free(output);
        fail(error, error_size, "cannot read completed Qwen output");
        goto cleanup;
    }
    output->tokens = token_count;
    output->width = TEXT_HIDDEN;
    if (tags) {
        output->tags = malloc(token_count * sizeof(*output->tags));
        if (!output->tags) {
            h3_text_embedding_free(output);
            fail(error, error_size, "out of memory reading Qwen tags");
            goto cleanup;
        }
        memcpy(output->tags, tags, token_count * sizeof(*output->tags));
    }
    ok = 1;
    goto finished;

cleanup:
    ok = 0;
finished:
    retire_deferred(&load);
    for (size_t index = 0; index < sizeof(activations) / sizeof(*activations);
         index++) {
        h3_gpu_tensor_free(activations[index]);
    }
    h3_gpu_free(gpu);
    h3_weight_store_free(store);
    return ok;

early_cleanup:
    h3_gpu_tensor_free(ids);
    h3_gpu_tensor_free(rope_cos);
    h3_gpu_tensor_free(rope_sin);
    h3_gpu_tensor_free(hidden);
    h3_gpu_tensor_free(norm);
    h3_gpu_tensor_free(query);
    h3_gpu_tensor_free(key);
    h3_gpu_tensor_free(value);
    h3_gpu_tensor_free(attention_heads);
    h3_gpu_tensor_free(attention_output);
    h3_gpu_tensor_free(gate);
    h3_gpu_tensor_free(up);
    h3_gpu_tensor_free(mlp_output);
    for (size_t index = 0; index < 3; index++)
        h3_gpu_tensor_free(deepstack[index]);
    retire_deferred(&load);
    h3_gpu_free(gpu);
    h3_weight_store_free(store);
    return 0;
}

int h3_text_encode_bf16(const char *weight_directory,
                        const char *shader_source_path,
                        const uint32_t *token_ids, size_t token_count,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size) {
    return text_encode_bf16_impl(
        weight_directory, shader_source_path, token_ids, token_count,
        NULL, 0, NULL, NULL, TEXT_LAYERS, progress, progress_opaque,
        output, error, error_size);
}

int h3_text_encode_multimodal_bf16(
                        const char *weight_directory,
                        const char *shader_source_path,
                        const uint32_t *token_ids, size_t token_count,
                        const h3_text_vision_span *spans, size_t span_count,
                        const uint32_t *position_ids, const uint8_t *tags,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size) {
    if (!spans || !span_count || !position_ids || !tags) {
        if (output) memset(output, 0, sizeof(*output));
        fail(error, error_size, "multimodal Qwen presentation is incomplete");
        return 0;
    }
    return text_encode_bf16_impl(
        weight_directory, shader_source_path, token_ids, token_count,
        spans, span_count, position_ids, tags, TEXT_LAYERS,
        progress, progress_opaque,
        output, error, error_size);
}

int h3_text_encode_multimodal_layers_bf16(
                        const char *weight_directory,
                        const char *shader_source_path,
                        const uint32_t *token_ids, size_t token_count,
                        const h3_text_vision_span *spans, size_t span_count,
                        const uint32_t *position_ids, const uint8_t *tags,
                        int layer_count,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size) {
    if (!spans || !span_count || !position_ids || !tags) {
        if (output) memset(output, 0, sizeof(*output));
        fail(error, error_size, "multimodal Qwen presentation is incomplete");
        return 0;
    }
    return text_encode_bf16_impl(
        weight_directory, shader_source_path, token_ids, token_count,
        spans, span_count, position_ids, tags, layer_count,
        progress, progress_opaque, output, error, error_size);
}

#endif /* H3_TE_CONVROT_TEST */

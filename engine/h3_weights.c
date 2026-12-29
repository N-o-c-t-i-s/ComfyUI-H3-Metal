#include "h3_weights.h"
#include "h3_lora.h"
#include <math.h>
#include <limits.h>

#include <dirent.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct h3_weight_store {
    h3_st_header *headers;
    size_t count;
    char *directory;
    const h3_lora_stack *loras;
    int loaded;
};

enum {
    REFINER_HEADS = 56,
    REFINER_HEAD_DIM = 128,
    REFINER_QKV_ROWS = 3 * REFINER_HEADS * REFINER_HEAD_DIM,
    CONVROT_GROUP = 256,
    WIDEN_MAX_BYTES = 16 * 1024 * 1024
};

static const char convrot_declaration[] =
    "{\"format\": \"int8_tensorwise\", \"convrot\": true, "
    "\"convrot_groupsize\": 256}";

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static int safetensors_name(const char *name) {
    static const char suffix[] = ".safetensors";
    size_t length = strlen(name);
    return length > sizeof(suffix) - 1 &&
           strcmp(name + length - (sizeof(suffix) - 1), suffix) == 0;
}

static int compare_paths(const void *left, const void *right) {
    const char *const *a = left;
    const char *const *b = right;
    return strcmp(*a, *b);
}

static const h3_st_tensor *find_exact(const h3_weight_store *store,
                                      const char *name,
                                      const h3_st_header **header) {
    for (size_t index = 0; store && name && index < store->count; index++) {
        const h3_st_tensor *tensor = h3_st_find(&store->headers[index], name);
        if (tensor) {
            if (header) *header = &store->headers[index];
            return tensor;
        }
    }
    return NULL;
}

static void free_paths(char **paths, size_t count) {
    if (!paths) return;
    for (size_t index = 0; index < count; index++) free(paths[index]);
    free(paths);
}

h3_weight_store *h3_weight_store_open(const char *directory,
                                      char *error, size_t error_size) {
    if (!directory || !*directory) {
        fail(error, error_size, "weight directory is required");
        return NULL;
    }
    DIR *stream = opendir(directory);
    if (!stream) {
        fail(error, error_size, "cannot open weight directory: %s", directory);
        return NULL;
    }
    char **paths = NULL;
    size_t count = 0;
    size_t capacity = 0;
    struct dirent *entry;
    while ((entry = readdir(stream)) != NULL) {
        if (!safetensors_name(entry->d_name)) continue;
        if (count == capacity) {
            size_t next = capacity ? capacity * 2 : 8;
            char **grown = realloc(paths, next * sizeof(*grown));
            if (!grown) {
                fail(error, error_size, "out of memory listing weight shards");
                closedir(stream);
                free_paths(paths, count);
                return NULL;
            }
            paths = grown;
            capacity = next;
        }
        size_t length = strlen(directory) + strlen(entry->d_name) + 2;
        paths[count] = malloc(length);
        if (!paths[count]) {
            fail(error, error_size, "out of memory resolving a weight shard");
            closedir(stream);
            free_paths(paths, count);
            return NULL;
        }
        snprintf(paths[count], length, "%s/%s", directory, entry->d_name);
        count++;
    }
    closedir(stream);
    if (!count) {
        fail(error, error_size, "no safetensors shards in %s", directory);
        free(paths);
        return NULL;
    }
    qsort(paths, count, sizeof(*paths), compare_paths);
    h3_weight_store *store = calloc(1, sizeof(*store));
    if (!store) {
        fail(error, error_size, "out of memory creating weight store");
        free_paths(paths, count);
        return NULL;
    }
    store->headers = calloc(count, sizeof(*store->headers));
    if (!store->headers) {
        fail(error, error_size, "out of memory allocating weight headers");
        free(store);
        free_paths(paths, count);
        return NULL;
    }
    store->count = count;
    for (size_t index = 0; index < count; index++) {
        char detail[384];
        if (!h3_st_read_header(paths[index], &store->headers[index], detail,
                               sizeof(detail))) {
            fail(error, error_size, "%s", detail);
            free_paths(paths, count);
            h3_weight_store_free(store);
            return NULL;
        }
    }
    free_paths(paths, count);
    return store;
}

void h3_weight_store_free(h3_weight_store *store) {
    if (!store) return;
    for (size_t index = 0; index < store->count; index++) {
        h3_st_free_header(&store->headers[index]);
    }
    free(store->directory);
    free(store->headers);
    free(store);
}

size_t h3_weight_store_shards(const h3_weight_store *store) {
    return store ? store->count : 0;
}

const h3_st_tensor *h3_weight_find(const h3_weight_store *store,
                                   const char *name,
                                   const h3_st_header **header) {
    if (header) *header = NULL;
    if (!store || !name) return NULL;
    const h3_st_tensor *tensor = find_exact(store, name, header);
    if (tensor) return tensor;

    char alias[256];
    int written = snprintf(alias, sizeof(alias), "model.diffusion_model.%s",
                           name);
    if (written > 0 && (size_t)written < sizeof(alias)) {
        tensor = find_exact(store, alias, header);
        if (tensor) return tensor;
    }

    static const char language_prefix[] = "model.language_model.";
    if (!strncmp(name, language_prefix, sizeof(language_prefix) - 1)) {
        written = snprintf(alias, sizeof(alias), "model.%s",
                           name + sizeof(language_prefix) - 1);
        if (written > 0 && (size_t)written < sizeof(alias)) {
            tensor = find_exact(store, alias, header);
            if (tensor) return tensor;
        }
    }
    static const char visual_prefix[] = "model.visual.";
    if (!strncmp(name, visual_prefix, sizeof(visual_prefix) - 1)) {
        written = snprintf(alias, sizeof(alias), "visual.%s",
                           name + sizeof(visual_prefix) - 1);
        if (written > 0 && (size_t)written < sizeof(alias)) {
            tensor = find_exact(store, alias, header);
            if (tensor) return tensor;
        }
    }
    return NULL;
}

const char *h3_weight_store_directory(const h3_weight_store *store) {
    if (!store || !store->count) return NULL;
    if (!store->directory) {
        const char *path = store->headers[0].path;
        const char *slash = strrchr(path, '/');
        char *parent = slash ? strndup(path, (size_t)(slash - path)) : strdup(".");
        if (!parent) return NULL;
        char *canonical = realpath(*parent ? parent : "/", NULL);
        free(parent);
        if (!canonical) return NULL;
        ((h3_weight_store *)store)->directory = canonical;
    }
    return store->directory;
}

int h3_weight_store_bind_loras(h3_weight_store *store, const h3_lora_stack *stack,
                              char *error, size_t error_size) {
    if (!store || !stack || store->loaded || store->loras ||
        !h3_weight_store_directory(store) ||
        strcmp(store->directory, h3_lora_stack_base(stack))) {
        fail(error, error_size, "LoRA binding requires the original base component before any payload load");
        return 0;
    }
    store->loras = stack;
    return 1;
}

static float f16_to_f32(uint16_t value) {
    uint32_t sign = (uint32_t)(value & 0x8000u) << 16;
    uint32_t exponent = (value >> 10) & 0x1fu;
    uint32_t fraction = value & 0x03ffu;
    uint32_t bits;
    if (exponent == 0) {
        if (!fraction) {
            bits = sign;
        } else {
            int normal_exponent = 127 - 14;
            while (!(fraction & 0x0400u)) {
                fraction <<= 1;
                normal_exponent--;
            }
            fraction &= 0x03ffu;
            bits = sign | ((uint32_t)normal_exponent << 23) |
                   (fraction << 13);
        }
    } else if (exponent == 0x1fu) {
        bits = sign | 0x7f800000u | (fraction << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (fraction << 13);
    }
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static int widen_to_f32(const h3_st_header *header,
                        const h3_st_tensor *tensor, size_t elements,
                        h3_gpu *gpu, h3_gpu_tensor **output, char *error,
                        size_t error_size) {
    if (elements > WIDEN_MAX_BYTES / 2 || elements > SIZE_MAX / sizeof(float)) {
        fail(error, error_size,
             "refusing to widen large %s tensor %s (%zu elements)",
             h3_dtype_name(tensor->dtype), tensor->name, elements);
        return 0;
    }
    size_t raw_bytes = elements * 2;
    uint8_t *raw = malloc(raw_bytes);
    float *values = malloc(elements * sizeof(*values));
    if (!raw || !values) {
        free(raw);
        free(values);
        fail(error, error_size, "out of memory widening tensor %s",
             tensor->name);
        return 0;
    }
    char detail[384];
    if (!h3_st_read_data(header, tensor, raw, raw_bytes, detail,
                         sizeof(detail))) {
        free(raw);
        free(values);
        fail(error, error_size, "cannot read %s: %s", tensor->name, detail);
        return 0;
    }
    if (tensor->dtype == H3_DTYPE_BF16) {
        for (size_t index = 0; index < elements; index++) {
            uint16_t half;
            memcpy(&half, raw + index * 2, sizeof(half));
            uint32_t bits = (uint32_t)half << 16;
            memcpy(&values[index], &bits, sizeof(bits));
        }
    } else {
        for (size_t index = 0; index < elements; index++) {
            uint16_t half;
            memcpy(&half, raw + index * 2, sizeof(half));
            values[index] = f16_to_f32(half);
        }
    }
    free(raw);
    h3_gpu_tensor *result = h3_gpu_tensor_new_f32(gpu, elements);
    if (!result || !h3_gpu_tensor_write_f32(result, values, elements)) {
        if (result) h3_gpu_tensor_free(result);
        free(values);
        fail(error, error_size, "cannot upload widened tensor %s: %s",
             tensor->name, h3_gpu_error(gpu));
        return 0;
    }
    free(values);
    *output = result;
    return 1;
}

static int is_singularity_layout(const h3_weight_store *store) {
    const h3_st_tensor *probe =
        h3_weight_find(store, "blocks.0.mlp.fc1.weight", NULL);
    if (!probe || probe->dtype != H3_DTYPE_I8) return 0;
    const h3_st_header *header = NULL;
    const h3_st_tensor *quant =
        h3_weight_find(store, "blocks.0.mlp.fc1.comfy_quant", &header);
    if (!quant || quant->dtype != H3_DTYPE_U8 || quant->ndim != 1 ||
        quant->shape[0] != sizeof(convrot_declaration) - 1)
        return 0;
    unsigned char bytes[sizeof(convrot_declaration) - 1];
    char detail[256];
    return h3_st_read_data(header, quant, bytes, sizeof(bytes), detail,
                           sizeof(detail)) &&
           !memcmp(bytes, convrot_declaration, sizeof(bytes));
}

static int is_refiner_qkv(const char *name) {
    static const char marker[] = "token_refiner.";
    static const char suffix[] = "attn.qkv_proj.weight";
    if (!name || strncmp(name, marker, sizeof(marker) - 1)) return 0;
    size_t length = strlen(name), tail = sizeof(suffix) - 1;
    return length >= tail && !strcmp(name + length - tail, suffix);
}

static int merge_refiner_qkv(const h3_lora_target *target, uint16_t *values,
                             char *error, size_t error_size) {
    size_t tile_rows = 128;
    if (tile_rows > target->rows) tile_rows = target->rows;
    size_t scratch_bytes = h3_lora_scratch_bytes(target, tile_rows);
    if (!scratch_bytes) {
        fail(error, error_size, "refiner QKV LoRA workspace size overflow");
        return 0;
    }
    void *scratch = malloc(scratch_bytes);
    if (!scratch) {
        fail(error, error_size,
             "out of memory allocating refiner QKV LoRA workspace");
        return 0;
    }
    int ok = 1;
    for (size_t first = 0; first < target->rows && ok; first += tile_rows) {
        size_t rows = target->rows - first;
        if (rows > tile_rows) rows = tile_rows;
        ok = h3_lora_merge_rows(
            target, first, rows, values + first * target->columns, scratch,
            scratch_bytes, error, error_size);
    }
    free(scratch);
    return ok;
}

static h3_gpu_tensor *load_refiner_qkv(const h3_weight_store *store,
                                       h3_gpu *gpu,
                                       const h3_st_header *header,
                                       const h3_st_tensor *tensor,
                                       const char *requested_name, size_t rows,
                                       size_t columns, char *error,
                                       size_t error_size) {
    if (rows != REFINER_QKV_ROWS) {
        fail(error, error_size,
             "unsupported token-refiner QKV row count %zu", rows);
        return NULL;
    }
    if (rows > SIZE_MAX / columns) {
        fail(error, error_size,
             "token-refiner QKV size overflows: %s", tensor->name);
        return NULL;
    }
    size_t elements = rows * columns;
    if (elements > SIZE_MAX / sizeof(uint16_t)) {
        fail(error, error_size,
             "token-refiner QKV size overflows: %s", tensor->name);
        return NULL;
    }
    size_t bytes = elements * sizeof(uint16_t);
    uint16_t *source = malloc(bytes);
    uint16_t *permuted = malloc(bytes);
    if (!source || !permuted) {
        free(source);
        free(permuted);
        fail(error, error_size,
             "out of memory loading token-refiner QKV %s", tensor->name);
        return NULL;
    }
    char detail[384];
    if (!h3_st_read_data(header, tensor, source, bytes, detail,
                         sizeof(detail))) {
        free(source);
        free(permuted);
        fail(error, error_size, "cannot read %s: %s", tensor->name, detail);
        return NULL;
    }
    for (size_t head = 0; head < REFINER_HEADS; head++) {
        for (size_t projection = 0; projection < 3; projection++) {
            size_t destination_row =
                (head * 3 + projection) * REFINER_HEAD_DIM;
            size_t source_row =
                (projection * REFINER_HEADS + head) * REFINER_HEAD_DIM;
            memcpy(permuted + destination_row * columns,
                   source + source_row * columns,
                   (size_t)REFINER_HEAD_DIM * columns * sizeof(uint16_t));
        }
    }
    free(source);
    int ok = 1;
    if (store->loras) {
        const h3_lora_target *target =
            h3_lora_find_target(store->loras, requested_name);
        if (target)
            ok = merge_refiner_qkv(target, permuted, error, error_size);
    }
    h3_gpu_tensor *result = NULL;
    if (ok) {
        result = h3_gpu_tensor_new_bf16(gpu, elements);
        if (!result)
            fail(error, error_size,
                 "cannot allocate token-refiner QKV tensor: %s",
                 h3_gpu_error(gpu));
    }
    if (result && !h3_gpu_tensor_write_bf16(result, permuted, elements)) {
        fail(error, error_size,
             "cannot upload token-refiner QKV tensor %s", tensor->name);
        h3_gpu_tensor_free(result);
        result = NULL;
    }
    free(permuted);
    return result;
}

static h3_gpu_tensor *load_tensor(const h3_weight_store *store, h3_gpu *gpu,
                                  const char *name, int ndim,
                                  const uint64_t *shape, h3_dtype dtype,
                                  char *error, size_t error_size) {
    if (store) ((h3_weight_store *)store)->loaded = 1;
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(store, name, &header);
    if (!tensor) {
        fail(error, error_size, "required weight is absent: %s", name);
        return NULL;
    }
    if (tensor->dtype != dtype || tensor->ndim != ndim) {
        fail(error, error_size, "weight %s has dtype/rank %s/%d, expected %s/%d",
             name, h3_dtype_name(tensor->dtype), tensor->ndim,
             h3_dtype_name(dtype), ndim);
        return NULL;
    }
    uint64_t elements = 1;
    for (int dimension = 0; dimension < ndim; dimension++) {
        if (tensor->shape[dimension] != shape[dimension]) {
            fail(error, error_size, "weight %s shape mismatch at dimension %d",
                 name, dimension);
            return NULL;
        }
        if (shape[dimension] && elements > UINT64_MAX / shape[dimension]) {
            fail(error, error_size, "weight %s shape overflows", name);
            return NULL;
        }
        elements *= shape[dimension];
    }
    if (elements > SIZE_MAX) {
        fail(error, error_size, "weight %s is too large for this process", name);
        return NULL;
    }
    if (is_refiner_qkv(name) && is_singularity_layout(store))
        return load_refiner_qkv(store, gpu, header, tensor, name,
                                (size_t)shape[0], (size_t)shape[1], error,
                                error_size);
    if (store->loras) {
        const h3_lora_target *target = h3_lora_find_target(store->loras, name);
        if (target) return h3_lora_load_target(target, gpu, header, tensor,
                                               error, error_size);
    }
    h3_gpu_tensor *result = dtype == H3_DTYPE_BF16 ?
        h3_gpu_tensor_load_bf16(gpu, header->path, tensor->file_offset,
                                (size_t)elements) :
        h3_gpu_tensor_load_f32(gpu, header->path, tensor->file_offset,
                               (size_t)elements);
    if (!result) {
        fail(error, error_size, "cannot load %s: %s", name, h3_gpu_error(gpu));
    }
    return result;
}

h3_gpu_tensor *h3_weight_load_bf16(const h3_weight_store *store, h3_gpu *gpu,
                                   const char *name, int ndim,
                                   const uint64_t *shape,
                                   char *error, size_t error_size) {
    return load_tensor(store, gpu, name, ndim, shape, H3_DTYPE_BF16,
                       error, error_size);
}

h3_gpu_tensor *h3_weight_load_f32(const h3_weight_store *store, h3_gpu *gpu,
                                  const char *name, int ndim,
                                  const uint64_t *shape,
                                  char *error, size_t error_size) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(store, name, &header);
    if (!tensor || tensor->ndim != ndim)
        return load_tensor(store, gpu, name, ndim, shape, H3_DTYPE_F32,
                           error, error_size);
    uint64_t elements = 1;
    for (int dimension = 0; dimension < ndim; dimension++) {
        if (tensor->shape[dimension] != shape[dimension] ||
            (shape[dimension] &&
             elements > UINT64_MAX / shape[dimension]))
            return load_tensor(store, gpu, name, ndim, shape, H3_DTYPE_F32,
                               error, error_size);
        elements *= shape[dimension];
    }
    if (tensor->dtype == H3_DTYPE_F32)
        return load_tensor(store, gpu, name, ndim, shape, H3_DTYPE_F32,
                           error, error_size);
    if (tensor->dtype != H3_DTYPE_BF16 && tensor->dtype != H3_DTYPE_F16)
        return load_tensor(store, gpu, name, ndim, shape, H3_DTYPE_F32,
                           error, error_size);
    if (elements > SIZE_MAX) {
        fail(error, error_size, "weight %s is too large for this process",
             name);
        return NULL;
    }
    if (store->loras && h3_lora_find_target(store->loras, name)) {
        fail(error, error_size,
             "cannot widen LoRA-targeted %s tensor %s",
             h3_dtype_name(tensor->dtype), name);
        return NULL;
    }
    ((h3_weight_store *)store)->loaded = 1;
    h3_gpu_tensor *result = NULL;
    return widen_to_f32(header, tensor, (size_t)elements, gpu, &result,
                        error, error_size) ? result : NULL;
}

static int read_convrot_scales(const h3_st_header *header,
                               const h3_st_tensor *scales, uint32_t rows,
                               float *output, char *error, size_t error_size) {
    char detail[384];
    if (!h3_st_read_data(header, scales, output, (size_t)rows * sizeof(float),
                         detail, sizeof(detail))) {
        fail(error, error_size, "cannot read weight scales %s: %s",
             scales->name, detail);
        return 0;
    }
    for (uint32_t row = 0; row < rows; row++) {
        if (!isfinite(output[row]) || output[row] <= 0.0f) {
            fail(error, error_size,
                 "weight scale %s row %u is not finite and positive",
                 scales->name, row);
            return 0;
        }
    }
    return 1;
}

static int reorder_qkv_int8(int8_t *values, float *scales, uint32_t columns) {
    if (!values || !scales || !columns) return 0;
    int8_t *ordered = malloc((size_t)REFINER_QKV_ROWS * columns);
    float *ordered_scales = malloc(REFINER_QKV_ROWS * sizeof(float));
    if (!ordered || !ordered_scales) {
        free(ordered);
        free(ordered_scales);
        return 0;
    }
    for (uint32_t head = 0; head < REFINER_HEADS; head++) {
        for (uint32_t projection = 0; projection < 3; projection++) {
            uint32_t destination =
                (head * 3u + projection) * REFINER_HEAD_DIM;
            uint32_t source =
                (projection * REFINER_HEADS + head) * REFINER_HEAD_DIM;
            memcpy(ordered + (size_t)destination * columns,
                   values + (size_t)source * columns,
                   (size_t)REFINER_HEAD_DIM * columns);
            memcpy(ordered_scales + destination, scales + source,
                   (size_t)REFINER_HEAD_DIM * sizeof(float));
        }
    }
    memcpy(values, ordered,
           (size_t)REFINER_QKV_ROWS * columns * sizeof(*values));
    memcpy(scales, ordered_scales, REFINER_QKV_ROWS * sizeof(*scales));
    free(ordered);
    free(ordered_scales);
    return 1;
}

int h3_weight_load_convrot(const h3_weight_store *store, h3_gpu *gpu,
                           const char *name, uint32_t rows, uint32_t columns,
                           h3_gpu_tensor **weight, h3_gpu_tensor **scales,
                           char *error, size_t error_size) {
    if (weight) *weight = NULL;
    if (scales) *scales = NULL;
    if (error && error_size) error[0] = '\0';
    if (!store || !gpu || !name || !weight || !scales || !rows || !columns ||
        columns % CONVROT_GROUP) {
        fail(error, error_size, "invalid ConvRot INT8 weight request");
        return 0;
    }
    size_t name_length = strlen(name);
    static const char suffix[] = ".weight";
    if (name_length <= sizeof(suffix) - 1 ||
        strcmp(name + name_length - (sizeof(suffix) - 1), suffix)) {
        fail(error, error_size,
             "ConvRot INT8 weight name must end in .weight: %s", name);
        return 0;
    }
    if (rows > SIZE_MAX / columns) {
        fail(error, error_size, "ConvRot INT8 shape overflows: %s", name);
        return 0;
    }
    const h3_st_header *weight_header = NULL, *scale_header = NULL;
    const h3_st_header *quant_header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(store, name, &weight_header);
    if (!tensor) {
        fail(error, error_size, "required ConvRot weight is absent: %s", name);
        return 0;
    }
    if (tensor->dtype != H3_DTYPE_I8 || tensor->ndim != 2 ||
        tensor->shape[0] != rows || tensor->shape[1] != columns) {
        fail(error, error_size,
             "ConvRot weight %s has %s [%llu,%llu], expected I8 [%u,%u]",
             name, h3_dtype_name(tensor->dtype),
             (unsigned long long)(tensor->ndim > 0 ? tensor->shape[0] : 0),
             (unsigned long long)(tensor->ndim > 1 ? tensor->shape[1] : 0),
             rows, columns);
        return 0;
    }
    size_t stem = name_length - (sizeof(suffix) - 1);
    char scale_name[256], quant_name[256];
    if (snprintf(scale_name, sizeof(scale_name), "%.*s.weight_scale",
                 (int)stem, name) >= (int)sizeof(scale_name) ||
        snprintf(quant_name, sizeof(quant_name), "%.*s.comfy_quant",
                 (int)stem, name) >= (int)sizeof(quant_name)) {
        fail(error, error_size, "ConvRot weight name is too long: %s", name);
        return 0;
    }
    const h3_st_tensor *scale_tensor =
        h3_weight_find(store, scale_name, &scale_header);
    const h3_st_tensor *quant_tensor =
        h3_weight_find(store, quant_name, &quant_header);
    if (!scale_tensor || scale_tensor->dtype != H3_DTYPE_F32 ||
        scale_tensor->ndim != 2 || scale_tensor->shape[0] != rows ||
        scale_tensor->shape[1] != 1) {
        fail(error, error_size,
             "ConvRot scales %s must be F32 [%u,1]", scale_name, rows);
        return 0;
    }
    _Static_assert(sizeof(convrot_declaration) - 1 == 72,
                   "ConvRot metadata must occupy 72 bytes");
    if (!quant_tensor || quant_tensor->dtype != H3_DTYPE_U8 ||
        quant_tensor->ndim != 1 || quant_tensor->shape[0] != 72) {
        fail(error, error_size,
             "ConvRot metadata %s must be U8 [72]", quant_name);
        return 0;
    }
    char detail[384];
    unsigned char quant_bytes[72];
    if (!h3_st_read_data(quant_header, quant_tensor, quant_bytes,
                         sizeof(quant_bytes), detail, sizeof(detail))) {
        fail(error, error_size, "cannot read %s: %s", quant_name, detail);
        return 0;
    }
    if (memcmp(quant_bytes, convrot_declaration, sizeof(quant_bytes)) != 0) {
        fail(error, error_size,
             "unsupported ConvRot metadata bytes in %s", quant_name);
        return 0;
    }

    size_t elements = (size_t)rows * columns;
    int8_t *values = malloc(elements);
    float *host_scales = malloc((size_t)rows * sizeof(*host_scales));
    if (!values || !host_scales) {
        free(values);
        free(host_scales);
        fail(error, error_size,
             "out of memory loading ConvRot INT8 weight %s", name);
        return 0;
    }
    if (!h3_st_read_data(weight_header, tensor, values, elements, detail,
                         sizeof(detail)) ||
        !read_convrot_scales(scale_header, scale_tensor, rows, host_scales,
                             error, error_size)) {
        if (!error || !*error)
            fail(error, error_size, "cannot read %s: %s", name, detail);
        free(values);
        free(host_scales);
        return 0;
    }
    ((h3_weight_store *)store)->loaded = 1;
    if (rows == REFINER_QKV_ROWS &&
        !reorder_qkv_int8(values, host_scales, columns)) {
        free(values);
        free(host_scales);
        fail(error, error_size,
             "out of memory reordering ConvRot QKV %s", name);
        return 0;
    }
    if (store->loras) {
        const h3_lora_target *target =
            h3_lora_find_target(store->loras, name);
        if (target && !h3_lora_merge_convrot(target, values, host_scales,
                                              error, error_size)) {
            free(values);
            free(host_scales);
            return 0;
        }
    }
    h3_gpu_tensor *gpu_values = h3_gpu_tensor_new_i8(gpu, elements);
    h3_gpu_tensor *gpu_scales = h3_gpu_tensor_new_f32(gpu, rows);
    if (!gpu_values || !gpu_scales) {
        if (gpu_values) h3_gpu_tensor_free(gpu_values);
        if (gpu_scales) h3_gpu_tensor_free(gpu_scales);
        free(values);
        free(host_scales);
        fail(error, error_size, "cannot allocate ConvRot INT8 weight %s: %s",
             name, h3_gpu_error(gpu));
        return 0;
    }
    if (!h3_gpu_tensor_write_i8(gpu_values, values, elements) ||
        !h3_gpu_tensor_write_f32(gpu_scales, host_scales, rows)) {
        h3_gpu_tensor_free(gpu_values);
        h3_gpu_tensor_free(gpu_scales);
        free(values);
        free(host_scales);
        fail(error, error_size, "cannot upload ConvRot INT8 weight %s", name);
        return 0;
    }
    free(values);
    free(host_scales);
    *weight = gpu_values;
    *scales = gpu_scales;
    return 1;
}

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>

#include "rknn_api.h"

static void dump_attr(rknn_context ctx, uint32_t index, int output, int run) {
    rknn_tensor_attr a;
    memset(&a, 0, sizeof(a));
    a.index = index;
    int ret = rknn_query(ctx, output ? RKNN_QUERY_OUTPUT_ATTR : RKNN_QUERY_INPUT_ATTR, &a, sizeof(a));
    printf("%s%s%u ret=%d dims=%u", run ? "run " : "", output ? "out" : "in", index, ret, a.n_dims);
    for (uint32_t d = 0; d < a.n_dims && d < RKNN_MAX_DIMS; d++)
        printf(" %u", a.dims[d]);
    printf(" fmt=%d type=%d size=%u scale=%g zp=%d\n", a.fmt, a.type, a.size, a.scale, a.zp);
}

/* One model, one input, one rknn_init/run/outputs_get cycle.  `run` numbers
 * the cycle inside this boot (0 = the only one); its outputs land in the
 * output-disk slots run*4 + i so several cycles can be compared offline. */
static int run_one(const char *path, const char *input_path, int run) {
    setenv("ORKNN_OWN", "init,query,input,run,outputs", 1);
    setenv("ORKNN_SUBMIT_ONE", "0", 0);
    setenv("ORKNN_TIMEOUT_MS", "60000", 0);

    FILE *mf = fopen(path, "rb");
    if (!mf) {
        printf("FAIL: cannot open %s\n", path);
        return 1;
    }
    fseek(mf, 0, SEEK_END);
    long model_size = ftell(mf);
    fseek(mf, 0, SEEK_SET);
    if (model_size <= 0) {
        printf("FAIL: empty model %s\n", path);
        fclose(mf);
        return 1;
    }
    void *model_data = malloc((size_t)model_size);
    if (!model_data || fread(model_data, 1, (size_t)model_size, mf) != (size_t)model_size) {
        printf("FAIL: cannot read %s\n", path);
        fclose(mf);
        free(model_data);
        return 1;
    }
    fclose(mf);

    rknn_context ctx = 0;
    int ret = rknn_init(&ctx, model_data, (uint32_t)model_size, 0, NULL);
    printf("%srknn_init(%s, %ld bytes) ret=%d ctx=%llu\n", run ? "run " : "", path, model_size, ret,
           (unsigned long long)ctx);
    if (ret != 0) {
        free(model_data);
        return 1;
    }

    int cm = rknn_set_core_mask(ctx, RKNN_NPU_CORE_0);
    printf("%sset_core_mask(0) ret=%d\n", run ? "run " : "", cm);

    rknn_input_output_num num;
    memset(&num, 0, sizeof(num));
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &num, sizeof(num));
    printf("%squery io ret=%d in=%u out=%u\n", run ? "run " : "", ret, num.n_input, num.n_output);

    for (uint32_t i = 0; i < num.n_input; i++)
        dump_attr(ctx, i, 0, run);
    for (uint32_t i = 0; i < num.n_output; i++)
        dump_attr(ctx, i, 1, run);

    if (num.n_input == 0) {
        printf("FAIL: no inputs\n");
        return 1;
    }

    rknn_tensor_attr in_attr;
    memset(&in_attr, 0, sizeof(in_attr));
    in_attr.index = 0;
    rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr));
    /* Feed one uint8 per element: the runtime converts with the model's
     * mean/std (fp32-declared models carry size = n_elems * 4). */
    uint32_t n = in_attr.n_elems ? in_attr.n_elems : in_attr.size;
    if (n == 0 || n > (64u << 20)) {
        printf("FAIL: bad input size %u\n", n);
        return 1;
    }
    unsigned char *buf = calloc(1, n);
    if (!buf) {
        printf("FAIL: alloc %u\n", n);
        return 1;
    }
    if (input_path) {
        FILE *inf = fopen(input_path, "rb");
        if (inf) {
            size_t got = fread(buf, 1, n, inf);
            fclose(inf);
            printf("%sinput file %s: %zu/%u bytes\n", run ? "run " : "", input_path, got, n);
        } else {
            printf("WARN: cannot open input %s\n", input_path);
        }
    }
    rknn_input in;
    memset(&in, 0, sizeof(in));
    in.index = 0;
    in.buf = buf;
    in.size = n;
    in.pass_through = 0;
    in.type = RKNN_TENSOR_UINT8;
    /* Follow the model's declared layout so the runtime's NCHW transform
     * (PaddleOCR-style models) applies. */
    in.fmt = (in_attr.fmt == RKNN_TENSOR_NCHW) ? RKNN_TENSOR_NCHW
                                               : RKNN_TENSOR_NHWC;
    ret = rknn_inputs_set(ctx, 1, &in);
    printf("%sinputs_set ret=%d size=%u\n", run ? "run " : "", ret, n);

    /* Further inputs of a multi-input model (SplitNet's ink_w vector):
     * /input<i>.bin holds float32 when it has 4 bytes per element, else
     * uint8; the layout follows the model's declaration. */
    for (uint32_t i = 1; i < num.n_input; i++) {
        rknn_tensor_attr ia;
        memset(&ia, 0, sizeof(ia));
        ia.index = i;
        rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &ia, sizeof(ia));
        uint32_t ne = ia.n_elems ? ia.n_elems : ia.size;
        if (ne == 0 || ne > (16u << 20)) {
            printf("FAIL: bad input %u size %u\n", i, ne);
            return 1;
        }
        char ipath[32];
        snprintf(ipath, sizeof(ipath), "/input%u.bin", i);
        FILE *inf = fopen(ipath, "rb");
        if (!inf) {
            printf("WARN: cannot open input %s (left unset)\n", ipath);
            continue;
        }
        fseek(inf, 0, SEEK_END);
        long fsz = ftell(inf);
        fseek(inf, 0, SEEK_SET);
        unsigned char *ibuf = calloc(1, ne * 4);
        size_t got = fread(ibuf, 1, ne * 4, inf);
        fclose(inf);
        rknn_input iin;
        memset(&iin, 0, sizeof(iin));
        iin.index = i;
        iin.buf = ibuf;
        iin.pass_through = 0;
        iin.type = RKNN_TENSOR_UINT8;
        iin.size = ne;
        if (fsz >= (long)(ne * 4)) {
            iin.type = RKNN_TENSOR_FLOAT32;
            iin.size = ne * 4;
        }
        iin.fmt = (ia.fmt == RKNN_TENSOR_NCHW) ? RKNN_TENSOR_NCHW
                                               : (ia.fmt == RKNN_TENSOR_NHWC ? RKNN_TENSOR_NHWC
                                                                              : RKNN_TENSOR_UNDEFINED);
        ret = rknn_inputs_set(ctx, 1, &iin);
        printf("%sinput %u file %s: %zu/%ld bytes, %u elements as type %d, set ret=%d\n",
               run ? "run " : "", i, ipath, got, fsz, ne, iin.type, ret);
        free(ibuf);
    }

    rknn_run_extend run_ext;
    memset(&run_ext, 0, sizeof(run_ext));
    ret = rknn_run(ctx, &run_ext);
    printf("%srun ret=%d frame_id=%llu\n", run ? "run " : "", ret, (unsigned long long)run_ext.frame_id);

    uint32_t n_out = num.n_output ? num.n_output : 1;
    rknn_output *outs = calloc(n_out, sizeof(rknn_output));
    for (uint32_t i = 0; i < n_out; i++) {
        outs[i].want_float = 1;
        outs[i].is_prealloc = 0;
        outs[i].index = i;
    }
    ret = rknn_outputs_get(ctx, n_out, outs, NULL);
    printf("%soutputs_get ret=%d n=%u\n", run ? "run " : "", ret, n_out);
    if (ret == 0) {
        /* Optional raw dump to an attached virtio-blk disk (host-readable). */
        const char *outdisk = getenv("SIM_OUT_DISK");
        if (outdisk) {
            int dfd = open(outdisk, O_WRONLY);
            if (dfd >= 0) {
                for (uint32_t i = 0; i < n_out; i++) {
                    if (outs[i].buf && outs[i].size) {
                        ssize_t nw = pwrite(dfd, outs[i].buf, outs[i].size,
                                            (long)(run * 4 + (int)i) * (2L << 20));
                        if (nw != (ssize_t)outs[i].size)
                            printf("%sWARN: short output write for out%u: %ld/%u\n",
                                   run ? "run " : "", i, (long)nw, outs[i].size);
                    }
                }
                close(dfd);
                printf("%soutputs written to %s\n", run ? "run " : "", outdisk);
            }
        }
        for (uint32_t i = 0; i < n_out; i++) {
            if (!outs[i].buf || !outs[i].size)
                continue;
            float *f = (float *)outs[i].buf;
            uint32_t cnt = outs[i].size / sizeof(float);
            float fmin = 0.0f, fmax = 0.0f;
            double fsum = 0.0, fsq = 0.0;
            uint32_t nan_cnt = 0;
            for (uint32_t k = 0; k < cnt; k++) {
                float v = f[k];
                if (v != v) { nan_cnt++; continue; }
                if (k == 0 || v < fmin) fmin = v;
                if (k == 0 || v > fmax) fmax = v;
                fsum += v;
                fsq += (double)v * v;
            }
            printf("%sout%u size=%u n=%u nan=%u min=%.6g max=%.6g mean=%.6g "
                   "rms=%.6g first:",
                   run ? "run " : "", i, outs[i].size, cnt, nan_cnt,
                   fmin, fmax, cnt ? fsum / cnt : 0.0,
                   cnt ? sqrt(fsq / cnt) : 0.0);
            for (uint32_t k = 0; k < cnt && k < 8; k++)
                printf(" %.6g", f[k]);
            printf("\n");
        }
        rknn_outputs_release(ctx, n_out, outs);
    }
    free(outs);
    free(buf);
    rknn_destroy(ctx);
    free(model_data);
    printf("%sDONE\n", run ? "run " : "");
    return ret == 0 ? 0 : 1;
}

/* test_rknn [model [input]] [model [input]] ...  Each model/input pair is one
 * cycle; several pairs in one boot show whether contexts created later see a
 * clean NPU (the RKNN pools of the application rely on it). */
int main(int argc, char **argv) {
    int rc = 0;
    for (int a = 1, run = 0; a < argc; run++) {
        const char *path = argv[a++];
        const char *input = NULL;
        if (a < argc && (strstr(argv[a], ".bin") || strstr(argv[a], "input")))
            input = argv[a++];
        rc |= run_one(path, input, run);
    }
    return rc;
}

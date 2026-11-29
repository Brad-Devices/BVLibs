/* Shared differential probe for BVLibs.
 *
 * This file is byte-identical in src/bvlibs/tests/ (the private monorepo)
 * and tests/differential.c in Brad-Devices/BVLibs.  It is compiled twice by
 * tools/check_bvlibs_differential.py: once against the public host reference
 * and once against the private kernel-backed libraries.  The two numeric
 * streams must agree within the checker's tolerance.
 *
 * Deliberately NOT a ctest target: ctest totals are published facts, and
 * adding a target here would move them without changing behaviour.
 *
 * mem_bytes is not probed: the host reference has no device scratch by
 * design, so that contract belongs to the kernel-backed path alone.
 */
#include "bvml.h"
#include "bvn.h"

#include <stdio.h>

#define N 8

static void emit_at(const char *label, size_t i, float v)
{
    printf("%s%zu %.9g\n", label, i, (double)v);
}

static void emit(const char *label, float v)
{
    printf("%s %.9g\n", label, (double)v);
}

int main(void)
{
    float x[N], y[N], out[N];
    for (size_t i = 0; i < N; i++) {
        x[i] = (float)(i % 7) - 3.0f + 0.25f;
        y[i] = 0.5f * (float)i - 1.0f;
    }

    struct bvml_context *m = bvml_open(1u << 20);
    struct bvn_context *b = bvn_open(1u << 20);
    if (!m || !b) {
        printf("OPEN_fail\n");
        return 1;
    }

    printf("rc_saxpy %d\n", bvml_saxpy(m, 2.5f, x, y, out, N));
    emit_at("saxpy", 0, out[0]);
    emit_at("saxpy", 3, out[3]);
    emit_at("saxpy", 7, out[7]);

    float d = 0.0f;
    printf("rc_dot %d\n", bvml_dot(m, x, y, &d, N));
    emit("dot", d);

    float A[8] = { 1.0f, 2.0f, 3.0f, 4.0f, -1.0f, 0.5f, 2.0f, -3.0f };
    float B[12] = { 2.0f, -1.0f, 0.5f, 1.0f,
                    0.0f, 3.0f, -2.0f, 4.0f,
                    1.0f, 1.0f, -0.5f, 2.0f };
    float C[6] = { 0.5f, -0.5f, 1.0f, 0.0f, 2.0f, -1.0f };
    printf("rc_gemm %d\n", bvml_gemm(m, 0.75f, A, B, 0.5f, C, 2, 3, 4));
    for (size_t i = 0; i < 6; i++)
        emit_at("gemm", i, C[i]);

    printf("rc_relu %d\n", bvn_relu(b, x, out, N));
    for (size_t i = 0; i < N; i++)
        emit_at("relu", i, out[i]);

    printf("rc_affine %d\n", bvn_affine(b, 1.5f, -0.25f, x, out, N));
    for (size_t i = 0; i < N; i++)
        emit_at("affine", i, out[i]);

    printf("rc_softmax %d\n", bvn_softmax(b, x, out, N));
    for (size_t i = 0; i < N; i++)
        emit_at("softmax", i, out[i]);

    printf("rc_gelu %d\n", bvn_gelu(b, x, out, N));
    for (size_t i = 0; i < N; i++)
        emit_at("gelu", i, out[i]);

    printf("rc_silu %d\n", bvn_silu(b, x, out, N));
    for (size_t i = 0; i < N; i++)
        emit_at("silu", i, out[i]);

    /* Zero-length calls are success with no work, and a null context is a
     * bad argument.  Both paths are contract, not incidental behaviour. */
    printf("rc_saxpy0 %d\n", bvml_saxpy(m, 1.0f, x, y, out, 0));
    printf("rc_dot0 %d\n", bvml_dot(m, x, y, &d, 0));
    printf("rc_gemm0 %d\n", bvml_gemm(m, 1.0f, A, B, 0.0f, C, 0, 3, 4));
    printf("rc_relu0 %d\n", bvn_relu(b, x, out, 0));
    printf("rc_affine0 %d\n", bvn_affine(b, 1.0f, 0.0f, x, out, 0));
    printf("rc_softmax0 %d\n", bvn_softmax(b, x, out, 0));
    printf("rc_gelu0 %d\n", bvn_gelu(b, x, out, 0));
    printf("rc_silu0 %d\n", bvn_silu(b, x, out, 0));
    printf("null_saxpy %d\n", bvml_saxpy(NULL, 1.0f, x, y, out, N));
    printf("null_dot %d\n", bvml_dot(NULL, x, y, &d, N));
    printf("null_relu %d\n", bvn_relu(NULL, x, out, N));
    printf("null_softmax %d\n", bvn_softmax(NULL, x, out, N));

    bvml_close(m);
    bvn_close(b);
    return 0;
}

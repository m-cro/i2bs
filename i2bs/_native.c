#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int get_buf(PyObject *obj, Py_buffer *view, int writable) {
    int flags = PyBUF_SIMPLE | (writable ? PyBUF_WRITABLE : 0);
    if (PyObject_GetBuffer(obj, view, flags) < 0) {
        return -1;
    }
    return 0;
}

/* How many threads this process should use: the CPUs it may run on (affinity mask),
 * further capped by a cgroup v2 CPU quota (Docker's --cpus / compose `cpus:`). With more
 * busy threads than the quota allows, they are throttled: under `cpus: 2`, 8 threads made
 * shape-matched previews ~7x slower than 2 threads. I2BS_THREADS overrides it. */
static int g_cpu_budget = 0;

static int cpu_budget(void) {
    if (g_cpu_budget > 0) return g_cpu_budget;
    long n = sysconf(_SC_NPROCESSORS_ONLN);
#ifdef CPU_COUNT
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0 && CPU_COUNT(&set) > 0) n = CPU_COUNT(&set);
#endif
    FILE *f = fopen("/sys/fs/cgroup/cpu.max", "r");
    if (f) {
        char quota[32] = {0};
        long period = 0;
        if (fscanf(f, "%31s %ld", quota, &period) == 2 && strcmp(quota, "max") != 0 && period > 0) {
            long cap = (atol(quota) + period - 1) / period;  /* round up: 1.5 CPUs -> 2 */
            if (cap >= 1 && cap < n) n = cap;
        }
        fclose(f);
    }
    const char *env = getenv("I2BS_THREADS");
    if (env && atoi(env) > 0) n = atoi(env);
    if (n < 1) n = 1;
    g_cpu_budget = (int)n;
    return g_cpu_budget;
}

static int num_workers(Py_ssize_t work_items, Py_ssize_t min_per_thread) {
    if (work_items < min_per_thread * 2) return 1;
    long cpus = cpu_budget();
    int max_t = (int)(cpus > 8 ? 8 : cpus);  /* the kernels' per-thread arrays hold 8 */
    int n = (int)(work_items / min_per_thread);
    return n < max_t ? n : max_t;
}

/*
 * dither_flat(work_f64, width, height, pal_f64, pal_sq_f64, n_pal, strength, out_idx_i64)
 */
static PyObject *py_dither_flat(PyObject *self, PyObject *args) {
    PyObject *work_obj, *pal_obj, *pal_sq_obj, *out_obj;
    Py_ssize_t width, height, n_pal;
    double strength;

    if (!PyArg_ParseTuple(args, "OnnOOndO",
                          &work_obj, &width, &height,
                          &pal_obj, &pal_sq_obj, &n_pal,
                          &strength, &out_obj)) {
        return NULL;
    }

    Py_buffer work_buf, pal_buf, pal_sq_buf, out_buf;
    if (get_buf(work_obj, &work_buf, 1) < 0) return NULL;
    if (get_buf(pal_obj, &pal_buf, 0) < 0) { PyBuffer_Release(&work_buf); return NULL; }
    if (get_buf(pal_sq_obj, &pal_sq_buf, 0) < 0) { PyBuffer_Release(&work_buf); PyBuffer_Release(&pal_buf); return NULL; }
    if (get_buf(out_obj, &out_buf, 1) < 0) {
        PyBuffer_Release(&work_buf); PyBuffer_Release(&pal_buf); PyBuffer_Release(&pal_sq_buf);
        return NULL;
    }

    Py_ssize_t n_px = width * height;
    if (work_buf.len < n_px * 3 * (Py_ssize_t)sizeof(double) ||
        pal_buf.len < n_pal * 3 * (Py_ssize_t)sizeof(double) ||
        pal_sq_buf.len < n_pal * (Py_ssize_t)sizeof(double) ||
        out_buf.len < n_px * (Py_ssize_t)sizeof(int64_t)) {
        PyBuffer_Release(&work_buf);
        PyBuffer_Release(&pal_buf);
        PyBuffer_Release(&pal_sq_buf);
        PyBuffer_Release(&out_buf);
        PyErr_SetString(PyExc_ValueError, "buffer too small");
        return NULL;
    }

    double *work = (double *)work_buf.buf;
    const double *pal = (const double *)pal_buf.buf;
    const double *pal_sq = (const double *)pal_sq_buf.buf;
    int64_t *out = (int64_t *)out_buf.buf;

    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t y = 0; y < height; y++) {
        int even = (y & 1) == 0;
        Py_ssize_t step = even ? 1 : -1;
        Py_ssize_t x_start = even ? 0 : width - 1;
        Py_ssize_t x_end = even ? width : -1;

        for (Py_ssize_t x = x_start; x != x_end; x += step) {
            Py_ssize_t pos = (y * width + x) * 3;
            double r = work[pos];
            double g = work[pos + 1];
            double b = work[pos + 2];

            Py_ssize_t best = 0;
            double best_d = INFINITY;
            for (Py_ssize_t p = 0; p < n_pal; p++) {
                double pr = pal[p * 3];
                double pg = pal[p * 3 + 1];
                double pb = pal[p * 3 + 2];
                double d = pal_sq[p] - 2.0 * (r * pr + g * pg + b * pb);
                if (d < best_d) {
                    best_d = d;
                    best = p;
                }
            }
            out[y * width + x] = (int64_t)best;

            double er = (r - pal[best * 3]) * strength;
            double eg = (g - pal[best * 3 + 1]) * strength;
            double eb = (b - pal[best * 3 + 2]) * strength;

            Py_ssize_t nx = x + step;
            if (nx >= 0 && nx < width) {
                Py_ssize_t p1 = (y * width + nx) * 3;
                work[p1]     += er * (7.0 / 16.0);
                work[p1 + 1] += eg * (7.0 / 16.0);
                work[p1 + 2] += eb * (7.0 / 16.0);
            }
            if (y + 1 < height) {
                Py_ssize_t px_back = x - step;
                if (px_back >= 0 && px_back < width) {
                    Py_ssize_t p2 = ((y + 1) * width + px_back) * 3;
                    work[p2]     += er * (3.0 / 16.0);
                    work[p2 + 1] += eg * (3.0 / 16.0);
                    work[p2 + 2] += eb * (3.0 / 16.0);
                }
                Py_ssize_t p3 = ((y + 1) * width + x) * 3;
                work[p3]     += er * (5.0 / 16.0);
                work[p3 + 1] += eg * (5.0 / 16.0);
                work[p3 + 2] += eb * (5.0 / 16.0);
                if (nx >= 0 && nx < width) {
                    Py_ssize_t p4 = ((y + 1) * width + nx) * 3;
                    work[p4]     += er * (1.0 / 16.0);
                    work[p4 + 1] += eg * (1.0 / 16.0);
                    work[p4 + 2] += eb * (1.0 / 16.0);
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&work_buf);
    PyBuffer_Release(&pal_buf);
    PyBuffer_Release(&pal_sq_buf);
    PyBuffer_Release(&out_buf);
    Py_RETURN_NONE;
}

/* ---- stack_layers (planar float32 + pthreads) ---- */

typedef struct {
    Py_ssize_t start_n, end_n;
    Py_ssize_t px, K, max_rounds;
    float min_ratio, threshold;
    const double *target;
    double *current;
    const float *alphas_f;
    const float *alphas2_f;
    const float *dye_f;
    const float *dye_sq_f;
    const float *a_sum2_f;
    const int64_t *budget;
    uint8_t *used;
    const uint8_t *allowed;
    int32_t *out_k;
    int32_t *out_c;
    int32_t *out_len;
} StackArgs;

static void *stack_worker(void *arg) {
    StackArgs *a = (StackArgs *)arg;
    Py_ssize_t px = a->px, K = a->K, max_rounds = a->max_rounds;
    float *buf = (float *)malloc((size_t)(px * 6) * sizeof(float));
    if (!buf) return NULL;
    float *T0 = buf, *T1 = buf + px, *T2 = buf + 2 * px;
    float *C0 = buf + 3 * px, *C1 = buf + 4 * px, *C2 = buf + 5 * px;

    for (Py_ssize_t n = a->start_n; n < a->end_n; n++) {
        const double *Td = a->target + n * px * 3;
        double *Cd = a->current + n * px * 3;
        uint8_t *u = a->used + n * K;
        int64_t bgt = a->budget[n];
        if (bgt > max_rounds) bgt = max_rounds;
        int32_t added_cnt = 0;

        float err = 0.0f;
        for (Py_ssize_t p = 0; p < px; p++) {
            float t0 = (float)Td[p * 3], t1 = (float)Td[p * 3 + 1], t2 = (float)Td[p * 3 + 2];
            float c0 = (float)Cd[p * 3], c1 = (float)Cd[p * 3 + 1], c2 = (float)Cd[p * 3 + 2];
            T0[p] = t0; T1[p] = t1; T2[p] = t2;
            C0[p] = c0; C1[p] = c1; C2[p] = c2;
            float r0 = t0 - c0, r1 = t1 - c1, r2 = t2 - c2;
            err += r0 * r0 + r1 * r1 + r2 * r2;
        }
        if (err <= a->threshold || bgt <= 0) {
            a->out_len[n] = 0;
            continue;
        }

        for (int64_t round_ = 0; round_ < bgt; round_++) {
            float best_new = INFINITY;
            Py_ssize_t best_k = -1, best_c = -1;

            for (Py_ssize_t k = 0; k < K; k++) {
                if (u[k]) continue;
                const float *ak = a->alphas_f + k * px;
                const float *ak2 = a->alphas2_f + k * px;
                float aR0 = 0.0f, aR1 = 0.0f, aR2 = 0.0f;
                float a2C0 = 0.0f, a2C1 = 0.0f, a2C2 = 0.0f;
                float aRC = 0.0f, a2CC = 0.0f;

                for (Py_ssize_t p = 0; p < px; p++) {
                    float al = ak[p];
                    float al2 = ak2[p];
                    float c0 = C0[p], c1 = C1[p], c2 = C2[p];
                    float r0 = T0[p] - c0, r1 = T1[p] - c1, r2 = T2[p] - c2;
                    aR0 += al * r0;
                    aR1 += al * r1;
                    aR2 += al * r2;
                    a2C0 += al2 * c0;
                    a2C1 += al2 * c1;
                    a2C2 += al2 * c2;
                    aRC += al * (r0 * c0 + r1 * c1 + r2 * c2);
                    a2CC += al2 * (c0 * c0 + c1 * c1 + c2 * c2);
                }

                float base_term = err + 2.0f * aRC + a2CC;
                float asum = a->a_sum2_f[k];
                for (Py_ssize_t c = 0; c < 16; c++) {
                    if (!a->allowed[c]) continue;
                    float d0 = a->dye_f[c * 3], d1 = a->dye_f[c * 3 + 1], d2 = a->dye_f[c * 3 + 2];
                    float val = base_term
                        - 2.0f * (aR0 * d0 + aR1 * d1 + aR2 * d2)
                        + a->dye_sq_f[c] * asum
                        - 2.0f * (a2C0 * d0 + a2C1 * d1 + a2C2 * d2);
                    if (val < best_new) {
                        best_new = val;
                        best_k = k;
                        best_c = c;
                    }
                }
            }

            if (best_k < 0) break;
            float gain = err - best_new;
            if (gain > a->min_ratio * err && gain > a->threshold) {
                const float *ak = a->alphas_f + best_k * px;
                float d0 = a->dye_f[best_c * 3], d1 = a->dye_f[best_c * 3 + 1], d2 = a->dye_f[best_c * 3 + 2];
                float new_err = 0.0f;
                for (Py_ssize_t p = 0; p < px; p++) {
                    float al = ak[p], oma = 1.0f - al;
                    float c0 = C0[p] * oma + d0 * al;
                    float c1 = C1[p] * oma + d1 * al;
                    float c2 = C2[p] * oma + d2 * al;
                    C0[p] = c0; C1[p] = c1; C2[p] = c2;
                    float r0 = T0[p] - c0, r1 = T1[p] - c1, r2 = T2[p] - c2;
                    new_err += r0 * r0 + r1 * r1 + r2 * r2;
                }
                err = new_err;
                u[best_k] = 1;
                a->out_k[n * max_rounds + added_cnt] = (int32_t)best_k;
                a->out_c[n * max_rounds + added_cnt] = (int32_t)best_c;
                added_cnt++;
            } else {
                break;
            }
        }
        a->out_len[n] = added_cnt;
        if (added_cnt > 0) {
            for (Py_ssize_t p = 0; p < px; p++) {
                Cd[p * 3]     = (double)C0[p];
                Cd[p * 3 + 1] = (double)C1[p];
                Cd[p * 3 + 2] = (double)C2[p];
            }
        }
    }
    free(buf);
    return NULL;
}

static PyObject *py_stack_layers(PyObject *self, PyObject *args) {
    PyObject *target_obj, *current_obj, *alphas_obj, *dye_obj, *dye_sq_obj, *a_sum2_obj;
    PyObject *budget_obj, *used_obj, *allowed_obj;
    PyObject *out_k_obj, *out_c_obj, *out_len_obj;
    Py_ssize_t N, px, K, max_rounds;
    double min_ratio, min_gain;

    if (!PyArg_ParseTuple(args, "OOOOOOOOOnnnnddOOO",
                          &target_obj, &current_obj, &alphas_obj, &dye_obj, &dye_sq_obj, &a_sum2_obj,
                          &budget_obj, &used_obj, &allowed_obj,
                          &N, &px, &K, &max_rounds, &min_ratio, &min_gain,
                          &out_k_obj, &out_c_obj, &out_len_obj)) {
        return NULL;
    }

    Py_buffer bufs[12];
    PyObject *objs[12] = {target_obj, current_obj, alphas_obj, dye_obj, dye_sq_obj, a_sum2_obj,
                          budget_obj, used_obj, allowed_obj, out_k_obj, out_c_obj, out_len_obj};
    int writ[12] = {0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1};
    for (int i = 0; i < 12; i++) {
        if (get_buf(objs[i], &bufs[i], writ[i]) < 0) {
            for (int j = 0; j < i; j++) PyBuffer_Release(&bufs[j]);
            return NULL;
        }
    }

    const double *alphas_d = (const double *)bufs[2].buf;
    const double *dye_d = (const double *)bufs[3].buf;
    const double *dye_sq_d = (const double *)bufs[4].buf;
    const double *a_sum2_d = (const double *)bufs[5].buf;

    float *alphas_f = (float *)malloc((size_t)(K * px) * sizeof(float));
    float *alphas2_f = (float *)malloc((size_t)(K * px) * sizeof(float));
    float dye_f[48], dye_sq_f[16];
    float *a_sum2_f = (float *)malloc((size_t)K * sizeof(float));
    if (!alphas_f || !alphas2_f || !a_sum2_f) {
        free(alphas_f); free(alphas2_f); free(a_sum2_f);
        for (int i = 0; i < 12; i++) PyBuffer_Release(&bufs[i]);
        return PyErr_NoMemory();
    }

    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < K * px; i++) {
        float v = (float)alphas_d[i];
        alphas_f[i] = v;
        alphas2_f[i] = v * v;
    }
    for (int i = 0; i < 48; i++) dye_f[i] = (float)dye_d[i];
    for (int i = 0; i < 16; i++) dye_sq_f[i] = (float)dye_sq_d[i];
    for (Py_ssize_t i = 0; i < K; i++) a_sum2_f[i] = (float)a_sum2_d[i];

    int nw = num_workers(N, 32);
    StackArgs wargs[8];
    pthread_t tids[8];
    Py_ssize_t chunk = (N + nw - 1) / nw;
    for (int t = 0; t < nw; t++) {
        Py_ssize_t s = t * chunk;
        Py_ssize_t e = s + chunk;
        if (e > N) e = N;
        wargs[t] = (StackArgs){
            .start_n = s, .end_n = e, .px = px, .K = K, .max_rounds = max_rounds,
            .min_ratio = (float)min_ratio, .threshold = (float)(min_gain * (double)px),
            .target = (const double *)bufs[0].buf, .current = (double *)bufs[1].buf,
            .alphas_f = alphas_f, .alphas2_f = alphas2_f,
            .dye_f = dye_f, .dye_sq_f = dye_sq_f, .a_sum2_f = a_sum2_f,
            .budget = (const int64_t *)bufs[6].buf, .used = (uint8_t *)bufs[7].buf,
            .allowed = (const uint8_t *)bufs[8].buf,
            .out_k = (int32_t *)bufs[9].buf, .out_c = (int32_t *)bufs[10].buf,
            .out_len = (int32_t *)bufs[11].buf,
        };
    }
    if (nw == 1) {
        stack_worker(&wargs[0]);
    } else {
        for (int t = 0; t < nw; t++) pthread_create(&tids[t], NULL, stack_worker, &wargs[t]);
        for (int t = 0; t < nw; t++) pthread_join(tids[t], NULL);
    }
    Py_END_ALLOW_THREADS

    free(alphas_f); free(alphas2_f); free(a_sum2_f);
    for (int i = 0; i < 12; i++) PyBuffer_Release(&bufs[i]);
    Py_RETURN_NONE;
}

/* ---- average_layers_refine (planar float32 + pthreads) ---- */

typedef struct {
    Py_ssize_t start_s, end_s;
    Py_ssize_t M, px, K, max_rounds;
    float min_gain;
    const double *targets;
    const int64_t *starts;
    const float *base_tiles_f;
    const float *base_avg_f;
    const int64_t *start_budget;
    const uint8_t *start_used;
    const float *alphas_f;
    const float *coverage_f;
    const Py_ssize_t *p_start;
    const Py_ssize_t *p_end;
    const float *dye_f;
    const uint8_t *allowed;
    int64_t *out_m;
    int32_t *out_k;
    int32_t *out_c;
    int32_t *out_len;
    uint8_t *out_tiles;
    uint8_t *out_rgb;
} AvgArgs;

static void *avg_worker(void *arg) {
    AvgArgs *a = (AvgArgs *)arg;
    Py_ssize_t px = a->px, K = a->K, M = a->M, max_rounds = a->max_rounds;
    float inv_px = 1.0f / (float)px;
    float *C = (float *)malloc((size_t)(px * 3) * sizeof(float));
    float *best_C = (float *)malloc((size_t)(px * 3) * sizeof(float));
    uint8_t *u = (uint8_t *)malloc((size_t)K);
    int32_t *cand_k = (int32_t *)malloc((size_t)(max_rounds > 0 ? max_rounds : 1) * sizeof(int32_t));
    int32_t *cand_c = (int32_t *)malloc((size_t)(max_rounds > 0 ? max_rounds : 1) * sizeof(int32_t));
    if (!C || !best_C || !u || !cand_k || !cand_c) {
        free(C); free(best_C); free(u); free(cand_k); free(cand_c);
        return NULL;
    }
    float *C0 = C, *C1 = C + px, *C2 = C + 2 * px;
    Py_ssize_t active_k[128];

    for (Py_ssize_t s = a->start_s; s < a->end_s; s++) {
        float t0 = (float)a->targets[s * 3];
        float t1 = (float)a->targets[s * 3 + 1];
        float t2 = (float)a->targets[s * 3 + 2];

        float best_final_d = INFINITY;
        Py_ssize_t best_m = 0;
        int32_t best_len = 0;
        float best_avg0 = 0.0f, best_avg1 = 0.0f, best_avg2 = 0.0f;

        for (Py_ssize_t m = 0; m < M; m++) {
            int64_t uid = a->starts[s * M + m];
            memcpy(C, a->base_tiles_f + uid * px * 3, (size_t)(px * 3) * sizeof(float));
            memcpy(u, a->start_used + uid * K, (size_t)K);

            float avg0 = a->base_avg_f[uid * 3];
            float avg1 = a->base_avg_f[uid * 3 + 1];
            float avg2 = a->base_avg_f[uid * 3 + 2];
            float cur_d = sqrtf((avg0 - t0)*(avg0 - t0) + (avg1 - t1)*(avg1 - t1) + (avg2 - t2)*(avg2 - t2));

            int64_t bgt = a->start_budget[uid];
            if (bgt > max_rounds) bgt = max_rounds;
            int32_t added = 0;

            for (int64_t round_ = 0; round_ < bgt; round_++) {
                if (cur_d < a->min_gain) break;
                float best_d2 = INFINITY;
                Py_ssize_t best_k = -1, best_c = -1;

                Py_ssize_t nk = 0;
                for (Py_ssize_t k = 0; k < K && nk < 128; k++) {
                    if (!u[k]) active_k[nk++] = k;
                }

                Py_ssize_t idx_k = 0;
                for (; idx_k + 4 <= nk; idx_k += 4) {
                    Py_ssize_t k0 = active_k[idx_k], k1 = active_k[idx_k + 1];
                    Py_ssize_t k2 = active_k[idx_k + 2], k3 = active_k[idx_k + 3];
                    const float *ak0 = a->alphas_f + k0 * px;
                    const float *ak1 = a->alphas_f + k1 * px;
                    const float *ak2 = a->alphas_f + k2 * px;
                    const float *ak3 = a->alphas_f + k3 * px;
                    Py_ssize_t ps = a->p_start[k0];
                    if (a->p_start[k1] < ps) ps = a->p_start[k1];
                    if (a->p_start[k2] < ps) ps = a->p_start[k2];
                    if (a->p_start[k3] < ps) ps = a->p_start[k3];
                    Py_ssize_t pe = a->p_end[k0];
                    if (a->p_end[k1] > pe) pe = a->p_end[k1];
                    if (a->p_end[k2] > pe) pe = a->p_end[k2];
                    if (a->p_end[k3] > pe) pe = a->p_end[k3];
                    float s00=0,s01=0,s02=0, s10=0,s11=0,s12=0, s20=0,s21=0,s22=0, s30=0,s31=0,s32=0;
                    for (Py_ssize_t p = ps; p < pe; p++) {
                        float c0 = C0[p], c1 = C1[p], c2 = C2[p];
                        float a0 = ak0[p], a1 = ak1[p], a2 = ak2[p], a3 = ak3[p];
                        s00 += a0 * c0; s01 += a0 * c1; s02 += a0 * c2;
                        s10 += a1 * c0; s11 += a1 * c1; s12 += a1 * c2;
                        s20 += a2 * c0; s21 += a2 * c1; s22 += a2 * c2;
                        s30 += a3 * c0; s31 += a3 * c1; s32 += a3 * c2;
                    }
                    Py_ssize_t ks[4] = {k0, k1, k2, k3};
                    float aCs[4][3] = {
                        {s00*inv_px, s01*inv_px, s02*inv_px},
                        {s10*inv_px, s11*inv_px, s12*inv_px},
                        {s20*inv_px, s21*inv_px, s22*inv_px},
                        {s30*inv_px, s31*inv_px, s32*inv_px},
                    };
                    for (int q = 0; q < 4; q++) {
                        Py_ssize_t kk = ks[q];
                        float base0 = avg0 - aCs[q][0] - t0;
                        float base1 = avg1 - aCs[q][1] - t1;
                        float base2 = avg2 - aCs[q][2] - t2;
                        float cov = a->coverage_f[kk];
                        for (Py_ssize_t c = 0; c < 16; c++) {
                            if (!a->allowed[c]) continue;
                            float n0 = base0 + cov * a->dye_f[c * 3];
                            float n1 = base1 + cov * a->dye_f[c * 3 + 1];
                            float n2 = base2 + cov * a->dye_f[c * 3 + 2];
                            float d2 = n0 * n0 + n1 * n1 + n2 * n2;
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best_k = kk;
                                best_c = c;
                            }
                        }
                    }
                }
                for (; idx_k < nk; idx_k++) {
                    Py_ssize_t k = active_k[idx_k];
                    const float *ak = a->alphas_f + k * px;
                    Py_ssize_t ps = a->p_start[k], pe = a->p_end[k];
                    float aC0 = 0.0f, aC1 = 0.0f, aC2 = 0.0f;
                    for (Py_ssize_t p = ps; p < pe; p++) {
                        float al = ak[p];
                        aC0 += al * C0[p];
                        aC1 += al * C1[p];
                        aC2 += al * C2[p];
                    }
                    aC0 *= inv_px; aC1 *= inv_px; aC2 *= inv_px;
                    float base0 = avg0 - aC0 - t0;
                    float base1 = avg1 - aC1 - t1;
                    float base2 = avg2 - aC2 - t2;
                    float cov = a->coverage_f[k];

                    for (Py_ssize_t c = 0; c < 16; c++) {
                        if (!a->allowed[c]) continue;
                        float n0 = base0 + cov * a->dye_f[c * 3];
                        float n1 = base1 + cov * a->dye_f[c * 3 + 1];
                        float n2 = base2 + cov * a->dye_f[c * 3 + 2];
                        float d2 = n0 * n0 + n1 * n1 + n2 * n2;
                        if (d2 < best_d2) {
                            best_d2 = d2;
                            best_k = k;
                            best_c = c;
                        }
                    }
                }

                if (best_k < 0) break;
                float best_d = sqrtf(best_d2);
                if (cur_d - best_d >= a->min_gain) {
                    const float *ak = a->alphas_f + best_k * px;
                    float d0 = a->dye_f[best_c * 3], d1 = a->dye_f[best_c * 3 + 1], d2 = a->dye_f[best_c * 3 + 2];
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                    for (Py_ssize_t p = 0; p < px; p++) {
                        float al = ak[p], oma = 1.0f - al;
                        float c0 = C0[p] * oma + d0 * al;
                        float c1 = C1[p] * oma + d1 * al;
                        float c2 = C2[p] * oma + d2 * al;
                        C0[p] = c0; C1[p] = c1; C2[p] = c2;
                        s0 += c0; s1 += c1; s2 += c2;
                    }
                    avg0 = s0 * inv_px; avg1 = s1 * inv_px; avg2 = s2 * inv_px;
                    cur_d = sqrtf((avg0 - t0)*(avg0 - t0) + (avg1 - t1)*(avg1 - t1) + (avg2 - t2)*(avg2 - t2));
                    u[best_k] = 1;
                    cand_k[added] = (int32_t)best_k;
                    cand_c[added] = (int32_t)best_c;
                    added++;
                } else {
                    break;
                }
            }

            if (cur_d < best_final_d) {
                best_final_d = cur_d;
                best_m = m;
                best_len = added;
                best_avg0 = avg0; best_avg1 = avg1; best_avg2 = avg2;
                for (int32_t r = 0; r < added; r++) {
                    a->out_k[s * max_rounds + r] = cand_k[r];
                    a->out_c[s * max_rounds + r] = cand_c[r];
                }
                if (a->out_tiles) {
                    memcpy(best_C, C, (size_t)(px * 3) * sizeof(float));
                }
                if (best_final_d < 1e-4f) break;
            }
        }
        a->out_m[s] = (int64_t)best_m;
        a->out_len[s] = best_len;
        if (a->out_rgb) {
            int r = (int)lrintf(best_avg0);
            int g = (int)lrintf(best_avg1);
            int b = (int)lrintf(best_avg2);
            a->out_rgb[s * 3]     = (uint8_t)(r < 0 ? 0 : (r > 255 ? 255 : r));
            a->out_rgb[s * 3 + 1] = (uint8_t)(g < 0 ? 0 : (g > 255 ? 255 : g));
            a->out_rgb[s * 3 + 2] = (uint8_t)(b < 0 ? 0 : (b > 255 ? 255 : b));
        }
        /* Downsample 40x20 (FACE_H x FACE_W) -> 20x10 (TILE_H x TILE_W) uint8 */
        if (a->out_tiles && px == 800) {
            uint8_t *dst = a->out_tiles + s * 600;
            const float *b0 = best_C, *b1 = best_C + 800, *b2 = best_C + 1600;
            for (int ty = 0; ty < 20; ty++) {
                int y0 = ty * 2 * 20, y1 = y0 + 20;
                for (int tx = 0; tx < 10; tx++) {
                    int x0 = tx * 2, x1 = x0 + 1;
                    float r = 0.25f * (b0[y0+x0] + b0[y0+x1] + b0[y1+x0] + b0[y1+x1]);
                    float g = 0.25f * (b1[y0+x0] + b1[y0+x1] + b1[y1+x0] + b1[y1+x1]);
                    float b = 0.25f * (b2[y0+x0] + b2[y0+x1] + b2[y1+x0] + b2[y1+x1]);
                    int ir = (int)lrintf(r), ig = (int)lrintf(g), ib = (int)lrintf(b);
                    int p = (ty * 10 + tx) * 3;
                    dst[p]     = (uint8_t)(ir < 0 ? 0 : (ir > 255 ? 255 : ir));
                    dst[p + 1] = (uint8_t)(ig < 0 ? 0 : (ig > 255 ? 255 : ig));
                    dst[p + 2] = (uint8_t)(ib < 0 ? 0 : (ib > 255 ? 255 : ib));
                }
            }
        }
    }

    free(C); free(best_C); free(u); free(cand_k); free(cand_c);
    return NULL;
}

static PyObject *py_average_layers_refine(PyObject *self, PyObject *args) {
    PyObject *targets_obj, *starts_obj, *tiles_obj, *budget_obj, *used_obj;
    PyObject *alphas_obj, *cov_obj, *dye_obj, *allowed_obj;
    PyObject *out_m_obj, *out_k_obj, *out_c_obj, *out_len_obj;
    PyObject *out_tiles_obj = Py_None, *out_rgb_obj = Py_None;
    Py_ssize_t S, M, px, K, max_rounds;
    double min_gain;

    if (!PyArg_ParseTuple(args, "OOOOOOOOOnnnnndOOOO|OO",
                          &targets_obj, &starts_obj, &tiles_obj, &budget_obj, &used_obj,
                          &alphas_obj, &cov_obj, &dye_obj, &allowed_obj,
                          &S, &M, &px, &K, &max_rounds, &min_gain,
                          &out_m_obj, &out_k_obj, &out_c_obj, &out_len_obj,
                          &out_tiles_obj, &out_rgb_obj)) {
        return NULL;
    }

    Py_buffer bufs[15];
    PyObject *objs[13] = {targets_obj, starts_obj, tiles_obj, budget_obj, used_obj,
                          alphas_obj, cov_obj, dye_obj, allowed_obj,
                          out_m_obj, out_k_obj, out_c_obj, out_len_obj};
    int writ[13] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1};
    for (int i = 0; i < 13; i++) {
        if (get_buf(objs[i], &bufs[i], writ[i]) < 0) {
            for (int j = 0; j < i; j++) PyBuffer_Release(&bufs[j]);
            return NULL;
        }
    }
    int has_tiles = (out_tiles_obj != Py_None);
    int has_rgb = (out_rgb_obj != Py_None);
    if (has_tiles && get_buf(out_tiles_obj, &bufs[13], 1) < 0) {
        for (int j = 0; j < 13; j++) PyBuffer_Release(&bufs[j]);
        return NULL;
    }
    if (has_rgb && get_buf(out_rgb_obj, &bufs[14], 1) < 0) {
        for (int j = 0; j < 13; j++) PyBuffer_Release(&bufs[j]);
        if (has_tiles) PyBuffer_Release(&bufs[13]);
        return NULL;
    }

    Py_ssize_t U = bufs[2].len / (px * 3 * (Py_ssize_t)sizeof(double));
    const double *tiles_d = (const double *)bufs[2].buf;
    const double *alphas_d = (const double *)bufs[5].buf;
    const double *cov_d = (const double *)bufs[6].buf;
    const double *dye_d = (const double *)bufs[7].buf;

    float *base_tiles_f = (float *)malloc((size_t)(U * px * 3) * sizeof(float));
    float *base_avg_f = (float *)malloc((size_t)(U * 3) * sizeof(float));
    float *alphas_f = (float *)malloc((size_t)(K * px) * sizeof(float));
    float *cov_f = (float *)malloc((size_t)K * sizeof(float));
    Py_ssize_t *p_start = (Py_ssize_t *)malloc((size_t)K * sizeof(Py_ssize_t));
    Py_ssize_t *p_end = (Py_ssize_t *)malloc((size_t)K * sizeof(Py_ssize_t));
    float dye_f[48];
    if (!base_tiles_f || !base_avg_f || !alphas_f || !cov_f || !p_start || !p_end) {
        free(base_tiles_f); free(base_avg_f); free(alphas_f); free(cov_f); free(p_start); free(p_end);
        for (int i = 0; i < 13; i++) PyBuffer_Release(&bufs[i]);
        if (has_tiles) PyBuffer_Release(&bufs[13]);
        if (has_rgb) PyBuffer_Release(&bufs[14]);
        return PyErr_NoMemory();
    }

    Py_BEGIN_ALLOW_THREADS
    float inv_px = 1.0f / (float)px;
    for (Py_ssize_t u = 0; u < U; u++) {
        const double *src = tiles_d + u * px * 3;
        float *dst = base_tiles_f + u * px * 3;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        for (Py_ssize_t p = 0; p < px; p++) {
            float c0 = (float)src[p * 3];
            float c1 = (float)src[p * 3 + 1];
            float c2 = (float)src[p * 3 + 2];
            dst[p] = c0;
            dst[px + p] = c1;
            dst[2 * px + p] = c2;
            s0 += c0; s1 += c1; s2 += c2;
        }
        base_avg_f[u * 3]     = s0 * inv_px;
        base_avg_f[u * 3 + 1] = s1 * inv_px;
        base_avg_f[u * 3 + 2] = s2 * inv_px;
    }
    for (Py_ssize_t k = 0; k < K; k++) {
        Py_ssize_t ps = px, pe = 0;
        for (Py_ssize_t p = 0; p < px; p++) {
            float v = (float)alphas_d[k * px + p];
            alphas_f[k * px + p] = v;
            if (v > 0.0f) {
                if (p < ps) ps = p;
                pe = p + 1;
            }
        }
        p_start[k] = ps < pe ? ps : 0;
        p_end[k] = ps < pe ? pe : 0;
    }
    for (Py_ssize_t i = 0; i < K; i++) cov_f[i] = (float)cov_d[i];
    for (int i = 0; i < 48; i++) dye_f[i] = (float)dye_d[i];

    int nw = num_workers(S, 32);
    AvgArgs wargs[8];
    pthread_t tids[8];
    Py_ssize_t chunk = (S + nw - 1) / nw;
    for (int t = 0; t < nw; t++) {
        Py_ssize_t s = t * chunk;
        Py_ssize_t e = s + chunk;
        if (e > S) e = S;
        wargs[t] = (AvgArgs){
            .start_s = s, .end_s = e, .M = M, .px = px, .K = K, .max_rounds = max_rounds,
            .min_gain = (float)min_gain,
            .targets = (const double *)bufs[0].buf, .starts = (const int64_t *)bufs[1].buf,
            .base_tiles_f = base_tiles_f, .base_avg_f = base_avg_f,
            .start_budget = (const int64_t *)bufs[3].buf, .start_used = (const uint8_t *)bufs[4].buf,
            .alphas_f = alphas_f, .coverage_f = cov_f, .p_start = p_start, .p_end = p_end, .dye_f = dye_f,
            .allowed = (const uint8_t *)bufs[8].buf,
            .out_m = (int64_t *)bufs[9].buf, .out_k = (int32_t *)bufs[10].buf,
            .out_c = (int32_t *)bufs[11].buf, .out_len = (int32_t *)bufs[12].buf,
            .out_tiles = has_tiles ? (uint8_t *)bufs[13].buf : NULL,
            .out_rgb = has_rgb ? (uint8_t *)bufs[14].buf : NULL,
        };
    }
    if (nw == 1) {
        avg_worker(&wargs[0]);
    } else {
        for (int t = 0; t < nw; t++) pthread_create(&tids[t], NULL, avg_worker, &wargs[t]);
        for (int t = 0; t < nw; t++) pthread_join(tids[t], NULL);
    }
    Py_END_ALLOW_THREADS

    free(base_tiles_f); free(base_avg_f); free(alphas_f); free(cov_f); free(p_start); free(p_end);
    for (int i = 0; i < 13; i++) PyBuffer_Release(&bufs[i]);
    if (has_tiles) PyBuffer_Release(&bufs[13]);
    if (has_rgb) PyBuffer_Release(&bufs[14]);
    Py_RETURN_NONE;
}

/*
 * pack_long_array_be(values_i64, bits_per_entry) -> bytes (big-endian int64s)
 */
static PyObject *py_pack_long_array_be(PyObject *self, PyObject *args) {
    PyObject *vals_obj;
    int bits;
    if (!PyArg_ParseTuple(args, "Oi", &vals_obj, &bits)) return NULL;
    if (bits < 1 || bits > 64) {
        PyErr_SetString(PyExc_ValueError, "bits_per_entry must be 1..64");
        return NULL;
    }
    Py_buffer vbuf;
    if (get_buf(vals_obj, &vbuf, 0) < 0) return NULL;
    Py_ssize_t n = vbuf.len / (Py_ssize_t)sizeof(int64_t);
    const int64_t *vals = (const int64_t *)vbuf.buf;

    Py_ssize_t num_longs = (n * bits + 63) / 64;
    PyObject *res = PyBytes_FromStringAndSize(NULL, num_longs * 8);
    if (!res) {
        PyBuffer_Release(&vbuf);
        return NULL;
    }
    uint8_t *out = (uint8_t *)PyBytes_AS_STRING(res);
    uint64_t *longs = (uint64_t *)calloc((size_t)(num_longs > 0 ? num_longs : 1), sizeof(uint64_t));
    if (!longs) {
        Py_DECREF(res);
        PyBuffer_Release(&vbuf);
        return PyErr_NoMemory();
    }

    Py_BEGIN_ALLOW_THREADS
    uint64_t mask = (bits == 64) ? ~0ULL : ((1ULL << bits) - 1ULL);
    for (Py_ssize_t i = 0; i < n; i++) {
        uint64_t val = ((uint64_t)vals[i]) & mask;
        Py_ssize_t start_off = i * bits;
        Py_ssize_t s_idx = start_off >> 6;
        Py_ssize_t e_idx = ((i + 1) * bits - 1) >> 6;
        int bit_off = (int)(start_off & 0x3F);

        longs[s_idx] = (longs[s_idx] & ~(mask << bit_off)) | (val << bit_off);
        if (s_idx != e_idx) {
            int end_off = 64 - bit_off;
            int j1 = bits - end_off;
            longs[e_idx] = ((longs[e_idx] >> j1) << j1) | (val >> end_off);
        }
    }
    for (Py_ssize_t i = 0; i < num_longs; i++) {
        uint64_t w = longs[i];
        Py_ssize_t p = i * 8;
        out[p]     = (uint8_t)(w >> 56);
        out[p + 1] = (uint8_t)(w >> 48);
        out[p + 2] = (uint8_t)(w >> 40);
        out[p + 3] = (uint8_t)(w >> 32);
        out[p + 4] = (uint8_t)(w >> 24);
        out[p + 5] = (uint8_t)(w >> 16);
        out[p + 6] = (uint8_t)(w >> 8);
        out[p + 7] = (uint8_t)(w);
    }
    Py_END_ALLOW_THREADS

    free(longs);
    PyBuffer_Release(&vbuf);
    return res;
}

/*
 * encode_varints(values_i64) -> bytes
 */
static PyObject *py_encode_varints(PyObject *self, PyObject *args) {
    PyObject *vals_obj;
    if (!PyArg_ParseTuple(args, "O", &vals_obj)) return NULL;
    Py_buffer vbuf;
    if (get_buf(vals_obj, &vbuf, 0) < 0) return NULL;
    Py_ssize_t n = vbuf.len / (Py_ssize_t)sizeof(int64_t);
    const int64_t *vals = (const int64_t *)vbuf.buf;

    uint8_t *tmp = (uint8_t *)malloc((size_t)(n * 5 + 1));
    if (!tmp) {
        PyBuffer_Release(&vbuf);
        return PyErr_NoMemory();
    }
    Py_ssize_t out_len = 0;

    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n; i++) {
        uint32_t v = (uint32_t)vals[i];
        while (1) {
            uint8_t b = (uint8_t)(v & 0x7F);
            v >>= 7;
            if (v) {
                tmp[out_len++] = (uint8_t)(b | 0x80);
            } else {
                tmp[out_len++] = b;
                break;
            }
        }
    }
    Py_END_ALLOW_THREADS

    PyObject *res = PyBytes_FromStringAndSize((const char *)tmp, out_len);
    free(tmp);
    PyBuffer_Release(&vbuf);
    return res;
}

/* ---- top_k_min_f32 / top_k_min_f64 (pthreads) ---- */

typedef struct {
    Py_ssize_t start_r, end_r, cols, k;
    const void *mat;
    int64_t *out_idx;
    int64_t *out_best_idx;
    double *out_best_val;
    int is_f32;
} TopKArgs;

static void *topk_worker(void *arg) {
    TopKArgs *a = (TopKArgs *)arg;
    Py_ssize_t cols = a->cols, k = a->k;
    double *vals = (double *)malloc((size_t)k * sizeof(double));
    int64_t *idxs = (int64_t *)malloc((size_t)k * sizeof(int64_t));
    if (!vals || !idxs) {
        free(vals); free(idxs);
        return NULL;
    }

    for (Py_ssize_t r = a->start_r; r < a->end_r; r++) {
        for (Py_ssize_t j = 0; j < k; j++) {
            vals[j] = INFINITY;
            idxs[j] = 0;
        }
        double max_val = INFINITY;
        Py_ssize_t max_pos = 0;

        double best_v = INFINITY;
        int64_t best_i = 0;

        if (a->is_f32) {
            const float *row = (const float *)a->mat + r * cols;
            for (Py_ssize_t c = 0; c < cols; c++) {
                double v = (double)row[c];
                if (v < best_v) {
                    best_v = v;
                    best_i = (int64_t)c;
                }
                if (v < max_val) {
                    vals[max_pos] = v;
                    idxs[max_pos] = (int64_t)c;
                    max_val = vals[0];
                    max_pos = 0;
                    for (Py_ssize_t j = 1; j < k; j++) {
                        if (vals[j] > max_val) {
                            max_val = vals[j];
                            max_pos = j;
                        }
                    }
                }
            }
        } else {
            const double *row = (const double *)a->mat + r * cols;
            for (Py_ssize_t c = 0; c < cols; c++) {
                double v = row[c];
                if (v < best_v) {
                    best_v = v;
                    best_i = (int64_t)c;
                }
                if (v < max_val) {
                    vals[max_pos] = v;
                    idxs[max_pos] = (int64_t)c;
                    max_val = vals[0];
                    max_pos = 0;
                    for (Py_ssize_t j = 1; j < k; j++) {
                        if (vals[j] > max_val) {
                            max_val = vals[j];
                            max_pos = j;
                        }
                    }
                }
            }
        }

        int64_t *dst = a->out_idx + r * k;
        for (Py_ssize_t j = 0; j < k; j++) dst[j] = idxs[j];
        if (a->out_best_idx) a->out_best_idx[r] = best_i;
        if (a->out_best_val) a->out_best_val[r] = best_v;
    }

    free(vals); free(idxs);
    return NULL;
}

static PyObject *run_topk(PyObject *args, int is_f32) {
    PyObject *mat_obj, *out_idx_obj;
    PyObject *out_best_idx_obj = Py_None, *out_best_val_obj = Py_None;
    Py_ssize_t rows, cols, k;
    if (!PyArg_ParseTuple(args, "OnnnO|OO",
                          &mat_obj, &rows, &cols, &k, &out_idx_obj,
                          &out_best_idx_obj, &out_best_val_obj)) {
        return NULL;
    }
    if (k <= 0 || k > cols) {
        PyErr_SetString(PyExc_ValueError, "invalid k");
        return NULL;
    }

    Py_buffer b_mat, b_idx, b_bidx, b_bval;
    int has_bidx = (out_best_idx_obj != Py_None);
    int has_bval = (out_best_val_obj != Py_None);
    if (get_buf(mat_obj, &b_mat, 0) < 0) return NULL;
    if (get_buf(out_idx_obj, &b_idx, 1) < 0) { PyBuffer_Release(&b_mat); return NULL; }
    if (has_bidx && get_buf(out_best_idx_obj, &b_bidx, 1) < 0) {
        PyBuffer_Release(&b_mat); PyBuffer_Release(&b_idx); return NULL;
    }
    if (has_bval && get_buf(out_best_val_obj, &b_bval, 1) < 0) {
        PyBuffer_Release(&b_mat); PyBuffer_Release(&b_idx);
        if (has_bidx) PyBuffer_Release(&b_bidx);
        return NULL;
    }

    Py_BEGIN_ALLOW_THREADS
    int nw = num_workers(rows, 16);
    TopKArgs wargs[8];
    pthread_t tids[8];
    Py_ssize_t chunk = (rows + nw - 1) / nw;
    for (int t = 0; t < nw; t++) {
        Py_ssize_t s = t * chunk;
        Py_ssize_t e = s + chunk;
        if (e > rows) e = rows;
        wargs[t] = (TopKArgs){
            .start_r = s, .end_r = e, .cols = cols, .k = k,
            .mat = b_mat.buf, .out_idx = (int64_t *)b_idx.buf,
            .out_best_idx = has_bidx ? (int64_t *)b_bidx.buf : NULL,
            .out_best_val = has_bval ? (double *)b_bval.buf : NULL,
            .is_f32 = is_f32,
        };
    }
    if (nw == 1) {
        topk_worker(&wargs[0]);
    } else {
        for (int t = 0; t < nw; t++) pthread_create(&tids[t], NULL, topk_worker, &wargs[t]);
        for (int t = 0; t < nw; t++) pthread_join(tids[t], NULL);
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&b_mat);
    PyBuffer_Release(&b_idx);
    if (has_bidx) PyBuffer_Release(&b_bidx);
    if (has_bval) PyBuffer_Release(&b_bval);
    Py_RETURN_NONE;
}

static PyObject *py_top_k_min_f32(PyObject *self, PyObject *args) { return run_topk(args, 1); }
static PyObject *py_top_k_min_f64(PyObject *self, PyObject *args) { return run_topk(args, 0); }

/* ---- nearest_and_topk_rgb (fused 3D RGB nearest + top-k in float32 + pthreads) ---- */

typedef struct {
    Py_ssize_t start_n, end_n, P, k;
    const double *pixels;
    const float *pal_r, *pal_g, *pal_b, *pal_sq;
    int64_t *out_best;
    int64_t *out_topk;
} NearestRGBArgs;

static void *nearest_rgb_worker(void *arg) {
    NearestRGBArgs *a = (NearestRGBArgs *)arg;
    Py_ssize_t P = a->P, k = a->k;
    float *vals = (float *)malloc((size_t)k * sizeof(float));
    int64_t *idxs = (int64_t *)malloc((size_t)k * sizeof(int64_t));
    if (!vals || !idxs) {
        free(vals); free(idxs);
        return NULL;
    }

    for (Py_ssize_t n = a->start_n; n < a->end_n; n++) {
        float r = (float)a->pixels[n * 3];
        float g = (float)a->pixels[n * 3 + 1];
        float b = (float)a->pixels[n * 3 + 2];

        float best_d = INFINITY;
        int64_t best_i = 0;

        if (k <= 1 || !a->out_topk) {
            for (Py_ssize_t p = 0; p < P; p++) {
                float d = a->pal_sq[p] - 2.0f * (r * a->pal_r[p] + g * a->pal_g[p] + b * a->pal_b[p]);
                if (d < best_d) {
                    best_d = d;
                    best_i = (int64_t)p;
                }
            }
            if (a->out_best) a->out_best[n] = best_i;
            if (a->out_topk) a->out_topk[n] = best_i;
        } else {
            for (Py_ssize_t j = 0; j < k; j++) { vals[j] = INFINITY; idxs[j] = 0; }
            float max_val = INFINITY;
            Py_ssize_t max_pos = 0;

            for (Py_ssize_t p = 0; p < P; p++) {
                float d = a->pal_sq[p] - 2.0f * (r * a->pal_r[p] + g * a->pal_g[p] + b * a->pal_b[p]);
                if (d < best_d) { best_d = d; best_i = (int64_t)p; }
                if (d < max_val) {
                    vals[max_pos] = d;
                    idxs[max_pos] = (int64_t)p;
                    max_val = vals[0];
                    max_pos = 0;
                    for (Py_ssize_t j = 1; j < k; j++) {
                        if (vals[j] > max_val) { max_val = vals[j]; max_pos = j; }
                    }
                }
            }
            if (a->out_best) a->out_best[n] = best_i;
            int64_t *dst = a->out_topk + n * k;
            for (Py_ssize_t j = 0; j < k; j++) dst[j] = idxs[j];
        }
    }

    free(vals); free(idxs);
    return NULL;
}

static PyObject *py_nearest_and_topk_rgb(PyObject *self, PyObject *args) {
    PyObject *px_obj, *pal_obj, *out_best_obj, *out_topk_obj;
    Py_ssize_t N, P, k;
    if (!PyArg_ParseTuple(args, "OOnnnOO", &px_obj, &pal_obj, &N, &P, &k, &out_best_obj, &out_topk_obj)) {
        return NULL;
    }
    if (k <= 0 || k > P) {
        PyErr_SetString(PyExc_ValueError, "invalid k");
        return NULL;
    }
    Py_buffer b_px, b_pal, b_best, b_topk;
    int has_best = (out_best_obj != Py_None);
    int has_topk = (out_topk_obj != Py_None);
    if (get_buf(px_obj, &b_px, 0) < 0) return NULL;
    if (get_buf(pal_obj, &b_pal, 0) < 0) { PyBuffer_Release(&b_px); return NULL; }
    if (has_best && get_buf(out_best_obj, &b_best, 1) < 0) {
        PyBuffer_Release(&b_px); PyBuffer_Release(&b_pal); return NULL;
    }
    if (has_topk && get_buf(out_topk_obj, &b_topk, 1) < 0) {
        PyBuffer_Release(&b_px); PyBuffer_Release(&b_pal);
        if (has_best) PyBuffer_Release(&b_best);
        return NULL;
    }

    const double *pal_d = (const double *)b_pal.buf;
    float *pal_r = (float *)malloc((size_t)P * sizeof(float));
    float *pal_g = (float *)malloc((size_t)P * sizeof(float));
    float *pal_b = (float *)malloc((size_t)P * sizeof(float));
    float *pal_sq = (float *)malloc((size_t)P * sizeof(float));
    if (!pal_r || !pal_g || !pal_b || !pal_sq) {
        free(pal_r); free(pal_g); free(pal_b); free(pal_sq);
        PyBuffer_Release(&b_px); PyBuffer_Release(&b_pal);
        if (has_best) PyBuffer_Release(&b_best);
        if (has_topk) PyBuffer_Release(&b_topk);
        return PyErr_NoMemory();
    }

    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t p = 0; p < P; p++) {
        float r = (float)pal_d[p * 3];
        float g = (float)pal_d[p * 3 + 1];
        float b = (float)pal_d[p * 3 + 2];
        pal_r[p] = r; pal_g[p] = g; pal_b[p] = b;
        pal_sq[p] = r * r + g * g + b * b;
    }

    int nw = num_workers(N, 128);
    NearestRGBArgs wargs[8];
    pthread_t tids[8];
    Py_ssize_t chunk = (N + nw - 1) / nw;
    for (int t = 0; t < nw; t++) {
        Py_ssize_t s = t * chunk;
        Py_ssize_t e = s + chunk;
        if (e > N) e = N;
        wargs[t] = (NearestRGBArgs){
            .start_n = s, .end_n = e, .P = P, .k = k,
            .pixels = (const double *)b_px.buf,
            .pal_r = pal_r, .pal_g = pal_g, .pal_b = pal_b, .pal_sq = pal_sq,
            .out_best = has_best ? (int64_t *)b_best.buf : NULL,
            .out_topk = has_topk ? (int64_t *)b_topk.buf : NULL,
        };
    }
    if (nw == 1) {
        nearest_rgb_worker(&wargs[0]);
    } else {
        for (int t = 0; t < nw; t++) pthread_create(&tids[t], NULL, nearest_rgb_worker, &wargs[t]);
        for (int t = 0; t < nw; t++) pthread_join(tids[t], NULL);
    }
    Py_END_ALLOW_THREADS

    free(pal_r); free(pal_g); free(pal_b); free(pal_sq);
    PyBuffer_Release(&b_px); PyBuffer_Release(&b_pal);
    if (has_best) PyBuffer_Release(&b_best);
    if (has_topk) PyBuffer_Release(&b_topk);
    Py_RETURN_NONE;
}

/*
 * wall_error_u8(target_u8, tiles_u8, rows, cols, tile_h, tile_w) -> float
 * target_u8: (rows * tile_h, cols * tile_w, 3) uint8
 * tiles_u8:  (rows, cols, tile_h, tile_w, 3) uint8
 */
static PyObject *py_wall_error_u8(PyObject *self, PyObject *args) {
    PyObject *target_obj, *tiles_obj;
    Py_ssize_t rows, cols, th, tw;
    if (!PyArg_ParseTuple(args, "OOnnnn", &target_obj, &tiles_obj, &rows, &cols, &th, &tw)) {
        return NULL;
    }
    Py_buffer b_tgt, b_tls;
    if (get_buf(target_obj, &b_tgt, 0) < 0) return NULL;
    if (get_buf(tiles_obj, &b_tls, 0) < 0) { PyBuffer_Release(&b_tgt); return NULL; }

    const uint8_t *tgt = (const uint8_t *)b_tgt.buf;
    const uint8_t *tls = (const uint8_t *)b_tls.buf;
    Py_ssize_t img_w = cols * tw;
    uint64_t total_sq = 0;

    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t r = 0; r < rows; r++) {
        for (Py_ssize_t c = 0; c < cols; c++) {
            const uint8_t *tile = tls + (r * cols + c) * th * tw * 3;
            for (Py_ssize_t ty = 0; ty < th; ty++) {
                const uint8_t *trow = tgt + ((r * th + ty) * img_w + c * tw) * 3;
                const uint8_t *srow = tile + ty * tw * 3;
                for (Py_ssize_t tx = 0; tx < tw * 3; tx++) {
                    int diff = (int)trow[tx] - (int)srow[tx];
                    total_sq += (uint64_t)(diff * diff);
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&b_tgt);
    PyBuffer_Release(&b_tls);
    double n_px = (double)(rows * cols * th * tw);
    return PyFloat_FromDouble(n_px > 0 ? sqrt((double)total_sq / n_px) : 0.0);
}

/*
 * dither_layered(
 *   work_f64, width, height, pal_f64, P,
 *   pal_base_c_i32, pal_pat_k_i32, pal_pat_c_i32,
 *   alphas_f64, cov_f64, dye_f64, allowed_u8,
 *   px, K, max_layers, strength, min_gain,
 *   out_idx_i64, out_k_i32, out_c_i32, out_len_i32, out_tiles_u8, out_rgb_u8
 * )
 */
static PyObject *py_dither_layered(PyObject *self, PyObject *args) {
    PyObject *work_obj, *pal_obj, *pbc_obj, *ppk_obj, *ppc_obj;
    PyObject *alphas_obj, *cov_obj, *dye_obj, *allowed_obj;
    PyObject *out_idx_obj, *out_k_obj, *out_c_obj, *out_len_obj, *out_tiles_obj, *out_rgb_obj;
    Py_ssize_t width, height, P, px, K, max_layers;
    double strength, min_gain;

    if (!PyArg_ParseTuple(args, "OnnOnOOOOOOOnnnddOOOOOO",
                          &work_obj, &width, &height, &pal_obj, &P,
                          &pbc_obj, &ppk_obj, &ppc_obj,
                          &alphas_obj, &cov_obj, &dye_obj, &allowed_obj,
                          &px, &K, &max_layers, &strength, &min_gain,
                          &out_idx_obj, &out_k_obj, &out_c_obj, &out_len_obj,
                          &out_tiles_obj, &out_rgb_obj)) {
        return NULL;
    }

    Py_buffer bufs[15];
    PyObject *objs[15] = {work_obj, pal_obj, pbc_obj, ppk_obj, ppc_obj,
                          alphas_obj, cov_obj, dye_obj, allowed_obj,
                          out_idx_obj, out_k_obj, out_c_obj, out_len_obj,
                          out_tiles_obj, out_rgb_obj};
    int writ[15] = {1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1};
    for (int i = 0; i < 15; i++) {
        if (get_buf(objs[i], &bufs[i], writ[i]) < 0) {
            for (int j = 0; j < i; j++) PyBuffer_Release(&bufs[j]);
            return NULL;
        }
    }

    double *work = (double *)bufs[0].buf;
    const double *pal_d = (const double *)bufs[1].buf;
    const int32_t *pbc = (const int32_t *)bufs[2].buf;
    const int32_t *ppk = (const int32_t *)bufs[3].buf;
    const int32_t *ppc = (const int32_t *)bufs[4].buf;
    const double *alphas_d = (const double *)bufs[5].buf;
    const double *cov_d = (const double *)bufs[6].buf;
    const double *dye_d = (const double *)bufs[7].buf;
    const uint8_t *allowed = (const uint8_t *)bufs[8].buf;
    int64_t *out_idx = (int64_t *)bufs[9].buf;
    int32_t *out_k = (int32_t *)bufs[10].buf;
    int32_t *out_c = (int32_t *)bufs[11].buf;
    int32_t *out_len = (int32_t *)bufs[12].buf;
    uint8_t *out_tiles = (uint8_t *)bufs[13].buf;
    uint8_t *out_rgb = (uint8_t *)bufs[14].buf;

    float *pal_r = (float *)malloc((size_t)P * sizeof(float));
    float *pal_g = (float *)malloc((size_t)P * sizeof(float));
    float *pal_b = (float *)malloc((size_t)P * sizeof(float));
    float *pal_sq = (float *)malloc((size_t)P * sizeof(float));
    float *alphas_f = (float *)malloc((size_t)(K * px) * sizeof(float));
    float *cov_f = (float *)malloc((size_t)K * sizeof(float));
    Py_ssize_t *p_start = (Py_ssize_t *)malloc((size_t)K * sizeof(Py_ssize_t));
    Py_ssize_t *p_end = (Py_ssize_t *)malloc((size_t)K * sizeof(Py_ssize_t));
    float *C = (float *)malloc((size_t)(px * 3) * sizeof(float));
    uint8_t *u = (uint8_t *)malloc((size_t)K);
    if (!pal_r || !pal_g || !pal_b || !pal_sq || !alphas_f || !cov_f || !p_start || !p_end || !C || !u) {
        free(pal_r); free(pal_g); free(pal_b); free(pal_sq);
        free(alphas_f); free(cov_f); free(p_start); free(p_end); free(C); free(u);
        for (int i = 0; i < 15; i++) PyBuffer_Release(&bufs[i]);
        return PyErr_NoMemory();
    }

    float dye_f[48];
    Py_ssize_t max_rounds = max_layers > 1 ? max_layers - 1 : 0;

    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t p = 0; p < P; p++) {
        float r = (float)pal_d[p * 3], g = (float)pal_d[p * 3 + 1], b = (float)pal_d[p * 3 + 2];
        pal_r[p] = r; pal_g[p] = g; pal_b[p] = b;
        pal_sq[p] = r * r + g * g + b * b;
    }
    for (int i = 0; i < 48; i++) dye_f[i] = (float)dye_d[i];
    for (Py_ssize_t k = 0; k < K; k++) {
        cov_f[k] = (float)cov_d[k];
        Py_ssize_t ps = px, pe = 0;
        for (Py_ssize_t p = 0; p < px; p++) {
            float v = (float)alphas_d[k * px + p];
            alphas_f[k * px + p] = v;
            if (v > 0.0f) { if (p < ps) ps = p; pe = p + 1; }
        }
        p_start[k] = ps < pe ? ps : 0;
        p_end[k] = ps < pe ? pe : 0;
    }

    float *C0 = C, *C1 = C + px, *C2 = C + 2 * px;
    float inv_px = 1.0f / (float)px;
    float mg = (float)min_gain;
    Py_ssize_t active_k[128];

    for (Py_ssize_t y = 0; y < height; y++) {
        int even = (y & 1) == 0;
        Py_ssize_t step = even ? 1 : -1;
        Py_ssize_t x_start = even ? 0 : width - 1;
        Py_ssize_t x_end = even ? width : -1;

        for (Py_ssize_t x = x_start; x != x_end; x += step) {
            Py_ssize_t slot = y * width + x;
            double r_d = work[slot * 3], g_d = work[slot * 3 + 1], b_d = work[slot * 3 + 2];
            float r = (float)r_d, g = (float)g_d, b = (float)b_d;

            Py_ssize_t best = 0;
            float best_d = INFINITY;
            for (Py_ssize_t p = 0; p < P; p++) {
                float d = pal_sq[p] - 2.0f * (r * pal_r[p] + g * pal_g[p] + b * pal_b[p]);
                if (d < best_d) { best_d = d; best = p; }
            }
            out_idx[slot] = (int64_t)best;

            float pr = pal_r[best], pg = pal_g[best], pb = pal_b[best];
            float cur_d = sqrtf((pr - r)*(pr - r) + (pg - g)*(pg - g) + (pb - b)*(pb - b));
            int32_t added = 0;
            double pick_r = pr, pick_g = pg, pick_b = pb;

            int32_t bc = pbc[best], pk = ppk[best], pc = ppc[best];
            int64_t bgt = pk >= 0 ? (max_layers - 2) : (max_layers - 1);
            if (bgt > max_rounds) bgt = max_rounds;

            if (cur_d >= mg && bgt > 0) {
                float bd0 = dye_f[bc * 3], bd1 = dye_f[bc * 3 + 1], bd2 = dye_f[bc * 3 + 2];
                for (Py_ssize_t p = 0; p < px; p++) { C0[p] = bd0; C1[p] = bd1; C2[p] = bd2; }
                memset(u, 0, (size_t)K);
                if (pk >= 0) {
                    u[pk] = 1;
                    const float *ak = alphas_f + pk * px;
                    float pd0 = dye_f[pc * 3], pd1 = dye_f[pc * 3 + 1], pd2 = dye_f[pc * 3 + 2];
                    for (Py_ssize_t p = p_start[pk]; p < p_end[pk]; p++) {
                        float al = ak[p], oma = 1.0f - al;
                        C0[p] = C0[p] * oma + pd0 * al;
                        C1[p] = C1[p] * oma + pd1 * al;
                        C2[p] = C2[p] * oma + pd2 * al;
                    }
                }
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                for (Py_ssize_t p = 0; p < px; p++) { s0 += C0[p]; s1 += C1[p]; s2 += C2[p]; }
                float avg0 = s0 * inv_px, avg1 = s1 * inv_px, avg2 = s2 * inv_px;
                cur_d = sqrtf((avg0 - r)*(avg0 - r) + (avg1 - g)*(avg1 - g) + (avg2 - b)*(avg2 - b));

                for (int64_t round_ = 0; round_ < bgt; round_++) {
                    if (cur_d < mg) break;
                    float bd2_sq = INFINITY;
                    Py_ssize_t bk = -1, bcol = -1;
                    Py_ssize_t nk = 0;
                    for (Py_ssize_t k = 0; k < K && nk < 128; k++) if (!u[k]) active_k[nk++] = k;

                    Py_ssize_t ik = 0;
                    for (; ik + 4 <= nk; ik += 4) {
                        Py_ssize_t k0 = active_k[ik], k1 = active_k[ik+1], k2 = active_k[ik+2], k3 = active_k[ik+3];
                        const float *ak0 = alphas_f + k0*px, *ak1 = alphas_f + k1*px, *ak2 = alphas_f + k2*px, *ak3 = alphas_f + k3*px;
                        Py_ssize_t ps = p_start[k0];
                        if (p_start[k1] < ps) ps = p_start[k1];
                        if (p_start[k2] < ps) ps = p_start[k2];
                        if (p_start[k3] < ps) ps = p_start[k3];
                        Py_ssize_t pe = p_end[k0];
                        if (p_end[k1] > pe) pe = p_end[k1];
                        if (p_end[k2] > pe) pe = p_end[k2];
                        if (p_end[k3] > pe) pe = p_end[k3];
                        float s00=0,s01=0,s02=0, s10=0,s11=0,s12=0, s20=0,s21=0,s22=0, s30=0,s31=0,s32=0;
                        for (Py_ssize_t p = ps; p < pe; p++) {
                            float c0 = C0[p], c1 = C1[p], c2 = C2[p];
                            float a0 = ak0[p], a1 = ak1[p], a2 = ak2[p], a3 = ak3[p];
                            s00 += a0*c0; s01 += a0*c1; s02 += a0*c2;
                            s10 += a1*c0; s11 += a1*c1; s12 += a1*c2;
                            s20 += a2*c0; s21 += a2*c1; s22 += a2*c2;
                            s30 += a3*c0; s31 += a3*c1; s32 += a3*c2;
                        }
                        Py_ssize_t ks[4] = {k0, k1, k2, k3};
                        float aCs[4][3] = {
                            {s00*inv_px, s01*inv_px, s02*inv_px},
                            {s10*inv_px, s11*inv_px, s12*inv_px},
                            {s20*inv_px, s21*inv_px, s22*inv_px},
                            {s30*inv_px, s31*inv_px, s32*inv_px},
                        };
                        for (int q = 0; q < 4; q++) {
                            Py_ssize_t kk = ks[q];
                            float b0 = avg0 - aCs[q][0] - r, b1 = avg1 - aCs[q][1] - g, b2 = avg2 - aCs[q][2] - b;
                            float cov = cov_f[kk];
                            for (Py_ssize_t c = 0; c < 16; c++) {
                                if (!allowed[c]) continue;
                                float n0 = b0 + cov*dye_f[c*3], n1 = b1 + cov*dye_f[c*3+1], n2 = b2 + cov*dye_f[c*3+2];
                                float d2 = n0*n0 + n1*n1 + n2*n2;
                                if (d2 < bd2_sq) { bd2_sq = d2; bk = kk; bcol = c; }
                            }
                        }
                    }
                    for (; ik < nk; ik++) {
                        Py_ssize_t k = active_k[ik];
                        const float *ak = alphas_f + k * px;
                        float aC0 = 0.0f, aC1 = 0.0f, aC2 = 0.0f;
                        for (Py_ssize_t p = p_start[k]; p < p_end[k]; p++) {
                            float al = ak[p]; aC0 += al*C0[p]; aC1 += al*C1[p]; aC2 += al*C2[p];
                        }
                        float b0 = avg0 - aC0*inv_px - r, b1 = avg1 - aC1*inv_px - g, b2 = avg2 - aC2*inv_px - b;
                        float cov = cov_f[k];
                        for (Py_ssize_t c = 0; c < 16; c++) {
                            if (!allowed[c]) continue;
                            float n0 = b0 + cov*dye_f[c*3], n1 = b1 + cov*dye_f[c*3+1], n2 = b2 + cov*dye_f[c*3+2];
                            float d2 = n0*n0 + n1*n1 + n2*n2;
                            if (d2 < bd2_sq) { bd2_sq = d2; bk = k; bcol = c; }
                        }
                    }
                    if (bk < 0) break;
                    if (cur_d - sqrtf(bd2_sq) >= mg) {
                        const float *ak = alphas_f + bk * px;
                        float d0 = dye_f[bcol*3], d1 = dye_f[bcol*3+1], d2 = dye_f[bcol*3+2];
                        float ns0 = 0.0f, ns1 = 0.0f, ns2 = 0.0f;
                        for (Py_ssize_t p = 0; p < px; p++) {
                            float al = ak[p], oma = 1.0f - al;
                            float c0 = C0[p]*oma + d0*al, c1 = C1[p]*oma + d1*al, c2 = C2[p]*oma + d2*al;
                            C0[p] = c0; C1[p] = c1; C2[p] = c2;
                            ns0 += c0; ns1 += c1; ns2 += c2;
                        }
                        avg0 = ns0 * inv_px; avg1 = ns1 * inv_px; avg2 = ns2 * inv_px;
                        cur_d = sqrtf((avg0-r)*(avg0-r) + (avg1-g)*(avg1-g) + (avg2-b)*(avg2-b));
                        u[bk] = 1;
                        out_k[slot * max_rounds + added] = (int32_t)bk;
                        out_c[slot * max_rounds + added] = (int32_t)bcol;
                        added++;
                    } else {
                        break;
                    }
                }

                if (added > 0) {
                    int ir = (int)lrintf(avg0), ig = (int)lrintf(avg1), ib = (int)lrintf(avg2);
                    ir = ir < 0 ? 0 : (ir > 255 ? 255 : ir);
                    ig = ig < 0 ? 0 : (ig > 255 ? 255 : ig);
                    ib = ib < 0 ? 0 : (ib > 255 ? 255 : ib);
                    out_rgb[slot * 3] = (uint8_t)ir;
                    out_rgb[slot * 3 + 1] = (uint8_t)ig;
                    out_rgb[slot * 3 + 2] = (uint8_t)ib;
                    pick_r = (double)ir; pick_g = (double)ig; pick_b = (double)ib;
                    if (px == 800) {
                        uint8_t *dst = out_tiles + slot * 600;
                        for (int ty = 0; ty < 20; ty++) {
                            int y0 = ty * 40, y1 = y0 + 20;
                            for (int tx = 0; tx < 10; tx++) {
                                int x0 = tx * 2, x1 = x0 + 1;
                                int tr = (int)lrintf(0.25f * (C0[y0+x0]+C0[y0+x1]+C0[y1+x0]+C0[y1+x1]));
                                int tg = (int)lrintf(0.25f * (C1[y0+x0]+C1[y0+x1]+C1[y1+x0]+C1[y1+x1]));
                                int tb = (int)lrintf(0.25f * (C2[y0+x0]+C2[y0+x1]+C2[y1+x0]+C2[y1+x1]));
                                int p = (ty * 10 + tx) * 3;
                                dst[p]   = (uint8_t)(tr < 0 ? 0 : (tr > 255 ? 255 : tr));
                                dst[p+1] = (uint8_t)(tg < 0 ? 0 : (tg > 255 ? 255 : tg));
                                dst[p+2] = (uint8_t)(tb < 0 ? 0 : (tb > 255 ? 255 : tb));
                            }
                        }
                    }
                }
            }
            out_len[slot] = added;

            double er = (r_d - pick_r) * strength;
            double eg = (g_d - pick_g) * strength;
            double eb = (b_d - pick_b) * strength;
            Py_ssize_t nx = x + step;
            if (nx >= 0 && nx < width) {
                Py_ssize_t p1 = (y * width + nx) * 3;
                work[p1] += er * (7.0/16.0); work[p1+1] += eg * (7.0/16.0); work[p1+2] += eb * (7.0/16.0);
            }
            if (y + 1 < height) {
                Py_ssize_t px_back = x - step;
                if (px_back >= 0 && px_back < width) {
                    Py_ssize_t p2 = ((y + 1) * width + px_back) * 3;
                    work[p2] += er * (3.0/16.0); work[p2+1] += eg * (3.0/16.0); work[p2+2] += eb * (3.0/16.0);
                }
                Py_ssize_t p3 = ((y + 1) * width + x) * 3;
                work[p3] += er * (5.0/16.0); work[p3+1] += eg * (5.0/16.0); work[p3+2] += eb * (5.0/16.0);
                if (nx >= 0 && nx < width) {
                    Py_ssize_t p4 = ((y + 1) * width + nx) * 3;
                    work[p4] += er * (1.0/16.0); work[p4+1] += eg * (1.0/16.0); work[p4+2] += eb * (1.0/16.0);
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    free(pal_r); free(pal_g); free(pal_b); free(pal_sq);
    free(alphas_f); free(cov_f); free(p_start); free(p_end); free(C); free(u);
    for (int i = 0; i < 15; i++) PyBuffer_Release(&bufs[i]);
    Py_RETURN_NONE;
}

static PyMethodDef NativeMethods[] = {
    {"dither_flat", py_dither_flat, METH_VARARGS, "Floyd-Steinberg dithering in C"},
    {"dither_layered", py_dither_layered, METH_VARARGS, "Floyd-Steinberg dithering with layer stacking in C"},
    {"stack_layers", py_stack_layers, METH_VARARGS, "Greedy pattern layer stacking in C"},
    {"average_layers_refine", py_average_layers_refine, METH_VARARGS, "Closest-average layer refinement in C"},
    {"top_k_min_f32", py_top_k_min_f32, METH_VARARGS, "Top-k smallest indices per row (float32)"},
    {"top_k_min_f64", py_top_k_min_f64, METH_VARARGS, "Top-k smallest indices per row (float64)"},
    {"nearest_and_topk_rgb", py_nearest_and_topk_rgb, METH_VARARGS, "Fused 3D RGB nearest + top-k in C"},
    {"wall_error_u8", py_wall_error_u8, METH_VARARGS, "Fast RMS wall error on uint8 arrays"},
    {"pack_long_array_be", py_pack_long_array_be, METH_VARARGS, "Pack Litematica bit array to big-endian bytes"},
    {"encode_varints", py_encode_varints, METH_VARARGS, "Encode uint32 array to Sponge varint bytes"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef nativemodule = {
    PyModuleDef_HEAD_INIT,
    "_native",
    "Compiled C acceleration kernels for i2bs",
    -1,
    NativeMethods,
    NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__native(void) {
    return PyModule_Create(&nativemodule);
}

/*
 * compare_accuracy.c  --  Floating-point accuracy comparison tool
 * ---------------------------------------------------------------------------
 * Every program accepts "--dump file", which writes NUM_SAMPLE_ROWS (=64)
 * evenly spaced rows of its result C (converted to double).  This tool reads
 * any number of such dumps, rebuilds the SAME rows in 80-bit long double
 * (64-bit mantissa, ~2^11 times more precise than double) directly from the
 * deterministic generator, and reports for each dump:
 *
 *   fro_rel   = ||C - C_ref||_F / ||C_ref||_F          (normwise error)
 *   max_abs   = max |C_ij - C_ref,ij|
 *   max_scaled= max |C_ij - C_ref,ij| / sum_k |a_ik b_kj|
 *               (componentwise error in units of the a-priori bound; the
 *                classical bound is gamma_N = N u)
 *   identical = % of entries that are bit-for-bit equal to the dump whose
 *               tag is "seq" with the same N and precision
 *
 * For float dumps the reference is computed from the float-rounded inputs
 * (arithmetic error only) AND from the exact double inputs (total error
 * including the rounding of the input data); both are reported.
 *
 * Build : gcc -O2 -fopenmp -o compare_accuracy compare_accuracy.c -lm
 * Run   : ./compare_accuracy dump1.bin dump2.bin ...
 */
#define _GNU_SOURCE
#include "common.h"

typedef struct {
    char   path[512];
    char   tag[33];
    int    N, size;     /* size = sizeof(real) of the producing program */
    double *rows;       /* NUM_SAMPLE_ROWS x N                          */
} dump_t;

static int load_dump(const char *path, dump_t *d)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return -1; }
    int hdr[2];
    char tag[32];
    if (fread(hdr, sizeof(int), 2, f) != 2 || fread(tag, 1, 32, f) != 32) { fclose(f); return -1; }
    d->N = hdr[0]; d->size = hdr[1];
    memcpy(d->tag, tag, 32); d->tag[32] = 0;
    snprintf(d->path, sizeof d->path, "%s", path);
    size_t n = (size_t)NUM_SAMPLE_ROWS * d->N;
    d->rows = (double *)malloc(n * sizeof(double));
    if (fread(d->rows, sizeof(double), n, f) != n) { fclose(f); return -1; }
    fclose(f);
    return 0;
}

/* Reference rows in long double; float_inputs=1 rounds a,b to float first.
 * ref[] = exact-ish value, absum[] = sum |a b| (for the scaled error).    */
static void build_reference(int N, int float_inputs, long double *ref, long double *absum)
{
    #pragma omp parallel for schedule(dynamic, 1)
    for (int s = 0; s < NUM_SAMPLE_ROWS; s++) {
        int i = sample_row(s, N);
        long double *acc = &ref[(size_t)s * N], *aab = &absum[(size_t)s * N];
        for (int j = 0; j < N; j++) { acc[j] = 0.0L; aab[j] = 0.0L; }
        for (int k = 0; k < N; k++) {
            long double a = float_inputs ? (long double)(float)gen_value(0, i, k)
                                         : (long double)gen_value(0, i, k);
            for (int j = 0; j < N; j++) {
                long double b = float_inputs ? (long double)(float)gen_value(1, k, j)
                                             : (long double)gen_value(1, k, j);
                acc[j] += a * b;
                aab[j] += fabsl(a * b);
            }
        }
    }
}

static void errors(const dump_t *d, const long double *ref, const long double *absum,
                   double *fro_rel, double *max_abs, double *max_scaled)
{
    long double num = 0, den = 0;
    double ma = 0, ms = 0;
    for (size_t t = 0; t < (size_t)NUM_SAMPLE_ROWS * d->N; t++) {
        long double e = (long double)d->rows[t] - ref[t];
        num += e * e; den += ref[t] * ref[t];
        double ae = fabs((double)e);
        if (ae > ma) ma = ae;
        double sc = (double)(fabsl(e) / absum[t]);
        if (sc > ms) ms = sc;
    }
    *fro_rel = (double)sqrtl(num / den);
    *max_abs = ma; *max_scaled = ms;
}

int main(int argc, char *argv[])
{
    if (argc < 2) { fprintf(stderr, "usage: %s dump1.bin [dump2.bin ...]\n", argv[0]); return 1; }
    int nd = argc - 1;
    dump_t *d = (dump_t *)calloc(nd, sizeof(dump_t));
    for (int a = 0; a < nd; a++)
        if (load_dump(argv[a + 1], &d[a])) { fprintf(stderr, "cannot read %s\n", argv[a + 1]); return 1; }

    printf("ACCHDR,tag,precision,N,fro_rel,max_abs,max_scaled,gammaN,identical_to_seq_pct,fro_rel_vs_double_inputs\n");
    int *done = (int *)calloc(nd, sizeof(int));
    for (int a = 0; a < nd; a++) {
        if (done[a]) continue;
        int N = d[a].N;
        size_t n = (size_t)NUM_SAMPLE_ROWS * N;
        long double *ref_d = (long double *)malloc(n * sizeof(long double));
        long double *abs_d = (long double *)malloc(n * sizeof(long double));
        long double *ref_f = NULL, *abs_f = NULL;
        build_reference(N, 0, ref_d, abs_d);
        for (int b = a; b < nd; b++) {
            if (d[b].N != N) continue;
            done[b] = 1;
            const int is_float = d[b].size == 4;
            if (is_float && !ref_f) {
                ref_f = (long double *)malloc(n * sizeof(long double));
                abs_f = (long double *)malloc(n * sizeof(long double));
                build_reference(N, 1, ref_f, abs_f);
            }
            double fr, ma, ms, fr_total = 0, ma2, ms2;
            if (is_float) {
                errors(&d[b], ref_f, abs_f, &fr, &ma, &ms);
                errors(&d[b], ref_d, abs_d, &fr_total, &ma2, &ms2);
            } else {
                errors(&d[b], ref_d, abs_d, &fr, &ma, &ms);
                fr_total = fr;
            }
            /* bitwise comparison with the sequential dump of same N/precision */
            double ident = -1;
            for (int c = 0; c < nd; c++)
                if (d[c].N == N && d[c].size == d[b].size && !strcmp(d[c].tag, "seq")) {
                    size_t same = 0;
                    for (size_t t = 0; t < n; t++) same += d[c].rows[t] == d[b].rows[t];
                    ident = 100.0 * same / n;
                    break;
                }
            double u = is_float ? 5.9604644775390625e-08 : 1.1102230246251565e-16;
            printf("%-18s %-6s N=%-6d fro_rel=%.3e max_abs=%.3e max_scaled=%.3e (gamma_N=%.2e) identical_to_seq=%6.2f%%\n",
                   d[b].tag, is_float ? "float" : "double", N, fr, ma, ms, N * u, ident);
            printf("ACC,%s,%s,%d,%.6e,%.6e,%.6e,%.6e,%.4f,%.6e\n", d[b].tag,
                   is_float ? "float" : "double", N, fr, ma, ms, N * u, ident, fr_total);
        }
        free(ref_d); free(abs_d); free(ref_f); free(abs_f);
    }
    for (int a = 0; a < nd; a++) free(d[a].rows);
    free(d); free(done);
    return 0;
}

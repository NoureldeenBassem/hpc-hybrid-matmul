/*
 * compare_accuracy.c  --  Floating-point accuracy comparison
 * ----------------------------------------------------------------------------
 * Every program can save 64 sample rows of C to a file (last argument).
 * This tool reads those files, rebuilds the same rows in 80-bit long double
 * (more precise than double) from the input generator, and prints for each:
 *
 *   normwise error   ||C - C_ref|| / ||C_ref||        (Frobenius norm)
 *   max scaled error max |C_ij - ref_ij| / sum_k |a_ik * b_kj|
 *   identical        % of entries bit-for-bit equal to the FIRST file given
 *                    (give the sequential file first)
 *
 * Build: gcc -O2 -o compare_accuracy compare_accuracy.c -lm
 * Run  : ./compare_accuracy seq.bin omp.bin mpi.bin cuda.bin ...
 */
#include "common.h"

typedef struct {
    char name[33];
    int n, size;               /* size = 8 for double, 4 for float */
    double *rows;              /* 64 x n values                    */
} sample_t;

/* read one sample file */
static int load(const char *file, sample_t *s)
{
    FILE *f = fopen(file, "rb");
    if (!f) { perror(file); return 0; }
    int header[2];
    if (fread(header, sizeof(int), 2, f) != 2 || fread(s->name, 1, 32, f) != 32) { fclose(f); return 0; }
    s->name[32] = 0;
    s->n = header[0];
    s->size = header[1];
    size_t count = (size_t)SAMPLE_ROWS * s->n;
    s->rows = (double *)malloc(count * sizeof(double));
    int ok = fread(s->rows, sizeof(double), count, f) == count;
    fclose(f);
    return ok;
}

int main(int argc, char *argv[])
{
    if (argc < 2) { printf("usage: %s file1.bin file2.bin ...\n", argv[0]); return 1; }

    sample_t first = {0};
    printf("%-18s %-7s %6s  %-14s %-14s %s\n", "version", "type", "n", "normwise", "max scaled", "identical");

    for (int f = 1; f < argc; f++) {
        sample_t s;
        if (!load(argv[f], &s)) continue;
        int n = s.n, is_float = (s.size == 4);
        double num = 0, den = 0, max_scaled = 0;
        long same = 0, total = 0;

        for (int r = 0; r < SAMPLE_ROWS; r++) {
            int i = sample_row(r, n);
            for (int j = 0; j < n; j++) {
                /* reference value in long double, from the same (rounded) inputs */
                long double ref = 0, abs_sum = 0;
                for (int k = 0; k < n; k++) {
                    long double a = gen_value(0, i, k), b = gen_value(1, k, j);
                    if (is_float) { a = (float)a; b = (float)b; }
                    ref += a * b;
                    abs_sum += fabsl(a * b);
                }
                double c = s.rows[(size_t)r * n + j];
                long double diff = c - ref;
                num += (double)(diff * diff);
                den += (double)(ref * ref);
                double scaled = (double)(fabsl(diff) / abs_sum);
                if (scaled > max_scaled) max_scaled = scaled;
                if (first.rows && first.n == n && first.size == s.size) {
                    same += (c == first.rows[(size_t)r * n + j]);
                    total++;
                }
            }
        }
        printf("%-18s %-7s %6d  %-14.3e %-14.3e ", s.name, is_float ? "float" : "double",
               n, sqrt(num / den), max_scaled);
        if (f == 1)     printf("(reference)\n");
        else if (total) printf("%.1f %%\n", 100.0 * same / total);
        else            printf("-\n");
        if (f == 1) first = s;
    }
    return 0;
}

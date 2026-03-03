#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#include <sys/resource.h>

#define N 2000   // EXTREME but safe-ish for 8GB RAM

double **A, **B, **C;
int THREADS;

typedef struct {
    int start_row;
    int end_row;
} ThreadData;

void allocate_matrix(double ***M) {
    *M = aligned_alloc(64, N * sizeof(double *));
    for (int i = 0; i < N; i++)
        (*M)[i] = aligned_alloc(64, N * sizeof(double));
}

void init_matrices() {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            A[i][j] = rand() % 10;
            B[i][j] = rand() % 10;
            C[i][j] = 0;
        }
}

void* multiply(void* arg) {
    ThreadData* data = (ThreadData*)arg;

    for (int i = data->start_row; i < data->end_row; i++) {
        for (int j = 0; j < N; j++) {
            double sum = 0;
            for (int k = 0; k < N; k++) {
                sum += A[i][k] * B[k][j];
            }
            C[i][j] = sum;
        }
    }
    return NULL;
}

int main() {

    THREADS = sysconf(_SC_NPROCESSORS_ONLN);
    printf("Using %d threads\n", THREADS);

    allocate_matrix(&A);
    allocate_matrix(&B);
    allocate_matrix(&C);

    init_matrices();

    pthread_t threads[THREADS];
    ThreadData thread_data[THREADS];

    int rows_per_thread = N / THREADS;

    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);

    for (int t = 0; t < THREADS; t++) {
        thread_data[t].start_row = t * rows_per_thread;
        thread_data[t].end_row = (t == THREADS - 1) ? N : (t + 1) * rows_per_thread;

        pthread_create(&threads[t], NULL, multiply, &thread_data[t]);
    }

    for (int t = 0; t < THREADS; t++)
        pthread_join(threads[t], NULL);

    clock_gettime(CLOCK_MONOTONIC, &end);

    double time_taken =
        (end.tv_sec - start.tv_sec) +
        (end.tv_nsec - start.tv_nsec) / 1e9;

    double gflops = (2.0 * N * N * N) / (time_taken * 1e9);

    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);

    printf("\nMatrix size: %d x %d\n", N, N);
    printf("Execution time: %.4f seconds\n", time_taken);
    printf("GFLOPS: %.2f\n", gflops);
    printf("Max RAM used: %ld KB\n", usage.ru_maxrss);

    return 0;
}

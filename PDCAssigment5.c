#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main(int argc, char* argv[]) {
    int rank, size;
    const long long N = 10000000LL;  // Vector size (10,000,000)
    double *A = NULL;
    double local_sum = 0.0, global_sum = 0.0;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Prepare counts and displacements for Scatterv
    int *counts = (int*)malloc(size * sizeof(int));
    int *displs = (int*)malloc(size * sizeof(int));
    if (!counts || !displs) {
        if (rank == 0) fprintf(stderr, "Allocation failed for counts/displs\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    long long base = N / size;
    int remainder = (int)(N % size);
    // fill counts and displs (in elements)
    long long offset = 0;
    for (int i = 0; i < size; i++) {
        counts[i] = (int)(base + (i < remainder ? 1 : 0));
        displs[i] = (int)offset;
        offset += counts[i];
    }

    // Allocate local array
    double *local_A = (double*)malloc((size_t)counts[rank] * sizeof(double));
    if (!local_A) {
        fprintf(stderr, "Rank %d: malloc failed for local_A\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    // Initialize vector only on root
    if (rank == 0) {
        A = (double*)malloc((size_t)N * sizeof(double));
        if (!A) {
            fprintf(stderr, "Root: malloc failed for A\n");
            MPI_Abort(MPI_COMM_WORLD, 3);
        }
        for (long long i = 0; i < N; i++) A[i] = (double)(i + 1);
    }

    // Ensure all processes are ready, then scatter
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Scatterv(
        A,          // sendbuf (root)
        counts,     // sendcounts (root)
        displs,     // displacements (root)
        MPI_DOUBLE, // sendtype
        local_A,    // recvbuf (each)
        counts[rank], // recvcount
        MPI_DOUBLE, // recvtype
        0,          // root
        MPI_COMM_WORLD
    );

    // start timing local computation (after data is received)
    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();

    // Local computation: partial sum
    local_sum = 0.0;
    for (int i = 0; i < counts[rank]; i++) local_sum += local_A[i];

    // Reduction to compute global sum at root
    MPI_Reduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double end_time = MPI_Wtime();

    if (rank == 0) {
        double expected = (double)N * (double)(N + 1) / 2.0;
        printf("Processes: %d\n", size);
        printf("Computed total sum (MPI_Reduce): %.0f\n", global_sum);
        printf("Expected sum (formula)         : %.0f\n", expected);
        printf("Match: %s\n", (fabs(global_sum - expected) < 1e-6) ? "YES" : "NO");
        printf("Parallel part execution time   : %.6f seconds\n", end_time - start_time);
    }

    // cleanup
    free(local_A);
    if (rank == 0) free(A);
    free(counts);
    free(displs);

    MPI_Finalize();
    return 0;
}

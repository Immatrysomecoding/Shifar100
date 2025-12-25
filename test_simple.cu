#include <stdio.h>

__global__ void add_one(float* data, int n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        data[idx] = data[idx] + 1.0f;
    }
}

int main() {
    const int N = 5;
    float h_data[N] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    float *d_data;
    
    printf("Before: ");
    for(int i = 0; i < N; i++) printf("%.1f ", h_data[i]);
    printf("\n");
    
    cudaMalloc(&d_data, N * sizeof(float));
    cudaMemcpy(d_data, h_data, N * sizeof(float), cudaMemcpyHostToDevice);
    
    add_one<<<1, N>>>(d_data, N);
    cudaDeviceSynchronize();
    
    cudaMemcpy(h_data, d_data, N * sizeof(float), cudaMemcpyDeviceToHost);
    
    printf("After:  ");
    for(int i = 0; i < N; i++) printf("%.1f ", h_data[i]);
    printf("\n");
    
    cudaFree(d_data);
    return 0;
}

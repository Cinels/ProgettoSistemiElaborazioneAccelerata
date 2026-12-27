#include <cuda_runtime.h>
#include "device_launch_parameters.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "attention_cpu.h"


__constant__ float d_fattore_scaling;
__constant__ int d_N;
__constant__ int d_dk;

double cpuSecond(void) {
	struct timespec ts;
	timespec_get(&ts, TIME_UTC);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;   // secondi, con i decimali
}

// Error checking macro
#define CHECK(call) \
{ \
    const cudaError_t error = call; \
    if (error != cudaSuccess) \
    { \
        fprintf(stderr, "Error: %s:%d, ", __FILE__, __LINE__); \
        fprintf(stderr, "code: %d, reason: %s\n", error, cudaGetErrorString(error)); \
        exit(1); \
    } \
}


__global__ void calcola_QKT_e_scaling(float* dQ, float* dK,float *dQKT)
{
	
	int ix = threadIdx.x + blockIdx.x * blockDim.x;
	int iy = threadIdx.y + blockIdx.y * blockDim.y;

	
	// invece di fare prodotto scalare righe (di Q) per colonne (di K^T)
	// 
	// possiamo fare il prodotto scalare righe (di Q) per righe (di K)

	//ix(j) e iy(i) sono gli indici dell'elemento di S ----> S_ij (S_yx)

	float prodotto_scalare=0.0;

	if (ix < d_N && iy < d_N)
	{
		for (int z=0; z<d_dk; z++) 
			prodotto_scalare += *(dQ+ iy*d_dk + z) * *(dK + ix*d_dk + z)* d_fattore_scaling;
		
		*(dQKT + iy*d_N + ix) = prodotto_scalare;
	}
	
}

__global__ void calcola_softmax(float* dQKT, float* dS)
{
	int ix = threadIdx.x + blockIdx.x * blockDim.x;
	int iy = threadIdx.y + blockIdx.y * blockDim.y;

	if (ix<d_N && iy<d_N)
	{
		float max_riga = *(dQKT+iy*d_N);
		float denominatore_riga = 0.0;

		for(int i = 1; i < d_N;i++)
		{
			if (max_riga < *(dQKT + iy * d_N + i)) max_riga = *(dQKT + iy * d_N + i);
		}

		for (int i=0; i<d_N;i++)
		{
			denominatore_riga +=expf( (*(dQKT + iy * d_N + i)-max_riga));
		}
		
		*(dS + iy * d_N + ix) = expf(*(dQKT + iy * d_N + ix) - max_riga) / denominatore_riga;
	}
}

__global__ void calcola_O(float *dS,float *dV, float* dO) // S(NxN) x V(Nxdk) = O(Nxdk)
{
	int ix = threadIdx.x + blockIdx.x * blockDim.x;
	int iy = threadIdx.y + blockIdx.y * blockDim.y;

	if (ix < d_dk && iy < d_N)
	{
		float prodotto_scalare = 0.0;

		for (int i=0; i<d_N; i++)
		{
			prodotto_scalare += *(dS+ i + iy * d_N ) * *(dV + ix + d_dk * i) ;
		}

		*(dO + iy * d_dk + ix) = prodotto_scalare;
	}
}


int main(int argc , char *argv[])
{
    //kernel.cu blockSizeX blockSizeY N
	if (argc != 4)
	{
		printf("Error. Usage: /kernel.cu blockSizeX blockSizeY N\n");
		return 1;
	}

	int blockSizeX = atoi(argv[1]);
	int blockSizeY = atoi(argv[2]);
	int N = atoi(argv[3]); // N è il numero di righe della matrice

	int dk = 64;

	printf("[+][+][+] Dimensioni matrice: N==%d dk==%d [+][+][+]\n\n[+][+][+] Dimensione blocchi: blockSizeX==%d blockSizeY==%d [+][+][+]\n\n", N, dk, blockSizeX, blockSizeY);

	float *Q = (float*)malloc(N * dk * sizeof(float));
	float *K = (float*)malloc(N * dk * sizeof(float));
	float *V = (float*)malloc(N * dk * sizeof(float));
	float *S = (float*)malloc(N * N * sizeof(float));
	float *h_O = (float*)malloc(N * dk * sizeof(float));
	float *O = (float*)malloc(N * dk * sizeof(float));

	srand(42);

	for (int i = 0; i < dk * N; i++)		//riempimento array con valori tra -1 e 1
	{
		*(Q + i) = -1 + 2 * ((float)rand() / RAND_MAX);
		*(K + i) = -1 + 2 * ((float)rand() / RAND_MAX);
		*(V + i) = -1 + 2 * ((float)rand() / RAND_MAX);
	}
	float h_fattore_scaling = 1 / sqrt((float)dk);

	cudaMemcpyToSymbol(d_fattore_scaling, &h_fattore_scaling, sizeof(float));
	cudaMemcpyToSymbol(d_N, &N, sizeof(float));
	cudaMemcpyToSymbol(d_dk, &dk, sizeof(float));

	float * dQ, * dK, * dV, *dQKT ,*dS, *dO;

	int matrixSize_QKVO = dk * N;
	int matrixSize_S = N * N;

	size_t size_QKVO = matrixSize_QKVO * sizeof(float);
	size_t size_S = matrixSize_S * sizeof(float);

	CHECK(cudaMalloc((float**)&dQ, size_QKVO));
	CHECK(cudaMalloc((float**)&dK, size_QKVO));
	CHECK(cudaMalloc((float**)&dV, size_QKVO)); 

	CHECK(cudaMalloc((float**)&dQKT, size_S));
	CHECK(cudaMalloc((float**)&dS, size_S));
	CHECK(cudaMalloc((float**)&dO, size_QKVO));

	CHECK(cudaMemcpy(dQ, Q, size_QKVO, cudaMemcpyHostToDevice));
	CHECK(cudaMemcpy(dK, K, size_QKVO, cudaMemcpyHostToDevice));
	CHECK(cudaMemcpy(dV, V, size_QKVO, cudaMemcpyHostToDevice));


	int dataSizeX = N, dataSizeY = N;


	dim3 blockDim(blockSizeX, blockSizeY);
	dim3 gridDim((dataSizeX + blockSizeX - 1)/ blockSizeX, (dataSizeY + blockSizeY - 1) / blockSizeY);

	printf("\n--------------GPU--------------\n\n");

	double t0 = cpuSecond();
	calcola_QKT_e_scaling << <gridDim, blockDim >> > (dQ,dK,dQKT);
	CHECK(cudaGetLastError());
	CHECK(cudaDeviceSynchronize());
	double t_esecuzione_kernel = cpuSecond() - t0;
	printf("Tempo di esecuzione K1 [calcola_QKT_e_scaling]: %f\n\n",t_esecuzione_kernel);

	t0 = cpuSecond();
	calcola_softmax << < gridDim, blockDim >> > (dQKT,dS);
	CHECK(cudaGetLastError());
	CHECK(cudaDeviceSynchronize());
	t_esecuzione_kernel = cpuSecond() - t0;
	printf("Tempo di esecuzione K2 [calcola_softmax]: %f\n\n", t_esecuzione_kernel);

	dataSizeX = dk;
	gridDim=dim3((dataSizeX + blockSizeX - 1) / blockSizeX, (dataSizeY + blockSizeY - 1) / blockSizeY);

	t0 = cpuSecond();
	calcola_O << <gridDim, blockDim >> >(dS,dV,dO);
	CHECK(cudaGetLastError());
	CHECK(cudaDeviceSynchronize());
	t_esecuzione_kernel = cpuSecond() - t0;
	printf("Tempo di esecuzione K3 [calcola_O]: %f\n\n\n", t_esecuzione_kernel);

	CHECK(cudaMemcpy(h_O, dO, size_QKVO, cudaMemcpyDeviceToHost)); //h_O è il puntatore che ospita il risultato del calcolo fatto su GPU

	attention_cpu(Q,K,V,S,O,N, dk); //O è il puntatore che ospita il risultato del calcolo fatto su CPU

	int match = 1;
	for (int i=0; i<N*dk && match==1;i++)
	{
		if (fabsf(*(O + i) - *(h_O + i)) > 1e-4f) {
			printf("i=%d  CPU=%f  GPU=%f\n", i, *(O + i), *(h_O + i));
			match = 0;
		}
			
	}

	if (match == 1) printf("\n\n[V][V][V] I risultati dei calcoli fatti su CPU e su GPU combaciano. [V][V][V]\n\n");
	else printf("\n\n[!][!][!] I risultati dei calcoli fatti su CPU e su GPU NON combaciano. [!][!][!]\n\n");

	free(Q); 
	free(K); 
	free(V); 
	free(S); 
	free(O); 

	free(h_O);

	CHECK(cudaFree(dQ)); 
	CHECK(cudaFree(dK)); 
	CHECK(cudaFree(dQKT)); 
	CHECK(cudaFree(dV)); 
	CHECK(cudaFree(dS)); 
	CHECK(cudaFree(dO));


    return 0;
}















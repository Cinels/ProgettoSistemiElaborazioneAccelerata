#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <time.h>

#include "attention_cpu.h"

double cpuSecond(void) {
	struct timespec ts;
	timespec_get(&ts, TIME_UTC);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;   // secondi, con i decimali
}

float massimo(float *riga, int dim)
{
	float max = *(riga);

	for (int i = 1; i < dim; i++) if (*(riga + i) > max) max = *(riga + i);

	return max;
}

void attention_cpu(float* Q, float* K, float* V, float* S, float* O,int N,int dk)
{

	printf("--------------CPU--------------\n",N,dk);

	double t0 = cpuSecond();

	float fattore_di_scaling = 1 / sqrt((float)dk);

	//-------------------------------------------------------------------------------------------------------

	
	//PRIMO STEP: PRODOTTO RIGHE PER COLONNE TRA Q(Nxdk) E K^T(dkxN) E SCALING
	

	for (int i=0; i<N; i++)
	{
		for (int j=0;j<N;j++)
		{
			float prod_scalare = 0.0;
			for (int k=0;k<dk;k++)
			{
				prod_scalare += *(Q+i*dk+k) * *(K+j*dk+k);
			}
			*(S + i * N + j) = prod_scalare * fattore_di_scaling;
		}
		
	}

	double t1 = cpuSecond();
	

	//-------------------------------------------------------------------------------------------------------

	//SECONDO STEP: SOFTMAX 
	

	for (int i=0;i<N;i++)
	{
		float denominatore_riga = 0.0f;

		float max_riga = massimo(S+i*N,N);
		
		for (int j = 0;j < N;j++) denominatore_riga += expf(*(S + i * N + j)-max_riga);

		for (int j=0;j<N;j++) *(S + i * N + j) = expf(*(S + i * N + j)-max_riga)/denominatore_riga;
	}

	double t2 = cpuSecond();

	//TERZO STEP
	//MOLTIPLICAZIONE PER V(Nxdk)
	//S(NxN) x V(Nxdk) = O(Nxdk)


	for (int i=0; i<N; i++)
	{
		for (int k=0; k<dk;k++)
		{
			float prod_vettoriale = 0.0f;
			for (int j=0;j<N;j++)
			{
				prod_vettoriale += *(S + i * N + j) * *(V + j*dk + k);
			}
			*(O + i*dk + k) = prod_vettoriale;
		}
	}

	double t3 = cpuSecond();


	printf("\n[t0-t1] -> QK^T/sqrt(dk): %f\n", t1 - t0);

	printf("\n[t1-t2] -> Softmax: %f \n", t2 - t1);

	printf("\n[t2-t3] -> SV=O: %f \n", t3 - t2);


}
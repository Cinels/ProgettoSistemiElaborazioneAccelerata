
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

	void attention_cpu(float *Q, float *K, float *V, float *S, float *O, int N, int dk);

#ifdef __cplusplus
}
#endif#pragma once

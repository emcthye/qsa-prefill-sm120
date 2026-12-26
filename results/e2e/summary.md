# Server runs

61 users at once, 126,000-token prompts, 4,096 output tokens each. Mean over the runs [lowest to highest run].

| sparse attention kernel | runs | output tok/s | TTFT median, s | TTFT P99, s | TPOT median, ms | TPOT P99, ms | 1-user TTFT, s |
|---|---|---|---|---|---|---|---|
| vLLM default | 3 | 440.3 [439.5 to 441.3] | 175.8 [175.7 to 175.9] | 343.6 [343.0 to 344.3] | 92.6 [92.3 to 92.8] | 127.5 [127.3 to 127.9] | 5.45 [5.44 to 5.46] |
| vLLM kernel, best settings | 3 | 460.5 [459.0 to 463.5] | 161.3 [160.9 to 161.6] | 315.9 [315.7 to 316.0] | 90.0 [89.3 to 90.3] | 121.4 [120.8 to 121.7] | 5.05 [4.94 to 5.17] |
| vLLM PR 75862, best settings | 3 | 467.2 [464.2 to 472.1] | 158.7 [157.4 to 159.7] | 311.1 [308.8 to 312.4] | 88.8 [87.9 to 89.3] | 119.8 [118.7 to 120.3] | 4.87 [4.84 to 4.91] |
| B20p | 3 | 490.4 [487.0 to 495.8] | 146.5 [145.4 to 147.1] | 287.9 [285.6 to 289.3] | 85.6 [84.6 to 86.2] | 113.8 [112.6 to 114.4] | 4.53 [4.49 to 4.60] |

## B20p against each kernel (means)

| compared with | output tok/s | TTFT median, s | TTFT P99, s | TPOT median, ms | TPOT P99, ms | 1-user TTFT, s |
|---|---|---|---|---|---|---|
| vLLM default | +11.4% | -16.7% | -16.2% | -7.5% | -10.7% | -16.9% |
| vLLM kernel, best settings | +6.5% | -9.2% | -8.9% | -4.8% | -6.2% | -10.3% |
| vLLM PR 75862, best settings | +5.0% | -7.7% | -7.5% | -3.6% | -5.0% | -7.1% |

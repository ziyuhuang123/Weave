# Unseen-shape selection (no calibration for these shapes)

## b200 (fp8xfp4, EP4)

### Kimi-K3 E896 K16 H7168 I3072
| S | routing | hw pick | pred µs | runner-up | margin |
|---|---|---|---|---|---|
| 512 | uniform | bm64+dw8+rp2048 | 1290.5 | bm128+dw8+rp2048 | 0.0% |
| 512 | zipf:1.2 | bm240 | 1117.2 | bm240asym | 0.0% |
| 2048 | uniform | bm64+dw8+rp2048 | 1321.0 | bm128+dw8+rp2048 | 0.0% |
| 2048 | zipf:1.2 | bm240 | 1454.7 | bm240asym | 0.0% |
| 8192 | uniform | bm192 | 1657.5 | bm240 | 0.0% |
| 8192 | zipf:1.2 | bm240 | 2462.2 | bm240asym | 0.0% |

### Qwen3-235B E128 K8 H4096 I1536
| S | routing | hw pick | pred µs | runner-up | margin |
|---|---|---|---|---|---|
| 512 | uniform | bm64+dw8+rp2048 | 89.1 | bm128+dw8+rp2048 | 0.0% |
| 512 | zipf:1.2 | bm240 | 92.9 | bm240asym | 0.0% |
| 2048 | uniform | bm192+dw8+rp2048 | 124.0 | bm192+dw8+rp2048+d128 | 0.0% |
| 2048 | zipf:1.2 | bm240 | 155.0 | bm240asym | 0.0% |
| 8192 | uniform | bm192+dw8+rp2048 | 354.2 | bm192+dw8+rp2048+d128 | 0.0% |
| 8192 | zipf:1.2 | bm240+dw8+rp2048 | 423.1 | bm240+dw8 | 0.0% |

## h20 (fp8xfp8, EP8)

### Kimi-K3 E896 K16 H7168 I3072
| S | routing | hw pick | pred µs | runner-up | margin |
|---|---|---|---|---|---|
| 512 | uniform | h32 | 2063.2 | h32x64 | 13.5% |
| 512 | zipf:1.2 | h32 | 2361.1 | h32x64 | 7.8% |
| 2048 | uniform | h64 | 3108.5 | h64+comm | 0.0% |
| 2048 | zipf:1.2 | h32 | 5881.8 | h32x64 | 0.1% |
| 8192 | uniform | h64 | 9418.9 | h64+comm | 0.0% |
| 8192 | zipf:1.2 | h64 | 14221.3 | h64+comm | 0.0% |

### Qwen3-235B E128 K8 H4096 I1536
| S | routing | hw pick | pred µs | runner-up | margin |
|---|---|---|---|---|---|
| 512 | uniform | h64 | 198.7 | h64+comm | 0.0% |
| 512 | zipf:1.2 | h32 | 291.9 | h32x64 | 0.3% |
| 2048 | uniform | h64 | 454.6 | h64+comm | 0.0% |
| 2048 | zipf:1.2 | h64 | 685.0 | h64+comm | 0.0% |
| 8192 | uniform | h64 | 1387.7 | h64+comm | 0.0% |
| 8192 | zipf:1.2 | h64 | 2006.2 | h64+comm | 0.0% |

## b300_fp8 (fp8xfp4, EP4)

### Kimi-K3 E896 K16 H7168 I3072
| S | routing | hw pick | pred µs | runner-up | margin |
|---|---|---|---|---|---|
| 512 | uniform | bm32 | 1372.8 | bm64 | 0.0% |
| 512 | zipf:1.2 | bm128 | 1214.4 | bm128+rp2048 | 0.0% |
| 2048 | uniform | bm64 | 1376.0 | bm80 | 0.0% |
| 2048 | zipf:1.2 | bm128 | 1669.9 | bm128+rp2048 | 0.0% |
| 8192 | uniform | bm192 | 1724.9 | bm192+rp2048 | 0.0% |
| 8192 | zipf:1.2 | bm240 | 2956.3 | bm240+rp2048 | 0.0% |

### Qwen3-235B E128 K8 H4096 I1536
| S | routing | hw pick | pred µs | runner-up | margin |
|---|---|---|---|---|---|
| 512 | uniform | bm64 | 102.8 | bm80 | 0.0% |
| 512 | zipf:1.2 | bm128 | 108.8 | bm128+rp2048 | 0.0% |
| 2048 | uniform | bm192 | 140.6 | bm192+rp2048 | 0.0% |
| 2048 | zipf:1.2 | bm240 | 173.7 | bm240+rp2048 | 0.0% |
| 8192 | uniform | bm192 | 393.4 | bm192+rp2048 | 0.0% |
| 8192 | zipf:1.2 | bm240 | 468.7 | bm240+rp2048 | 0.0% |

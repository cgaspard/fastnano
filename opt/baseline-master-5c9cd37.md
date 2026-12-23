| model                          |       size |     params | backend    | threads | n_batch | n_ubatch |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | ------: | -------: | --: | --------------: | -------------------: |
| nemochonk ?B MXFP4 MoE         |  51.37 GiB |    98.49 B | MTL,BLAS   |       6 |    4096 |      512 |   1 |          pp4096 |      1084.75 ± 20.81 |
| nemochonk ?B MXFP4 MoE         |  51.37 GiB |    98.49 B | MTL,BLAS   |       6 |    4096 |     2048 |   1 |          pp4096 |      1123.69 ± 10.02 |
| nemochonk ?B MXFP4 MoE         |  51.37 GiB |    98.49 B | MTL,BLAS   |       6 |    4096 |     4096 |   1 |          pp4096 |      1110.59 ± 12.44 |

build: 5c9cd37 (165)
build: 5c9cd37 (165)
| nemochonk ?B MXFP4 MoE         |  51.37 GiB |    98.49 B | MTL,BLAS   |       6 |     2048 |   1 |           tg128 |        39.85 ± 32.19 |
| nemochonk ?B MXFP4 MoE         |  51.37 GiB |    98.49 B | MTL,BLAS   |       6 |     2048 |   1 |           pp512 |       1112.28 ± 3.95 |
| nemochonk ?B MXFP4 MoE         |  51.37 GiB |    98.49 B | MTL,BLAS   |       6 |     2048 |   1 |    tg64 @ d8192 |         57.55 ± 0.14 |

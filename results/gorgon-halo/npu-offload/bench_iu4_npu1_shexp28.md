| model                          |       size |     params | backend    | ngl | n_ubatch |  fa |         lm | rq4k |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | -------: | --: | ---------: | ---: | --------------: | -------------------: |
| nemochonk ?B MXFP4 MoE         |  49.70 GiB |    95.19 B | ROCm       |  99 |     2048 |   1 |       none |    1 |          pp4096 |       1265.73 ± 2.88 |
| nemochonk ?B MXFP4 MoE         |  49.70 GiB |    95.19 B | ROCm       |  99 |     2048 |   1 |       none |    1 |         pp16384 |       1292.13 ± 0.78 |

build: unknown (0)

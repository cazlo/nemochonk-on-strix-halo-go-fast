| model                          |       size |     params | backend    | ngl | n_ubatch |  fa |         lm | rq4k |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | -------: | --: | ---------: | ---: | --------------: | -------------------: |
| nemochonk ?B MXFP4 MoE         |  49.70 GiB |    95.19 B | ROCm       |  99 |     2048 |   1 |       none |    1 |          pp4096 |       1294.55 ± 0.48 |
| nemochonk ?B MXFP4 MoE         |  49.70 GiB |    95.19 B | ROCm       |  99 |     2048 |   1 |       none |    1 |         pp16384 |       1285.50 ± 0.87 |

build: unknown (0)

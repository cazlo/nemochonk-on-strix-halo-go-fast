| model                          |       size |     params | backend    | ngl | n_ubatch |  fa |         lm | rq4k |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | -------: | --: | ---------: | ---: | --------------: | -------------------: |
| nemochonk ?B MXFP4 MoE         |  49.70 GiB |    95.19 B | ROCm       |  99 |     2048 |   1 |       none |    1 |          pp4096 |       1233.74 ± 0.50 |
| nemochonk ?B MXFP4 MoE         |  49.70 GiB |    95.19 B | ROCm       |  99 |     2048 |   1 |       none |    1 |         pp16384 |       1229.79 ± 0.49 |
| nemochonk ?B MXFP4 MoE         |  49.70 GiB |    95.19 B | ROCm       |  99 |     2048 |   1 |       none |    1 |           tg256 |         44.66 ± 0.05 |

build: unknown (0)

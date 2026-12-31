| model                          |       size |     params | backend    | ngl | n_ubatch |  fa |         lm | rq4k |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | -------: | --: | ---------: | ---: | --------------: | -------------------: |
| nemochonk ?B MXFP4 MoE         |  49.70 GiB |    95.19 B | ROCm       |  99 |     2048 |   1 |       none |    1 |          pp4096 |       1195.78 ± 1.31 |
| nemochonk ?B MXFP4 MoE         |  49.70 GiB |    95.19 B | ROCm       |  99 |     2048 |   1 |       none |    1 |         pp16384 |       1211.18 ± 0.38 |
| nemochonk ?B MXFP4 MoE         |  49.70 GiB |    95.19 B | ROCm       |  99 |     2048 |   1 |       none |    1 |           tg256 |         44.04 ± 0.02 |

build: unknown (0)

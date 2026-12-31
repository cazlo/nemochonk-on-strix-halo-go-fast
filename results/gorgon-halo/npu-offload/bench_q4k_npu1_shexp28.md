| model                          |       size |     params | backend    | ngl | n_ubatch |  fa |         lm | rq4k |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | -------: | --: | ---------: | ---: | --------------: | -------------------: |
| nemochonk ?B MXFP4 MoE         |  49.70 GiB |    95.19 B | ROCm       |  99 |     2048 |   1 |       none |    1 |          pp4096 |       1215.77 ± 1.22 |
| nemochonk ?B MXFP4 MoE         |  49.70 GiB |    95.19 B | ROCm       |  99 |     2048 |   1 |       none |    1 |         pp16384 |       1233.54 ± 0.20 |
| nemochonk ?B MXFP4 MoE         |  49.70 GiB |    95.19 B | ROCm       |  99 |     2048 |   1 |       none |    1 |           tg256 |         44.02 ± 0.03 |

build: unknown (0)

# Two versions of Milvus

Measured with `scripts/milvus_check.py` on a Windows laptop with 8 processor threads, Milvus in Docker, with the 5,160 real passages and the 65 `dev` questions. For the second table, the rights of the passages are **simulated**: 3 companies and 6 roles, chosen at random, and 63 kinds of callers. Some of them may read only a handful of passages. The right answer is calculated without Milvus.

## In short

- No version returned a forbidden passage, lost one in a restart or missed a new one.

## The same search

The search in memory compares the question with every passage, so it is exact. Some passages have the same similarity, and their order is chance. So a question can end with other passages although the list from Milvus is as good.

| Version | Same passages in the end | List as good as in memory | Time to store all passages | Time to load them after a restart |
|---|---:|---:|---:|---:|
| v2.3.0 | 64 of 65 | 65 of 65 | 3.7 s | 2.1 s |
| v3.0.8 | 65 of 65 | 65 of 65 | 2.6 s | 1.9 s |

## Callers with few rights

The share of the best 10 allowed passages that Milvus finds at the first try. If too few come back, the app asks again.

| Version | Moment | All callers | Callers with less than 100 passages | Worst caller | Forbidden | Median time |
|---|---|---:|---:|---:|---:|---:|
| v2.3.0 | right after storing | 1.000 | 1.000 | 1.000 | 0 | 5.3 ms |
| v2.3.0 | with the finished index | 1.000 | 1.000 | 1.000 | 0 | 5.5 ms |
| v2.3.0 | after a restart | 1.000 | 1.000 | 1.000 | 0 | 4.4 ms |
| v3.0.8 | right after storing | 1.000 | 1.000 | 1.000 | 0 | 6.9 ms |
| v3.0.8 | with the finished index | 1.000 | 1.000 | 1.000 | 0 | 5.0 ms |
| v3.0.8 | after a restart | 1.000 | 1.000 | 1.000 | 0 | 4.6 ms |

Right after storing, the same callers on a server **without our setting** for new passages (`enableIndex: false`):

| Version | All callers | Callers with less than 100 passages | Worst caller |
|---|---:|---:|---:|
| v2.3.0 | 0.829 | 0.606 | 0.000 |
| v3.0.8 | 0.838 | 0.719 | 0.200 |

## Memory

| Version | Moment | Milvus | All three containers |
|---|---|---:|---:|
| v2.3.0 | right after storing | 551 MB | 783 MB |
| v2.3.0 | with the finished index | 341 MB | 634 MB |
| v2.3.0 | after a restart | 232 MB | 558 MB |
| v3.0.8 | right after storing | 512 MB | 616 MB |
| v3.0.8 | with the finished index | 335 MB | 529 MB |
| v3.0.8 | after a restart | 278 MB | 508 MB |

## Are the ways around the faults of 2.3 still needed?

| Version | Found with the index that Milvus chooses itself | Returns the vectors with the metric COSINE | Deletes with a filter |
|---|---:|---|---|
| v2.3.0 | 0.840 | no | no |
| v3.0.8 | 0.885 | yes | yes |

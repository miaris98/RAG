# Smaller vectors for the dense search

## What was measured

- The 5,167 real passages and the 65 `dev` questions, with the embedding model of the app.
- **Passages found (recall@10):** the share of the 10 most similar passages of the exact search that the small vectors also find. It says nothing about the right answer. The last table does.
- **8 bits:** the range of each number is cut into 255 steps. The question stays exact.
- **1 bit:** only the sign of each number stays, and the search counts how many signs differ.
- **First numbers:** the end of each vector is cut off. The model `all-MiniLM-L6-v2` was not trained for this. Models that were (called Matryoshka) put the most important information first.
- **PCA:** a rotation that is learned from the stored vectors and moves most of the information to the front.
- **x4 compared again:** the small vectors choose 4 times as many passages as needed, and the exact vectors choose the best of these.

## Memory and time

| Stored as | Bytes per vector | All passages | Smaller by | ms per question | ms with x10 compared again |
|---|---:|---:|---:|---:|---:|
| 384 numbers, float | 1536 | 7.94 MB | 1x | 2.97 | 3.01 |
| 384 numbers, 8 bits | 384 | 1.99 MB | 4x | 3.66 | 5.11 |
| 384 numbers, 1 bit | 48 | 0.25 MB | 32x | 0.85 | 0.98 |
| first 256 numbers, float | 1024 | 5.29 MB | 1.5x | 3.07 | 2.91 |
| first 128 numbers, float | 512 | 2.65 MB | 3x | 1.25 | 1.27 |
| first 64 numbers, float | 256 | 1.32 MB | 6x | 0.63 | 0.65 |
| PCA to 256 numbers, float | 1024 | 5.68 MB | 1.5x | 1.82 | 1.85 |
| PCA to 128 numbers, float | 512 | 2.84 MB | 3x | 1.11 | 1.18 |
| PCA to 64 numbers, float | 256 | 1.42 MB | 6x | 1.09 | 1.11 |
| PCA to 128 numbers, 8 bits | 128 | 0.86 MB | 12x | 1.62 | 1.74 |

The sizes include what is stored once, such as the ranges or the rotation. The times are medians with plain numpy on one laptop, for a reader with all rights. Numpy turns 8-bit numbers into floats before it multiplies them, so a real vector database is faster there. Do not use these times to compare databases.

**The memory is only saved if the exact vectors are not in memory.** To compare again, the exact vectors must still exist, here 7.94 MB. If they lie on a disk, only the small ones need memory, and each question reads a few exact ones from the disk. That reading is not part of the times above, because here everything was in memory. If both are in memory, the small vectors cost extra memory.

## Passages found

The rights are checked first, as in the app, so a reader with few passages searches only among those. The ranges and the rotation were learned from all passages.

### A reader with the roles public and compliance: 5,160 passages

| Stored as | Small vectors only | 95 % interval | x4 compared again | x10 compared again | x20 compared again |
|---|---:|---:|---:|---:|---:|
| 384 numbers, float | 1.000 | the exact search itself | 1.000 | 1.000 | 1.000 |
| 384 numbers, 8 bits | 0.998 | 0.995 to 1.000 | 1.000 | 1.000 | 1.000 |
| 384 numbers, 1 bit | 0.474 | 0.428 to 0.522 | 0.760 | 0.903 | 0.958 |
| first 256 numbers, float | 0.722 | 0.684 to 0.757 | 0.971 | 0.995 | 1.000 |
| first 128 numbers, float | 0.506 | 0.467 to 0.549 | 0.829 | 0.938 | 0.982 |
| first 64 numbers, float | 0.318 | 0.273 to 0.364 | 0.608 | 0.742 | 0.869 |
| PCA to 256 numbers, float | 0.972 | 0.961 to 0.983 | 1.000 | 1.000 | 1.000 |
| PCA to 128 numbers, float | 0.860 | 0.835 to 0.882 | 0.998 | 1.000 | 1.000 |
| PCA to 64 numbers, float | 0.655 | 0.616 to 0.692 | 0.958 | 0.995 | 1.000 |
| PCA to 128 numbers, 8 bits | 0.860 | 0.837 to 0.882 | 0.998 | 1.000 | 1.000 |

### Only the role public: 4,137 passages

| Stored as | Small vectors only | 95 % interval | x4 compared again | x10 compared again | x20 compared again |
|---|---:|---:|---:|---:|---:|
| 384 numbers, float | 1.000 | the exact search itself | 1.000 | 1.000 | 1.000 |
| 384 numbers, 8 bits | 0.997 | 0.990 to 1.000 | 1.000 | 1.000 | 1.000 |
| 384 numbers, 1 bit | 0.443 | 0.395 to 0.491 | 0.728 | 0.869 | 0.929 |
| first 256 numbers, float | 0.712 | 0.674 to 0.748 | 0.969 | 1.000 | 1.000 |
| first 128 numbers, float | 0.491 | 0.446 to 0.535 | 0.809 | 0.925 | 0.977 |
| first 64 numbers, float | 0.320 | 0.271 to 0.367 | 0.589 | 0.732 | 0.849 |
| PCA to 256 numbers, float | 0.972 | 0.960 to 0.983 | 1.000 | 1.000 | 1.000 |
| PCA to 128 numbers, float | 0.848 | 0.821 to 0.872 | 0.998 | 1.000 | 1.000 |
| PCA to 64 numbers, float | 0.638 | 0.592 to 0.678 | 0.952 | 0.994 | 0.998 |
| PCA to 128 numbers, 8 bits | 0.845 | 0.820 to 0.868 | 0.998 | 1.000 | 1.000 |

### Only the role compliance: 1,023 passages

| Stored as | Small vectors only | 95 % interval | x4 compared again | x10 compared again | x20 compared again |
|---|---:|---:|---:|---:|---:|
| 384 numbers, float | 1.000 | the exact search itself | 1.000 | 1.000 | 1.000 |
| 384 numbers, 8 bits | 0.988 | 0.979 to 0.995 | 1.000 | 1.000 | 1.000 |
| 384 numbers, 1 bit | 0.500 | 0.459 to 0.539 | 0.803 | 0.928 | 0.974 |
| first 256 numbers, float | 0.735 | 0.700 to 0.768 | 0.985 | 0.998 | 1.000 |
| first 128 numbers, float | 0.509 | 0.468 to 0.552 | 0.822 | 0.948 | 0.985 |
| first 64 numbers, float | 0.346 | 0.289 to 0.406 | 0.603 | 0.783 | 0.898 |
| PCA to 256 numbers, float | 0.974 | 0.962 to 0.984 | 1.000 | 1.000 | 1.000 |
| PCA to 128 numbers, float | 0.886 | 0.861 to 0.909 | 1.000 | 1.000 | 1.000 |
| PCA to 64 numbers, float | 0.758 | 0.722 to 0.792 | 0.995 | 1.000 | 1.000 |
| PCA to 128 numbers, 8 bits | 0.886 | 0.863 to 0.908 | 1.000 | 1.000 | 1.000 |

## The whole search with these vectors

The real search with BM25, the graph and the reranker, and only the vectors of the dense search replaced. The scores count 48 questions that the documents answer. The first row is the exact search, and the brackets hold the 95 % interval of the difference to it. These variants were chosen before their scores were known.

| Dense search with | Evidence recall | Difference | Hit | MRR | Difference |
|---|---:|---|---:|---:|---|
| 384 numbers, float (exact) | 0.698 |  | 0.792 | 0.743 |  |
| 384 numbers, 8 bits | 0.698 | none on any question | 0.792 | 0.743 | none on any question |
| 384 numbers, 1 bit | 0.688 | -0.010 (-0.073 to +0.036) | 0.771 | 0.715 | -0.028 (-0.095 to +0.036) |
| 384 numbers, 1 bit, x4 compared again | 0.719 | +0.021 (+0.000 to +0.071) | 0.812 | 0.753 | +0.010 (-0.031 to +0.067) |
| first 128 numbers, float | 0.688 | -0.010 (-0.083 to +0.048) | 0.771 | 0.701 | -0.042 (-0.093 to +0.004) |
| PCA to 128 numbers, float | 0.740 | +0.042 (+0.000 to +0.114) | 0.833 | 0.733 | -0.010 (-0.082 to +0.074) |
| first 64 numbers, float | 0.677 | -0.021 (-0.093 to +0.047) | 0.792 | 0.691 | -0.052 (-0.103 to -0.003) |
| PCA to 64 numbers, float | 0.740 | +0.042 (-0.048 to +0.151) | 0.854 | 0.733 | -0.010 (-0.099 to +0.100) |

## What it means

- **8 bits** need 25% of the memory and find 99.8% of the exact best passages, without any help from the exact vectors.
- **1 bit** alone finds 47.4%. With x20 compared again it is 95.8%, so this only works with the exact vectors on a disk.
- **Cutting the end off** does harm with this model: the first 128 numbers find 50.6%. After a PCA, the same number of numbers finds 86.0%. With x4 compared again it is 82.9% and 99.8%.
- **When it pays off:** here all exact vectors together need 7.94 MB, so there is nothing to save. For a million passages it would be 1.54 GB as floats, 0.38 GB with 8 bits and 0.05 GB with 1 bit. This is only the bytes per vector times a million, not a measurement.

## How far to trust this

- A dense search in a million passages has more near misses. The share that is found there can be lower.
- 7 variants were compared with the exact search on 48 questions. With so many comparisons, one or two look better or worse by luck. Smaller vectors hold less information, so do not read a higher score as an improvement.
- BM25, the graph and the reranker repair a part of what the small vectors miss. The last table shows this whole search and not the vectors alone.
- The ranges and the PCA were learned from the same passages that are searched. New documents of another kind could need new ones.
- Nothing in the app was changed because of this report.

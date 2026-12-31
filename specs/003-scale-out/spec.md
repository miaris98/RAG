# Specification 003: More Than One API Process

> **Spec-Kit Artifact:** `specs/003-scale-out/spec.md`. **How:** [plan.md](plan.md). **Progress:** [tasks.md](tasks.md).
>
> **Status: planned on 2026-12-29. Steps 1 to 5 are done, step 6 is not started. SC-5 is missed by the search without a memory, so it is not the default ([results](../../docs/BASELINE.md#specification-003-a-search-without-a-memory)).** Two processes share everything that safety needs ([results](../../docs/BASELINE.md#specification-003-what-the-processes-share)). The problem below describes the app before step 2. One process now takes about 4 searches per second ([results](../../docs/BASELINE.md#specification-003-a-faster-reranker)).

## Problem

A company starts more copies of an app when more people use it. This app cannot do that yet:

1. **The reranker is too slow.** One process takes about 1.5 searches per second if answers must come within 2 seconds ([measured](../../evals/reports/load-test.md)). The reranker needs about 0.6 of a second for one question, and it works on one question at a time.
2. **Every process has its own copy of the search.** The keyword search, the entity graph, all passages and all vectors are in its memory. A document that one process adds is found by another one only after a restart.
3. **Two processes would not be safe.** Some protections only know their own process, see below.

## What goes wrong with two processes today

Found by reading the code on 2026-12-29. The first task turns each line into a failing test.

| Kept in the memory of one process | What can happen with two |
| :-- | :-- |
| Answer cache | An erased document can stay in the cache of the other process, and its text comes back in an answer |
| Passages, keyword search, entity graph | An erased document is still found by the other process |
| Used one-time tokens (`jti`) | A stolen token works once in each process |
| Counters of the rate limit | Every process allows the full number of requests |
| Audit log | Two chains, and none holds everything |
| Jobs, traces, ratings, metrics, snapshot of the documents | Half of the answers of the API depend on which process is asked |
| Notes on open erasures, agent sessions, A/B tests (SQLite files) | They work on one computer if both processes use the same file. On two computers they do not |

## Goal

Two or more API processes behind one address, with the same answers, the same safety, and more searches per second.

## Success criteria

Written down before the work starts. A missed number is reported and not changed afterwards.

| | Criterion | Checked by |
| :-- | :-- | :-- |
| SC-1 | Both processes return the same passages for all `dev` questions | Test |
| SC-2 | A document added through one process is found through the other one within 5 seconds | Test |
| SC-3 | When the API says that a document is erased, no process returns it, also not from a cache | Test |
| SC-4 | The test with thousands of random rights finds no forbidden passage in either process | Test |
| SC-5 | The search does not lose more than 0.05 of the evidence on the `dev` questions (the 95 % interval excludes it) | Study |
| SC-6 | 95 % of the answers come within 2 seconds at 6 searches per second, four times as many as today, on the same laptop | Load test |
| SC-7 | If the reranker, Milvus or one API process stops, searches still get an answer, and the answer says what was missing | Test |
| SC-8 | The memory of one API process is measured before and after | Report |

## Not part of this

- Kubernetes, cloud services and several computers. Everything runs on one laptop, so the numbers show the design and not the speed of a data center.
- The language model. It stays the slowest part of a full answer. This specification is about the search.
- Login, rights for single documents, and the outbox. They have their own items in the [backlog](../../docs/BACKLOG_TODO.md).

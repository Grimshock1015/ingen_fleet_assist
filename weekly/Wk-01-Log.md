# Week 1 log — Why I chose pgvector for Fleet Assist

ADR 0001 was the hardest decision for me because I had already built a retrieval prototype with Milvus. I knew how to load a manual, embed its passages and search them. What gave me pause was the second upload.

Suppose a technician looks up a fault code just as a new revision goes live. Both revisions list the same code, but the recommended action has changed. A search could find the exact code, return a convincing answer and cite the wrong revision. I wanted every search to see one complete revision, even if the update failed halfway through.

## The number that changed my mind

The field support brief put the initial collection at about 2,031 passages. I used the larger benchmark of 10,000 passages to see how much vector data I was actually designing for. With 384 dimensions per passage and four bytes per value, the raw vectors would take **14.6 MiB**.

`10,000 × 384 × 4 = 15,360,000 bytes ≈ 14.6 MiB`

That estimate excludes text, database rows and indexes. It gave me a reason to try exact search in PostgreSQL before taking on the work of keeping a second store in sync.

Milvus Lite would let me keep the index local and filter by revision. Milvus Standalone would let me scale search independently, at the cost of another service to monitor and back up. With either option, I’d need a recovery plan for a crash between writing the vectors and switching revisions in PostgreSQL.

I chose pgvector so I can stage the new passages, check that every passage has an embedding, then activate the new revision and retire the old one in a single transaction. If publication fails, the previous manual stays searchable.

## What could change the decision

I saw the downside of sharing one database during the [database outage test](https://github.com/Grimshock1015/ingen_fleet_assist/blob/verify-week1-checks/docs/week-1-verification.md). When PostgreSQL stopped, `/healthz` stayed at 200 and `/readyz` returned 503. The planned keyword fallback can cover a vector-only failure, but both search paths depend on PostgreSQL.

The outage test checked readiness. I still need to measure retrieval speed. If CPU retrieval exceeds 300 ms at p95 on 10,000 passages, I’ll compare exact search, pgvector’s HNSW index and Milvus on the same filtered queries. I’ll require hybrid Recall@5 of at least 0.85 and check that current answers never cite a retired revision.

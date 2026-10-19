# Choosing the right vector database on AWS (pasted by Andrés, 2026-10-05; source: AWS guidance text, not verified line by line)

- MongoDB-compatible document DB + vector search → **Amazon DocumentDB** (MongoDB APIs, add semantic search without separate vector infra)
- Ultra-low latency, real-time → **Amazon MemoryDB** (fastest vector search on AWS, sub-millisecond; recommendation engines, high throughput)
- Graph knowledge + vector search → **Amazon Neptune Analytics** (GraphRAG, traverse relationships, explainable answers)
- Relational queries + vector search → **Amazon Aurora PostgreSQL with pgvector** (SQL and similarity search in one DB)
- High-throughput queries with sub-10 ms latency → **Amazon OpenSearch Service** (high-frequency/real-time; GPU acceleration improvements)
- Billions of vectors cost-effectively → **Amazon S3 Vectors** (up to 90% cost savings; infrequent retrieval, tolerates sub-100 ms latency)
- Full-text + vector search (hybrid) → **Amazon OpenSearch Service**

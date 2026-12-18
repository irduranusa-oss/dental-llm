# Local neural memory retrieval
The permanent encoder interface now accepts genuine pretrained vectors. The verified implementation uses the official MIT-licensed intfloat/multilingual-e5-small, revision 614241f622f53c4eeff9890bdc4f31cfecc418b3, ONNX int8 CPU variant, dimension 384. Model card: https://huggingface.co/intfloat/multilingual-e5-small.

It reads model/tokenizer artifacts from a local directory only, checks exact SHA-256 before loading, uses query/passage prefixes, attention-mask mean pooling and L2 normalization. Only declared four-memory references are ranked; a learned encoder must receive a principal and pass the fact-packet contract. Source evidence is never rewritten by retrieval. No OpenAI calls, no private data sent, no database writes, no automatic model download, no production boot activation.

Install optional requirements-embeddings.txt in an appropriate isolated runtime. Provision only the pinned public files onnx/model_qint8_avx512_vnni.onnx and tokenizer.json in a model directory; the hashes in server/neural_embeddings.py are mandatory. Set TLANTE_E5_MODEL_DIR to that directory for the optional real-model test and `python -m eval.neural_retrieval_eval`. Standard CI requires no large model download.

The fallback projection is deterministic across processes and does not claim to be a learned model. The existing pgvector(64) schema is not compatible with 384-dimensional embeddings: do not enable or mix those vectors. Production activation needs a separately measured CPU/memory budget, a compatible revision-scoped storage schema and authorization; the neural engine is not a generative LLM.

## Recorded synthetic CPU benchmark (2026-12-16)
12 distinct bilingual retrieval queries; hashed baseline top-1 5/12, top-3 7/12, MRR 0.5215. Neural hybrid top-1 6/12, top-3 11/12, MRR 0.6694; about 34 ms/query on the development CPU. This is limited synthetic retrieval evidence, not dental clinical validation nor a Railway capacity measurement.

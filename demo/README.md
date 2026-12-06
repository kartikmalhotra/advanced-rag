# Interview demo

This demo uses fictional Northstar Workshop policies. Do not treat these sample rules as real workplace guidance.

## Prepare

1. Start the app and its configured model provider using the setup steps in the main README.
2. Open <http://127.0.0.1:8000>.
3. Upload `employee-handbook.md` and `security-playbook.md` from this folder.

## Show the RAG flow

Ask these questions in the chat:

- “How many days can I work remotely, and do I need approval?”
- “When do I need approval for an expense, and when is the receipt due?”
- “What should I do with a suspicious email?”
- “What should I do if I already opened a suspicious attachment?”

Watch the answer stream into the chat, then click a citation such as `[S1]` to open and highlight the supporting passage. Ask about a policy that is not in the sample docs, such as the vacation allowance, and explain that the system should say when the documents do not provide the answer.

## Run the answer checks

With the app running and both sample documents uploaded:

```sh
python evals/answer_eval.py demo/answer-cases.jsonl --url http://127.0.0.1:8000
```

The checks use literal phrases, so read the answers and source passages too. They may vary between model runs.

## Interview explanation

Describe the flow as: document parsing and chunking → embeddings plus keyword index → hybrid retrieval and reranking → grounded answer with source citations. Mention that this is a local-first prototype, not a production multi-user service.

### 45-second walkthrough

“I built a document question-answering tool that makes its evidence inspectable. It parses uploaded files into overlapping passages, stores embeddings alongside a SQLite full-text index, and combines semantic and keyword search before generating an answer. Each answer includes source labels that open the exact retrieved passages, so users can check the evidence. I added model routing for utility tasks and an evaluator that tracks answer phrases, relevant evidence, and citation validity across a fixed question set. The current design favors a simple local deployment; for higher traffic, I’d measure first, then move ingestion to background workers and replace in-process vector scoring with a dedicated search backend.”

# ragbot: source-grounded, auditable RAG for GxP documents on AWS

Question answering over regulations, FDA guidance and company SOPs, for life-sciences quality and regulatory teams. It's built for settings where a confident wrong answer costs more than no answer:

- **It cites the clause.** Documents are chunked by section (`§ 11.10`, `5.3 Investigation`), so every answer points at the document, version, section and page it relies on.
- **It verifies its own quotes.** Every claim must quote its source word for word. The app checks each quote against the retrieved text. If the quotes don't hold up, the answer is marked *partial* or *not answered* instead of being shown as fact.
- **It says when it can't answer.** Answers come back as `answered`, `partial` or `insufficient_evidence`, with what is missing. If nothing relevant is retrieved, no model call is made.
- **It keeps an audit trail.** Every query and ingestion is written to a hash-chained JSONL log, and optionally to an S3 Object Lock (WORM) bucket. Each record holds the user, tenant, question, retrieved chunk hashes, document versions, model, prompt hash, answer, tokens and latency. `ragbot verify-audit` detects edited or removed records.
- **Tenants are isolated in the database.** PostgreSQL row-level security on every table scopes each session to one tenant.
- **Documents are version-controlled.** Re-ingesting a changed document supersedes the old version without deleting it. Only current versions are retrievable, and the old ones stay available for records retention.
- **It measures itself.** `ragbot eval` reports answer rate, citation section recall, abstention rate, **unsafe answer rate** (answering questions the sources can't support), quote verification rate, tokens and p50/p95 latency.

> This is a reference implementation, not a validated system. Using it doesn't make anything 21 CFR Part 11 compliant: computer system validation, access control, SOPs and training are still yours to do. Don't put PHI into it without your own HIPAA controls.

## Architecture

```
            ┌──────────── Streamlit UI / ragbot CLI ────────────┐
 question → │ embed (Titan V2) → hybrid search → Claude (Bedrock)│ → cited answer
            │                    ↑ RLS by tenant   ↓ JSON schema │
            │                    │                 verify quotes │
            └────────────────────┼─────────────────┬────────────┘
                                 │                 │
           Aurora PostgreSQL Serverless v2         audit JSONL ──► S3 Object Lock
           pgvector HNSW + full-text GIN           (hash chain)      (WORM, KMS)
           isolated subnets, KMS, managed secret
```

| Piece | Choice |
|---|---|
| Answer model | Claude Opus 5.5 on Amazon Bedrock (`anthropic.claude-opus-5-5`), called through the Anthropic SDK's Bedrock client with an enforced JSON schema. If the model declines, the request is retried once on `anthropic.claude-opus-4-8`. |
| Embeddings | Amazon Titan Text Embeddings V2, 1024 dimensions, normalised |
| Retrieval | Vector (HNSW) and keyword (PostgreSQL full text) searches, fused by reciprocal rank, top 8 by default |
| Chunking | Split by section and kept within a section, with the heading and page span stored on each chunk |
| Database | Aurora PostgreSQL Serverless v2 in subnets with no internet route. Can pause when idle (min 0 ACU). The master password is managed and rotated by RDS. |
| Access | An SSM Session Manager host with no inbound ports, used for port forwarding. Cloud9 is gone. |

## What changed from the AWS Guidance this was forked from

This fork started from [AWS Guidance for High-Speed RAG Chatbots on AWS](https://github.com/aws-solutions-library-samples/guidance-for-high-speed-rag-chatbots-on-aws) (SO9448, MIT-0) and replaces almost all of it:

| Upstream (mid-2024) | Here |
|---|---|
| Claude 3 Sonnet, legacy `Human:/Assistant:` prompt, temperature 0.5 | Claude Opus 5.5 with a schema-enforced output, a grounding policy and refusal fallback |
| All PDFs joined into one string, split every 1,000 characters, no metadata | Section-aware chunks with document, version, section and page |
| Vector top-3 only; retrieved sources never shown | Hybrid search with citations and verified quotes shown in the UI |
| "Sorry, I didn't understand that" for every failure | Explicit `insufficient_evidence` / `partial` states with what is missing |
| One shared collection for every user | Per-tenant row-level security |
| Cloud9 (closed to new customers) on Amazon Linux 2 | SSM port forwarding, or run the app anywhere |
| DB instances `PubliclyAccessible: true`; "private" subnets routed to the internet | Isolated subnets, no public endpoint, security groups scoped to each other |
| Two always-on `db.r6gd.2xlarge` (~$1.5k/month idle) | Serverless v2, which can scale to zero |
| Password copied into `~/.bashrc` | RDS-managed, KMS-encrypted, rotated secret, read at runtime |
| Unencrypted S3 bucket | KMS-encrypted Object Lock audit bucket that only accepts TLS |
| No tests, no evaluation, unpinned dependencies | 18 unit tests, an eval harness and set, CI (ruff, pytest, cfn-lint), pinned ranges |

## Quick start

Requirements: an AWS account with Bedrock access to Claude Opus 5.5 (and Opus 4.8 for the fallback) and Titan Text Embeddings V2, the AWS CLI with the Session Manager plugin, and Python 3.11+.

**1. Deploy the infrastructure**

```bash
aws cloudformation deploy --stack-name ragbot-dev \
  --template-file infra/ragbot.yaml --capabilities CAPABILITY_NAMED_IAM \
  --parameter-overrides EnvName=ragbot-dev
aws cloudformation describe-stacks --stack-name ragbot-dev \
  --query 'Stacks[0].Outputs' --output table
```

Attach the `AppPolicyArn` output to the role you run the app as.

**2. Open a tunnel to the private database** (keep it running in its own terminal)

```bash
# paste the PortForwardCommand output, e.g.
aws ssm start-session --target i-0123... --document-name AWS-StartPortForwardingSessionToRemoteHost \
  --parameters host=<DBEndpoint>,portNumber=5432,localPortNumber=5432
```

**3. Install, configure and load the sample corpus**

```bash
cd app
python -m venv .venv && source .venv/bin/activate
pip install -e ".[ui]"
cp env.example .env   # fill in RAGBOT_DB_SECRET_ARN and RAGBOT_AUDIT_BUCKET from the stack outputs
set -a; source .env; set +a

ragbot init-db
ragbot ingest ../data/corpus/21-cfr-part-11.md --doc-id 21-cfr-11 --title "21 CFR Part 11" --version 2026-11-19
ragbot ingest ../data/corpus/SOP-QA-014-deviation-management.md --doc-id SOP-QA-014 \
  --title "SOP-QA-014 Deviation Management" --version 3.0
```

To add more regulations, run `ragbot fetch-ecfr --part 211`, which downloads 21 CFR 211 as Markdown from the eCFR API, then ingest the file.

**4. Ask questions**

```bash
ragbot ask "What does Part 11 require of audit trails in a closed system?"
ragbot ask "What minimum password length does Part 11 require?"   # should come back as not answered
streamlit run streamlit_app.py
```

**5. Evaluate and check the audit trail**

```bash
ragbot eval eval/gxp_qa.jsonl        # writes eval-results/eval-<timestamp>.json
ragbot verify-audit audit/audit-default.jsonl
```

The starter set `eval/gxp_qa.jsonl` has 15 answerable and 9 unanswerable questions over the sample corpus. The unanswerable ones are designed to tempt the model: password length, which Part 11 doesn't specify, and timelines that belong to SOPs not in the corpus. A run makes about 24 model calls. Extend the set with your own documents and questions before you trust the numbers.

## Repository layout

```
app/ragbot/       chunking, embeddings, store (pgvector + RLS), rag, audit, evaluate, ecfr, cli
app/streamlit_app.py
app/eval/         evaluation set (JSONL)
app/tests/        unit tests (no AWS or database needed)
data/corpus/      21 CFR Part 11 (public domain, from eCFR) and a fictional sample SOP
infra/ragbot.yaml CloudFormation
```

## Development

```bash
cd app && pip install -e ".[ui,dev]"
ruff check . && ruff format --check . && pytest -q && cfn-lint ../infra/ragbot.yaml
```

## Known limits and next steps

- **Authentication.** The Streamlit app reads the user from Streamlit's OIDC login if it's configured, and from `RAGBOT_USER` otherwise. Put it behind real SSO (Streamlit `st.login`, or ALB + Cognito) before anyone else uses it.
- **Database roles.** The quick start connects as the RDS master user. Row-level security is enforced (`FORCE ROW LEVEL SECURITY`), but any role with superuser or `BYPASSRLS` skips it. Check with `SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user;`. Production should use a dedicated least-privilege role, or IAM database authentication, which is already enabled on the cluster.
- **Audit trail scope.** The audit chain is per process. Run one writer per audit file (`AuditLog(instance=...)`). The chain detects edits and gaps. Truncating the newest records is caught by comparing against the S3 copy, which is why Object Lock matters.
- **Scanned PDFs.** These have no text layer and need OCR (for example Amazon Textract) before ingestion.
- **Conversation.** Each question is answered on its own; there's no chat memory. That's deliberate, so every answer can be traced to exactly what was retrieved.
- **Bedrock IAM.** `AppPolicy` grants `bedrock:InvokeModel` on Claude and Titan. If your account reaches Claude through a Bedrock endpoint that needs other actions, extend it.
- **Deployment.** Not yet tested against a live AWS deployment in this fork. The unit tests use in-memory fakes for the database and models.

Possible next steps: an ECS Fargate service with ALB and Cognito, PHI detection before indexing (Amazon Comprehend Medical), a reranker, Bedrock Guardrails contextual grounding as a second check, and an evaluation that sweeps model, effort and top-k.

## License and credits

The code is MIT-0 (see `LICENSE`), as was the upstream AWS Guidance it was forked from. This project is not affiliated with or endorsed by AWS. The 21 CFR Part 11 text is US government work in the public domain, taken from the eCFR, which is not an official legal edition. `SOP-QA-014` is fictional and was written for this repository.

# AI PRO

AI PRO is an experimental, self-hosted learning system built with a Cloudflare Worker and D1. It does **not** call Qwen, Gemini, OpenAI, or another hosted language model.

## What is included

- A small neural classifier (256 hashed input features, 32 hidden units, softmax output).
- Persistent knowledge, examples, feedback, conversation metadata, and learning-cycle logs in D1.
- A Worker API for chat, feedback, status, history, and manual learning.
- A scheduled Worker event every six hours (`0 */6 * * *`).
- A dark dashboard in `index.html`.

## Important limitation

This is an honest first prototype, not a ChatGPT-scale language model. The neural network learns to classify short messages into a small set of intents. Answers are composed from starter knowledge and confirmed stored facts. It cannot yet freely reason or understand arbitrary language. The scheduled cycle trains on stored examples and runs simple self-tests; it does not magically create new model architecture or human-level intelligence.

## Deploy

1. Create a Cloudflare D1 database named `ai-pro-memory`.
2. Run `schema.sql` against that database.
3. Copy the database ID into `wrangler.toml`, replacing `REPLACE_WITH_YOUR_D1_DATABASE_ID`.
4. Install Wrangler and authenticate with Cloudflare.
5. From this folder run:
   ```bash
   npx wrangler deploy
   ```
6. Open the dashboard and enter the deployed Worker URL, for example `https://ai-pro.<your-subdomain>.workers.dev`.

The Worker needs its D1 binding named `DB`. The cron trigger is configured in `wrangler.toml`; Cloudflare runs it every six hours after deployment. Cron timing is UTC.

## Local database setup

```bash
npx wrangler d1 execute ai-pro-memory --remote --file=./schema.sql
```

## API

- `GET /api/status`
- `GET /api/history`
- `POST /api/chat` with `{"message":"Hallo" }`
- `POST /api/feedback` with `{"message":"...","correction":"...","intent":"robot"}`
- `POST /api/learn`

## Security notes

This initial prototype is intended for personal testing. Before exposing it publicly, add authentication, per-user rate limits, abuse protection, and stricter CORS rules. Do not store passwords or secrets in the browser or repository.

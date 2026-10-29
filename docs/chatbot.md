# Chatbot features

Configured in docker-compose.yml (open-webui service) and verified against the running stack:

- Internet search: ENABLE_WEB_SEARCH + WEB_SEARCH_ENGINE=firecrawl, served by firecrawl-api inside this same compose. No API key, no rate limit, nothing leaves the machine, and it publishes no host port, so it cannot clash with the separate firecrawl stack in ../firecrawl (which this stack leaves alone).
- Page reading: WEB_LOADER_ENGINE=firecrawl, so "summarise this URL" and the expansion of search results go through the same local service.
- Search cost kept low: WEB_SEARCH_RESULT_COUNT=3 and BYPASS_EMBEDDING_AND_RETRIEVAL=true, so results are pasted into the prompt instead of being embedded and retrieved again.
- Documents / RAG: RAG_EMBEDDING_ENGINE empty with intfloat/multilingual-e5-small and the query/passage prefixes e5 expects, on the CPU. It is multilingual: a Spanish question scores 0.87 against an English passage and 0.76 against an unrelated one, so cross-lingual retrieval works.
- Long chats: ENABLE_CONTEXT_COMPACTION with a 20000-token threshold. The server has one 64k context for the one slot, so a chat has to be compacted before it overflows.
- Fewer round trips: title generation on, follow-up suggestions and auto-tags off. Every background call costs seconds on a single GPU. Note the 0.11.x split: the chat UI decides which background tasks to request, from per-user interface settings, so ENABLE_FOLLOW_UP_GENERATION on its own does nothing to the UI - DEFAULT_INTERFACE_SETTINGS with autoFollowUps/autoTags false is the switch that actually removes them.
- Model preset: DEFAULT_MODELS and DEFAULT_MODEL_PARAMS (max_tokens 4096).

Deliberately not enabled: image generation (no VRAM left), hybrid search and rerankers (a second model plus embeddings for everything), a separate small model for titles/compaction, subagents and channels.

## Firecrawl services

Open WebUI's search and page reading are served by five containers that come up with this stack: firecrawl-api (the HTTP API on :3002, internal only), firecrawl-playwright (renders pages), firecrawl-rabbitmq (queue), firecrawl-redis (rate limiting and cache) and firecrawl-postgres (queue state). The API, browser and database images are pulled from ghcr.io (firecrawl/firecrawl, firecrawl/playwright-service, firecrawl/nuq-postgres), so no firecrawl source checkout is needed.

They are internal on purpose: no host port is published, which keeps them clear of any other firecrawl stack. To poke the API from the host, uncomment the `ports:` block on firecrawl-api in docker-compose.yml and pick a free port (3002 is taken).

Queue state in redis and postgres is deliberately not persisted - if a crawl is in flight while the stack restarts, that job is lost, which is fine for search.

## Changing a setting later

Environment variables only seed the database. With ENABLE_PERSISTENT_CONFIG True (the default) a stored row always wins, so editing the compose file has no effect on a setting that is already stored. Either change it in Admin Settings, or delete the row and restart:

    docker compose exec open-webui python3 -c "import sqlite3; c=sqlite3.connect('/app/backend/data/webui.db'); c.execute(\"delete from config where key='web.search.result_count'\"); c.commit()"
    docker compose restart open-webui

Setting ENABLE_PERSISTENT_CONFIG=false instead makes the environment authoritative, at the price of UI changes not surviving a restart.

## Hardening

- After creating the admin account, set ENABLE_SIGNUP=false in the compose file.
- Ollama has no API key: it accepts every request it receives. Keep `OLLAMA_PORT` unpublished (or firewall it) if the box is reachable from outside.

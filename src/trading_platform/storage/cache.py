from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Protocol


class FeatureCache(Protocol):
    async def append_quote(self, ticker: str, payload: dict[str, Any]) -> None:
        ...

    async def get_quotes(self, ticker: str, limit: int) -> list[dict[str, Any]]:
        ...


@dataclass
class InMemoryFeatureCache:
    max_rows: int = 512
    _quotes: dict[str, deque[dict[str, Any]]] = field(default_factory=lambda: defaultdict(deque))

    async def append_quote(self, ticker: str, payload: dict[str, Any]) -> None:
        queue = self._quotes[ticker.upper()]
        queue.append(payload)
        while len(queue) > self.max_rows:
            queue.popleft()

    async def get_quotes(self, ticker: str, limit: int) -> list[dict[str, Any]]:
        queue = self._quotes[ticker.upper()]
        return list(queue)[-limit:]


class RedisFeatureCache:
    def __init__(self, redis_url: str, max_rows: int = 512) -> None:
        self.redis_url = redis_url
        self.max_rows = max_rows
        self._client = None
        self._fallback = InMemoryFeatureCache(max_rows=max_rows)

    async def _get_client(self):
        if self._client is None:
            try:
                from redis.asyncio import from_url
            except ImportError as exc:
                raise RuntimeError("Install the server extra to use RedisFeatureCache") from exc
            self._client = from_url(self.redis_url, decode_responses=True)
        return self._client

    async def append_quote(self, ticker: str, payload: dict[str, Any]) -> None:
        try:
            client = await self._get_client()
            key = f"quotes:{ticker.upper()}"
            await client.rpush(key, json.dumps(payload, default=str))
            await client.ltrim(key, -self.max_rows, -1)
        except Exception:
            await self._fallback.append_quote(ticker, payload)

    async def get_quotes(self, ticker: str, limit: int) -> list[dict[str, Any]]:
        try:
            client = await self._get_client()
            rows = await client.lrange(f"quotes:{ticker.upper()}", -limit, -1)
            return [json.loads(row) for row in rows]
        except Exception:
            return await self._fallback.get_quotes(ticker, limit)


def build_feature_cache(redis_url: str, max_rows: int = 512) -> FeatureCache:
    try:
        import redis  # noqa: F401

        return RedisFeatureCache(redis_url=redis_url, max_rows=max_rows)
    except ImportError:
        return InMemoryFeatureCache(max_rows=max_rows)

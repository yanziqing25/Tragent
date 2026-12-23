"""Redis clients shared by every module: sessions, research runs, and broker status."""

from redis import Redis
from redis.asyncio import Redis as AsyncRedis

from tragent.config import Settings


def connect(settings: Settings) -> Redis:
    return Redis.from_url(str(settings.redis_url), decode_responses=True)


def connect_async(settings: Settings) -> AsyncRedis:
    return AsyncRedis.from_url(str(settings.redis_url), decode_responses=True)

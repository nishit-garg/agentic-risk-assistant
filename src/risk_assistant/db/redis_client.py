import json
from typing import Optional, Dict, Any
import redis
from dotenv import load_dotenv
from redisvl.extensions.cache.llm import SemanticCache
from redisvl.utils.vectorize import OpenAITextVectorizer

from risk_assistant.config import settings

load_dotenv()
redis_url = getattr(settings, "REDIS_URL", "redis://localhost:6379")

# Global instances initialized safely
raw_redis_client: Optional[redis.Redis] = None
semantic_cache: Optional[SemanticCache] = None
IS_REDIS_AVAILABLE = False

try:
    raw_redis_client = redis.Redis.from_url(
        redis_url,
        decode_responses=True,
        socket_timeout=2
    )
    raw_redis_client.ping()

    # 2. RedisVL Semantic Vector Cache (for LLM research reports)
    vectorizer = OpenAITextVectorizer(
        model="text-embedding-3-small",
        api_config={"api_key": settings.OPENAI_API_KEY}
    )

    # distance_threshold=0.03 corresponds to ~97%+ vector similarity match
    semantic_cache = SemanticCache(
        name = "equity_research_cache",
        redis_url=redis_url,
        distance_threshold=0.03,
        vectorizer=vectorizer
    )

    IS_REDIS_AVAILABLE = True
    print("Successfully initialized RedisVL Semantic Cache with OpenAITextVectorizer.")

except Exception as e:
    IS_REDIS_AVAILABLE = False
    print(f"Redis initialization warning: {e}. Running with cache disabled.")


def cache_get(prompt: str) -> Optional[Dict[str, Any]]:
    """
        Looks up a semantically similar prompt in Redis using RedisVL vector search.
        Returns the cached dictionary response if similarity threshold is met.
    """
    if not IS_REDIS_AVAILABLE or not semantic_cache:
        return None

    try:
        results = semantic_cache.check(prompt)
        if results:
            print("Semantic Cache Hit")
            raw_response = results[0]["response"]
            if isinstance(raw_response, str):
                return json.loads(raw_response)
            return raw_response

    except Exception as e:
        print(f"Error querying semantic cache: {e}")
    return None

def cache_set(prompt: str, response_payload: Dict[str, Any], ttl_seconds: int = 3600) -> None:
    """
    Stores the prompt, its embedding vector, and response payload in Redis.
    """
    if not IS_REDIS_AVAILABLE or not semantic_cache:
        return
    try:
        semantic_cache.store(
            prompt=prompt,
            response=json.dumps(response_payload),
            ttl=ttl_seconds
        )
        print("Successfully cached response in RedisVL.")
    except Exception as e:
        print(f"Error storing in semantic cache: {e}")


def get_cached_ticker_data(ticker: str) -> Optional[Dict[str, Any]]:
        if not IS_REDIS_AVAILABLE or not raw_redis_client:
            return None
        try:
            raw_data = raw_redis_client.get(f"ticker_cache:{ticker.upper()}")
            if raw_data:
                print(f"yfinance Redis Cache HIT for ticker: {ticker.upper()}")
                return json.loads(raw_data)
        except Exception as e:
            print(f"Error reading ticker cache from Redis: {e}")
        return None


def set_cached_ticker_data(ticker: str, data: Dict[str, Any] , ttl_seconds: int = 900) -> None:
        if not IS_REDIS_AVAILABLE or not raw_redis_client:
            return
        try:
            raw_redis_client.setex(
                name=f"ticker_cache:{ticker.upper()}",
                time=ttl_seconds,
                value=json.dumps(data)
            )
            print(f"Cached yfinance data in Redis for ticker: {ticker.upper()}")
        except Exception as e:
            print(f"Error writing ticker cache to Redis: {e}")

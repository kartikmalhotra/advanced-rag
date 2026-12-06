import json
import logging
import httpx

from .config import settings


class ModelError(RuntimeError):
    pass


class OpenAICompatible:
    """Talks to OpenAI, Ollama's OpenAI-compatible API, LM Studio, or similar."""
    def __init__(self):
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(120, connect=10))
        self.headers = {"Authorization": f"Bearer {settings.api_key}"}

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        # Small batches keep requests reliable across local and hosted servers.
        for start in range(0, len(texts), 32):
            try:
                response = await self.client.post(f"{settings.base_url}/embeddings", headers=self.headers,
                    json={"model": settings.embed_model, "input": texts[start:start + 32]})
            except httpx.HTTPError as exc:
                raise ModelError(f"Embedding service is unavailable ({type(exc).__name__})") from exc
            if response.is_error:
                raise ModelError(f"Embedding request failed ({response.status_code})")
            try:
                data = response.json().get("data", [])
            except (ValueError, AttributeError) as exc:
                raise ModelError("Embedding service returned an invalid response") from exc
            if len(data) != len(texts[start:start + 32]):
                raise ModelError("Embedding server returned an unexpected number of vectors")
            vectors.extend(item["embedding"] for item in sorted(data, key=lambda x: x.get("index", 0)))
        return vectors

    async def chat(self, messages: list[dict], temperature=0.1, max_tokens=1200, purpose="answer") -> str:
        primary = settings.chat_model
        utility = settings.fast_chat_model or primary
        if purpose == "answer":
            model = primary
        elif purpose in {"rewrite", "rerank"}:
            model = utility
        else:
            raise ValueError(f"Unknown chat purpose: {purpose}")

        try:
            return await self._chat_with_model(model, messages, temperature, max_tokens)
        except ModelError:
            if model == primary:
                raise
            logging.getLogger("rag.models").warning(
                "utility model failed; retrying with answer model purpose=%s model=%s", purpose, primary)
            return await self._chat_with_model(primary, messages, temperature, max_tokens)

    async def _chat_with_model(self, model, messages, temperature, max_tokens) -> str:
        try:
            response = await self.client.post(f"{settings.base_url}/chat/completions", headers=self.headers,
                json={"model": model, "messages": messages, "temperature": temperature,
                      "max_tokens": max_tokens})
        except httpx.HTTPError as exc:
            raise ModelError(f"Chat service is unavailable ({type(exc).__name__})") from exc
        if response.is_error:
            raise ModelError(f"Chat request failed ({response.status_code})")
        try:
            return response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ModelError("Chat service returned an invalid response") from exc

    async def chat_stream(self, messages: list[dict], temperature=0.1, max_tokens=1200):
        """Yield text deltas from an OpenAI-compatible streaming chat response."""
        try:
            async with self.client.stream("POST", f"{settings.base_url}/chat/completions",
                    headers=self.headers,
                    json={"model": settings.chat_model, "messages": messages,
                          "temperature": temperature, "max_tokens": max_tokens, "stream": True}) as response:
                if response.is_error:
                    await response.aread()
                    raise ModelError(f"Chat request failed ({response.status_code})")
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                        choices = chunk.get("choices", [])
                        if not choices:
                            continue
                        delta = choices[0].get("delta", {}).get("content")
                    except (ValueError, AttributeError, KeyError, IndexError, TypeError) as exc:
                        raise ModelError("Chat service returned an invalid streaming response") from exc
                    if isinstance(delta, str) and delta:
                        yield delta
        except ModelError:
            raise
        except httpx.HTTPError as exc:
            raise ModelError(f"Chat service is unavailable ({type(exc).__name__})") from exc

    async def close(self):
        await self.client.aclose()

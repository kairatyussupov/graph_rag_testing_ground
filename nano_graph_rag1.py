import httpx
import numpy as np
from openai import AsyncOpenAI, APIConnectionError, RateLimitError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# Local llama-server settings (start it before running this script)
LOCAL_BASE_URL = "http://localhost:8080/v1"
LOCAL_MODEL = "llama3"

local_client = AsyncOpenAI(
    api_key="no-key-needed",
    base_url=LOCAL_BASE_URL,
    http_client=httpx.AsyncClient(verify=False),
)

# Patch nano-graphrag's internal client before importing GraphRAG
import nano_graphrag._llm as _llm
_llm.global_openai_async_client = local_client

from nano_graphrag import GraphRAG
from nano_graphrag.base import BaseKVStorage
from nano_graphrag._utils import compute_args_hash, wrap_embedding_func_with_attrs


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
)
async def local_llm_complete(prompt, system_prompt=None, history_messages=[], **kwargs):
    hashing_kv: BaseKVStorage = kwargs.pop("hashing_kv", None)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})

    args_hash = compute_args_hash(LOCAL_MODEL, messages)
    if hashing_kv is not None:
        cached = await hashing_kv.get_by_id(args_hash)
        if cached is not None:
            return cached["return"]

    response = await local_client.chat.completions.create(
        model=LOCAL_MODEL, messages=messages
    )
    result = response.choices[0].message.content

    if hashing_kv is not None:
        await hashing_kv.upsert({args_hash: {"return": result, "model": LOCAL_MODEL}})
        await hashing_kv.index_done_callback()
    return result


# Local embeddings via sentence-transformers (no API needed)
from sentence_transformers import SentenceTransformer
_embed_model = SentenceTransformer("all-MiniLM-L6-v2")  # ~80MB, downloads once

@wrap_embedding_func_with_attrs(embedding_dim=384, max_token_size=512)
async def local_embedding(texts: list[str]) -> np.ndarray:
    return _embed_model.encode(texts, convert_to_numpy=True)


rag = GraphRAG(
    working_dir="./my_graph_rag",
    best_model_func=local_llm_complete,
    cheap_model_func=local_llm_complete,
    embedding_func=local_embedding,
)

rag.insert("""
Alice works at Google.
Google has headquarters in Mountain View.
Bob works at Microsoft.
Microsoft is located in Redmond.
""")

answer = rag.query("Where does Alice work?")
print(answer)

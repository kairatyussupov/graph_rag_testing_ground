import os
import httpx
from openai import OpenAI
from nano_graphrag import GraphRAG, QueryParam

client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="dummy",
    http_client=httpx.Client(verify=False)  # 🔥 critical fix
)

os.environ["OPENAI_API_BASE"] = "http://localhost:8080/v1"
os.environ["OPENAI_API_KEY"] = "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"
os.environ["OPENAI_VERIFY_SSL"] = "0"

rag = GraphRAG("./my_graph_rag")

rag.insert("""
Alice works at Google.
Google has headquarters in Mountain View.
Bob works at Microsoft.
Microsoft is located in Redmond.
""")

# answer = rag.query(
#     "Where does Alice work?",
#     param=QueryParam(mode="local")
# )

# print(answer)
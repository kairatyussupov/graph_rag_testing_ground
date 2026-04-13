from llama_cpp import Llama

# Path to your GGUF model
model_path = "/Users/kairat.yussupov/llama/llama.cpp/models/Meta-Llama-3-8B-Instruct.Q4_K_M.gguf"

# Load the model
llm = Llama(model_path=model_path)

# Test prompt
prompt = "Hello! Explain recursion in simple terms."

output = llm(prompt, max_tokens=150)

# Print LLaMA output
print("=== LLaMA Response ===")
print(output['choices'][0]['text'])

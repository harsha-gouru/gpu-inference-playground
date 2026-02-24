"""Standard prompt sets for consistent benchmarking."""

SHORT_PROMPTS = [
    "Explain what a GPU is in one sentence.",
    "What is the capital of France?",
    "Write a haiku about machine learning.",
    "What is 2 + 2?",
    "Define entropy in one line.",
]

MEDIUM_PROMPTS = [
    "Explain the transformer architecture and why it replaced RNNs for NLP tasks.",
    "Write a Python function to find the longest common subsequence of two strings and explain the approach.",
    "Compare and contrast supervised, unsupervised, and reinforcement learning with examples.",
    "Explain how backpropagation works step by step for a simple neural network.",
    "Describe the key differences between GPT, BERT, and T5 architectures.",
]

LONG_PROMPTS = [
    "Write a detailed tutorial on building a REST API with FastAPI, including authentication, database integration, and deployment. Cover each step thoroughly.",
    "Explain the complete lifecycle of training a large language model from data collection through RLHF, covering all major stages in detail.",
]

# For perplexity evaluation
REFERENCE_TEXT = (
    "The transformer architecture, introduced in the paper 'Attention Is All You Need', "
    "revolutionized natural language processing by replacing recurrent layers with self-attention "
    "mechanisms. This allows the model to process all positions in a sequence simultaneously, "
    "leading to significant improvements in training speed and the ability to capture long-range "
    "dependencies. The key innovation is the multi-head attention mechanism, which allows the "
    "model to jointly attend to information from different representation subspaces at different "
    "positions. Combined with positional encodings, layer normalization, and feed-forward networks, "
    "transformers have become the foundation for models like GPT, BERT, and T5."
)

BATCH_PROMPTS = SHORT_PROMPTS + MEDIUM_PROMPTS + LONG_PROMPTS + [
    "List three benefits of open-source software.",
    "What is gradient descent?",
    "Explain MapReduce in simple terms.",
    "How does a hash table work?",
]

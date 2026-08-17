LLM from Scratch — GPT-Style Transformer

A GPT-style autoregressive language model implemented from scratch using Python and PyTorch to understand the core architecture and working principles behind modern Large Language Models (LLMs).

The project focuses on implementing the fundamental components of a Transformer-based language model rather than relying on a pre-built LLM architecture.

🚀 Project Overview

This project implements a simplified GPT-style Transformer capable of autoregressive next-token prediction.

The main objective was to understand how an LLM works internally, including:

Tokenization
Token embeddings
Positional encoding
Multi-Head Self-Attention
Feed-Forward Neural Networks
Transformer blocks
Causal masking
Autoregressive decoding
Next-token prediction
Text generation
🏗️ Architecture

The overall pipeline is:

Input Text
    ↓
BPE Tokenization
    ↓
Token IDs
    ↓
Token Embeddings
    +
Positional Encoding
    ↓
Transformer Blocks
    ├── Multi-Head Self-Attention
    ├── Causal Masking
    ├── Feed-Forward Network
    └── Residual Connections + Layer Normalization
    ↓
Language Model Head
    ↓
Next-Token Prediction
    ↓
Autoregressive Text Generation
🔑 Key Components
1. Custom BPE Tokenizer

A Byte Pair Encoding (BPE) based tokenizer is used to convert text into token representations that can be processed by the model.

The tokenizer:

Converts text into tokens
Maps tokens to integer IDs
Converts token IDs back into text
Handles subword-level representations
2. Token Embeddings

Each token ID is converted into a dense vector representation using an embedding layer.

3. Positional Encoding

Since self-attention does not inherently understand the order of tokens, positional information is added to the token embeddings.

This allows the model to distinguish between different token positions in a sequence.

4. Multi-Head Self-Attention

The Transformer uses multiple attention heads to allow the model to learn relationships between different tokens in the input sequence.

The attention mechanism is based on:

Attention(Q, K, V)
= softmax(QKᵀ / √dₖ)V

where:

Q = Query
K = Key
V = Value
5. Causal Masking

A causal attention mask prevents the model from looking at future tokens while predicting the current token.

This makes the architecture suitable for autoregressive language modeling.

6. Transformer Blocks

Each Transformer block contains:

Multi-Head Self-Attention
Feed-Forward Network
Residual connections
Layer normalization

Multiple blocks can be stacked to increase model capacity.

7. Autoregressive Decoding

During text generation, the model predicts one token at a time.

Input tokens
     ↓
Predict next token
     ↓
Append token
     ↓
Predict next token
     ↓
Repeat

This allows the model to generate text sequentially.

8. Beam Search

Beam-search decoding can be used to explore multiple candidate sequences during generation and select a high-probability output.

🛠️ Technologies
Python
PyTorch
NumPy
Transformer Architecture
Self-Attention
BPE Tokenization
Deep Learning
Language Modeling
📁 Project Structure
LLM-from-Scratch/
│
├── gpt.py
├── README.md
└── requirements.txt
⚙️ Installation

Clone the repository:

git clone https://github.com/Ushasree1357/LLM-from-Scratch.git
cd LLM-from-Scratch

Install the required dependencies:

pip install torch numpy

If a requirements.txt file is available:

pip install -r requirements.txt
▶️ Running the Project

Run the Python implementation:

python gpt.py

The implementation can then be used to train/test the Transformer and generate text according to the functionality implemented in the script.

🧠 Learning Objectives

This project was developed to gain a deeper understanding of the internal architecture of Large Language Models.

Key concepts explored include:

How tokenization works
How embeddings represent tokens
How positional information is incorporated
How self-attention works
How multiple attention heads capture different relationships
Why causal masking is required for GPT-style models
How Transformer blocks are constructed
How autoregressive text generation works
How decoding strategies affect generated text
📊 Model Flow
Text
 ↓
Tokenizer
 ↓
Token IDs
 ↓
Embedding Layer
 ↓
Positional Information
 ↓
Multi-Head Attention
 ↓
Feed-Forward Network
 ↓
Transformer Blocks
 ↓
Linear Projection
 ↓
Softmax
 ↓
Next Token
🔬 Why Build an LLM From Scratch?

Modern LLM frameworks provide high-level abstractions that make model development easier, but implementing the core architecture from scratch provides a deeper understanding of:

Transformer internals
Attention mechanisms
Training objectives
Sequence modeling
Text generation
Model optimization

This project was therefore created as a foundation-model engineering project to understand the components that power modern GPT-style models.

🔮 Future Improvements

Possible improvements include:

Larger training datasets
Larger Transformer architecture
Improved tokenizer
GPU training optimization
Mixed-precision training
Learning-rate scheduling
Checkpoint management
Validation and evaluation metrics
Temperature-based sampling
Top-k sampling
Top-p sampling
Web/API interface for text generation
👩‍💻 Author

Gowni Ushasree

AI/ML Engineer | Generative AI | LLMs | RAG | AI Agents

GitHub: https://github.com/Ushasree1357

📌 Note

This project is intended for educational and engineering exploration of GPT-style Transformer architecture and demonstrates the core concepts behind autoregressive language models.

import os
import requests
import tiktoken
import numpy as np

# A generic, highly accurate Byte-Pair Encoding (BPE) Data Preparation Script
# GPT-2 BPE tokenizer is standard for production-level LLMs

data_dir = os.path.dirname(__file__)
input_file_path = os.path.join(data_dir, 'input.txt')

# If the user hasn't provided custom data yet, we generate a high-quality academic sample dataset
if not os.path.exists(input_file_path):
    print("No input.txt found. Generating a custom academic AI dataset...")
    sample_data = """
# Deep Learning and Artificial Intelligence: A Primer

## Introduction to Neural Architectures
Artificial neural networks (ANNs) represent a class of machine learning models structurally inspired by the biological brain. The core components of these models are neurons, organized into discrete layers: an input layer, hidden layers, and an output layer. When processing data, information propagates forward through the network. Each connection carries a weight, which is dynamically adjusted during a process known as backpropagation.

## Natural Language Processing (NLP)
The field of NLP has been revolutionized by the Transformer architecture. Introduced in 2017, the Transformer relies heavily on a mechanism called 'self-attention'. Self-attention allows language models to evaluate the contextual importance of each word in a sequence relative to all other words, granting the AI an unprecedented understanding of context, grammar, and nuance.

## The Role of Byte-Pair Encoding (BPE)
Modern large language models do not process text character-by-character. Instead, they use algorithms like Byte-Pair Encoding (BPE). BPE strategically breaks words down into common sub-word tokens. This vastly expands the model's vocabulary and cognitive capability, allowing it to predict responses with high accuracy while maintaining grammatical structure. By utilizing an advanced BPE tokenization scheme, this custom architecture achieves significantly higher coherence compared to primitive character-level recurrent networks.

## Ethical AI and Future Horizons
As the parameters of these models scale from millions to billions, emergent capabilities are observed. However, this necessitates strict alignment protocols securely embedding ethical constraints into the foundation of the network. Future state-of-the-art models will merge multimodal processing—interpreting images, video, and text simultaneously—while preserving high computational efficiency.
"""
    # Multiply the text to give the model enough context to learn from (creates a ~150kb synthetic dataset)
    with open(input_file_path, 'w', encoding='utf-8') as f:
        f.write((sample_data * 500))

# 1. Read the raw text data
with open(input_file_path, 'r', encoding='utf-8') as f:
    data = f.read()

print(f"Total dataset length: {len(data):,} characters")

# 2. Split data into Training and Validation (90% Train, 10% Val)
n = len(data)
train_data = data[:int(n*0.9)]
val_data = data[int(n*0.9):]

# 3. Tokenize the text using production-grade BPE
enc = tiktoken.get_encoding("gpt2")
train_ids = enc.encode_ordinary(train_data)
val_ids = enc.encode_ordinary(val_data)
print(f"Train dataset size: {len(train_ids):,} tokens")
print(f"Validation dataset size: {len(val_ids):,} tokens")

# 4. Save to binary files for ultra-fast GPU training loading
train_ids = np.array(train_ids, dtype=np.uint16)
val_ids = np.array(val_ids, dtype=np.uint16)
train_ids.tofile(os.path.join(data_dir, 'train.bin'))
val_ids.tofile(os.path.join(data_dir, 'val.bin'))

print("Data preparation complete. Ready for model training.")

# NanoGPT Interactive Studio

This project is a complete suite for training, fine-tuning, and interacting with custom autoregressive language models (GPT architectures). 

It features a streamlined backend for training models (derived from Andrej Karpathy's nanoGPT) and an **Interactive Streamlit UI** for prompting and generating text natively in your browser.

![UI Banner](assets/nanogpt.jpg)

## Features
- **Train Custom LLMs:** Train character-level or BPE tokenized models from scratch.
- **Pre-trained Weights:** Seamlessly load OpenAI's original GPT-2 weights (`gpt2`, `gpt2-medium`, `gpt2-xl`).
- **Interactive Web Interface:** A premium dark-mode gradient UI to chat with and prompt your models in real-time.

## Installation & Setup

1. Install the required dependencies:
```bash
pip install torch numpy transformers datasets tiktoken wandb tqdm streamlit
```

2. Run the Interactive Studio UI:
```bash
streamlit run app.py
```

## How to Train a Model (Quick Start)

If you'd like to train your own miniature LLM on a custom dataset (like Shakespeare), you can run the following automated scripts:

```bash
# 1. Prepare the dataset tokens
python data/shakespeare_char/prepare.py

# 2. Train the model (Run on GPU or CPU)
python train.py config/train_shakespeare_char.py
```
Once your model finishes training (it takes about ~3 minutes on a GPU), you can instantly load it inside the Web UI by selecting `resume (local char/model)` from the settings sidebar!

## License
Core model architecture architecture distributed under the MIT License (see `LICENSE` file).

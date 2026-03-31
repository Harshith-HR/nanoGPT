# LLM Research Studio
### Proprietary Machine Learning & Generative AI Platform

Welcome to **LLM Research Studio**, a cutting-edge environment engineered for training, finetuning, and interacting with high-performance autoregressive Base-Models. 

Unlike primitive character-level networks, this platform utilizes robust **Byte-Pair Encoding (BPE)** tokenization schemes (via `tiktoken`) and an optimized multi-headed self-attention backbone. This ensures mathematically precise context windows, accelerated convergence, and vastly superior grammatical accuracy during continuous text generation.

---

## Architecture Highlight
*   **Tokenization:** Advanced GPT-2 BPE vocab encoding (50,304 tokens).
*   **Architecture:** PyTorch-based Transformer Neural Network (configurable Multi-head Attention layers).
*   **Generation Engine:** Customizable Top-K masking and Variable Temperature Sampling.
*   **Serving:** Real-time inferencing GUI powered by Streamlit processing.

---

## 🚀 Quickstart Guide

This platform is specifically designed to train on your own, proprietary text data.

### 1. Installation
Install the required machine-learning dependencies:
```bash
pip install torch numpy transformers datasets tiktoken wandb tqdm streamlit
```

### 2. Formulate Your Dataset
Place your raw text data (anything from research papers, scraped websites, to sci-fi books) into the data preparation pipeline:
1. Copy your text into a file named `input.txt`
2. Place `input.txt` directly into the `data/custom_dataset/` folder. *(If you don't provide one, the system will automatically generate a sample high-density academic AI corpus for you to test with).*

### 3. Initialize the Vector Space
Prepare and tokenize your dataset. This script translates raw text into highly compressed mathematical token integers.
```bash
python data/custom_dataset/prepare.py
```

### 4. Engage Neural Training
Start the training sequence. This uses a high-efficiency configuration file tailored for proprietary datasets:
```bash
python train.py config/train_custom.py
```
*(Pro tip: For maximum performance, run this command on a GPU-enabled infrastructure like Google Colab).*

---

## 💬 The Generation Interface

Once training converges (or if you simply want to test the pre-trained endpoints), launch the real-time inference GUI:
```bash
streamlit run app.py
```
*   Select **`resume (Custom Model)`** to interface directly with the neural weights you just trained!
*   Select **`gpt2-large`** to ping OpenAI's massive 774M parameter backbone.
*   Use the interactive Chat UI to inject prompts and command context generation!

---
*(Note for cloud deployments: If running Streamlit in a secure cloud container like Colab, you may need to forward the proxy using Cloudflare tunneling)*:
```python
# Launch Streamlit securely over a Cloudflare Tunnel
import subprocess
import time
!wget -q -nc https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
!chmod +x cloudflared-linux-amd64
subprocess.Popen(["streamlit", "run", "app.py", "--server.enableCORS", "false"])
time.sleep(3)
!./cloudflared-linux-amd64 tunnel --url http://127.0.0.1:8501
```

---
*Created by Harshith-HR*

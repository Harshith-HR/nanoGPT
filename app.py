import streamlit as st
import os
import pickle
from contextlib import nullcontext
import torch
import tiktoken
from model import GPTConfig, GPT

# -----------------------------------------------------------------------------
# Streamlit App Configuration
# -----------------------------------------------------------------------------
st.set_page_config(page_title="nanoGPT Playground", page_icon="🤖", layout="centered", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
.stApp { font-family: 'Inter', sans-serif; }
.hero { text-align: center; padding: 2rem 1rem 1.5rem 1rem; margin-bottom: 1rem; }
.hero h1 {
    font-size: 2.8rem; font-weight: 800;
    background: linear-gradient(135deg, #6366f1, #8b5cf6, #a855f7);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0.3rem; letter-spacing: -0.02em;
}
.hero p { color: #94a3b8; font-size: 1rem; }
.badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 6px 14px; border-radius: 999px; font-size: 0.8rem; font-weight: 600; margin-bottom: 1rem;
}
.badge-ready { background: rgba(34,197,94,0.12); color: #22c55e; border: 1px solid rgba(34,197,94,0.2); }
.badge-dot {
    width: 8px; height: 8px; border-radius: 50%; background: #22c55e;
    animation: pulse-dot 2s ease-in-out infinite;
}
@keyframes pulse-dot {
    0%,100% { opacity:1; transform:scale(1); }
    50% { opacity:0.5; transform:scale(0.8); }
}
.welcome-card {
    background: linear-gradient(135deg, rgba(99,102,241,0.08), rgba(168,85,247,0.08));
    border: 1px solid rgba(99,102,241,0.15); border-radius: 16px;
    padding: 1.5rem; margin-bottom: 1.5rem;
}
.welcome-card h3 { margin-bottom: 0.75rem; font-size: 1.1rem; }
.welcome-card p { color: #94a3b8; font-size: 0.9rem; margin-bottom: 0.5rem; }
.example-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 0.75rem; }
.chip {
    background: rgba(99,102,241,0.1); border: 1px solid rgba(99,102,241,0.2);
    border-radius: 10px; padding: 8px 14px; font-size: 0.82rem; color: #c4b5fd;
}
.stChatMessage { border-radius: 14px !important; margin-bottom: 0.5rem !important; }
.sidebar-title { font-size: 1.15rem; font-weight: 700; color: #a78bfa; margin-bottom: 0.5rem; }
.model-card {
    background: rgba(99,102,241,0.08); border: 1px solid rgba(99,102,241,0.15);
    border-radius: 12px; padding: 1rem; margin-top: 0.5rem;
}
.model-card p { color: #94a3b8; font-size: 0.85rem; margin: 0.25rem 0; }
.model-card strong { color: #c4b5fd; }
.metric-row { display: flex; gap: 8px; margin-top: 0.5rem; }
.metric-item {
    flex: 1; background: rgba(30,30,46,0.5); border: 1px solid rgba(99,102,241,0.1);
    border-radius: 10px; padding: 8px 10px; text-align: center;
}
.metric-value { font-size: 1rem; font-weight: 700; color: #a78bfa; }
.metric-label { font-size: 0.65rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Model Logic Core
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model (this might take a minute)...")
def load_model(init_from='gpt2', out_dir='out', device='cpu'):
    device_type = 'cuda' if 'cuda' in device else 'cpu'
    dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
    ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
    ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
    
    if init_from == 'resume':
        ckpt_path = os.path.join(out_dir, 'ckpt.pt')
        if not os.path.exists(ckpt_path):
            return None, None, None, None
        checkpoint = torch.load(ckpt_path, map_location=device)
        gptconf = GPTConfig(**checkpoint['model_args'])
        model = GPT(gptconf)
        state_dict = checkpoint['model']
        unwanted_prefix = '_orig_mod.'
        for k,v in list(state_dict.items()):
            if k.startswith(unwanted_prefix):
                state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
        model.load_state_dict(state_dict)
        
        load_meta = False
        if 'config' in checkpoint and 'dataset' in checkpoint['config']:
            meta_path = os.path.join('data', checkpoint['config']['dataset'], 'meta.pkl')
            load_meta = os.path.exists(meta_path)
            
        if load_meta:
            with open(meta_path, 'rb') as f:
                meta = pickle.load(f)
            stoi, itos = meta['stoi'], meta['itos']
            encode = lambda s: [stoi[c] for c in s]
            decode = lambda l: ''.join([itos[i] for i in l])
        else:
            enc = tiktoken.get_encoding("gpt2")
            encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
            decode = lambda l: enc.decode(l)
    elif init_from.startswith('gpt2'):
        model = GPT.from_pretrained(init_from, dict(dropout=0.0))
        enc = tiktoken.get_encoding("gpt2")
        encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
        decode = lambda l: enc.decode(l)
    else:
        return None, None, None, None

    model.eval()
    model.to(device)
    return model, encode, decode, ctx

def generate_text(model, encode, decode, ctx, prompt, max_new_tokens, temperature, top_k, device):
    # Format the prompt exactly like the training data so the model knows the pattern
    formatted_prompt = f"Question: {prompt}\nAnswer:"
    start_ids = encode(formatted_prompt)
    x = (torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...])
    with torch.no_grad():
        with ctx:
            y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
            # Decode only the newly generated tokens (not the prompt)
            raw_output = decode(y[0][x.shape[1]:].tolist())

    # Stop at the end-of-answer token or if a new Question: starts
    end_token = "<|endofanswer|>"
    if end_token in raw_output:
        raw_output = raw_output.split(end_token)[0]
    if "Question:" in raw_output:
        raw_output = raw_output.split("Question:")[0]

    return raw_output.strip()


# -----------------------------------------------------------------------------
# UI Assembly
# -----------------------------------------------------------------------------

# Sidebar
with st.sidebar:
    st.markdown('<p class="sidebar-title">Settings</p>', unsafe_allow_html=True)
    
    # Model Configuration
    model_choice = st.selectbox("Model", ["resume (Custom Model)", "gpt2", "gpt2-medium", "gpt2-large"])
    init_from = "resume" if "resume" in model_choice else model_choice
    
    out_dir = 'out'
    if init_from == "resume":
        out_dir = st.text_input("Local Out Dir", value="out-custom")
        
    device_choice = st.selectbox("Device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    
    st.markdown("---")
    st.markdown('<p class="sidebar-title">Generation Params</p>', unsafe_allow_html=True)
    max_new_tokens = st.slider("Max New Tokens", min_value=10, max_value=1000, value=250)
    temperature = st.slider("Temperature", min_value=0.1, max_value=2.0, value=0.8, step=0.1)
    top_k = st.slider("Top K", min_value=1, max_value=500, value=200)

    # Sidebar Stats/Model Card
    st.markdown(f'''
    <div class="model-card">
        <p><strong>Config:</strong> nanoGPT Wrapper</p>
        <p><strong>Device:</strong> {"CUDA GPU" if device_choice == "cuda" else "CPU"}</p>
        <p><strong>Model:</strong> {init_from}</p>
    </div>
    ''', unsafe_allow_html=True)

    # Sidebar Metric Row
    st.markdown(f'''
    <div class="metric-row">
        <div class="metric-item">
            <div class="metric-value">{max_new_tokens}</div>
            <div class="metric-label">Tokens</div>
        </div>
        <div class="metric-item">
            <div class="metric-value">{temperature}</div>
            <div class="metric-label">Temp</div>
        </div>
    </div>
    ''', unsafe_allow_html=True)


# Main Page Hero
st.markdown('<div class="hero"><h1>LLM Research Studio</h1><p>Proprietary Base-Model Generation Interface</p></div>', unsafe_allow_html=True)

try:
    model, encode, decode, ctx = load_model(init_from=init_from, out_dir=out_dir, device=device_choice)
except Exception as e:
    model, encode, decode, ctx = None, None, None, None
    st.error(f"Error loading model: {e}")

if model is None:
    if init_from == 'resume':
        st.error(f"Failed to load user model from directory: `{out_dir}`. Have you run the training script yet?")
    else:
        st.error(f"Failed to load model {init_from}.")
else:
    # Status Badge
    st.markdown('<div style="text-align:center"><span class="badge badge-ready"><span class="badge-dot"></span> Model Ready</span></div>', unsafe_allow_html=True)
    
    # Welcome Card
    st.markdown('''
    <div class="welcome-card">
        <h3>Welcome to the Engine!</h3>
        <p>This engine utilizes Byte-Pair Encoding (BPE) for advanced contextual responses. Try prompting the system using concepts embedded within your custom dataset:</p>
        <div class="example-chips">
            <span class="chip">Artificial intelligence represents</span>
            <span class="chip">The mechanism of self-attention</span>
            <span class="chip">Ethical AI protocols</span>
        </div>
    </div>
    ''', unsafe_allow_html=True)

    # Chat State Initialization
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    # Display Chat History
    for msg in st.session_state["messages"]:
        st.chat_message(msg["role"]).markdown(msg["content"])

    # Chat Input
    if prompt := st.chat_input("Type your message here..."):
        # Display user message instantly
        st.session_state["messages"].append({"role": "user", "content": prompt})
        st.chat_message("user").markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Model is generating..."):
                try:
                    # Provide the most recent prompt (context could be stringed together for bigger models)
                    generated_output = generate_text(
                        model=model, 
                        encode=encode, 
                        decode=decode, 
                        ctx=ctx, 
                        prompt=prompt, 
                        max_new_tokens=max_new_tokens, 
                        temperature=temperature, 
                        top_k=top_k, 
                        device=device_choice
                    )
                    
                    st.markdown(generated_output)
                    st.session_state["messages"].append({"role": "assistant", "content": generated_output})
                except Exception as e:
                    st.error(f"Generation failed: {e}")

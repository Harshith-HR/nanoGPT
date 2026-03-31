# Advanced Custom Dataset Training Configuration
# Designed for rapid convergence on academic and proprietary datasets using BPE tokenization.

out_dir = 'out-custom'
eval_interval = 250   # evaluate validation loss
eval_iters = 200      # smooth out evaluation over batches
log_interval = 10     # terminal logging frequency

always_save_checkpoint = False

wandb_log = False
wandb_project = 'custom-bpe-network'
wandb_run_name = 'run-1'

dataset = 'custom_dataset'
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256 # context length

# Network Architecture (High performance, low footprint)
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

learning_rate = 1e-3
max_iters = 2000
lr_decay_iters = 2000
min_lr = 1e-4
beta2 = 0.99

warmup_iters = 100

# device optimizations will automatically be set via launch command (e.g. cuda vs cpu)

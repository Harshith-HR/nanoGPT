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
gradient_accumulation_steps = 4
batch_size = 16
block_size = 256 # context length

# Network Architecture (High performance, low footprint)
n_layer = 4
n_head = 4
n_embd = 256
dropout = 0.4

learning_rate = 1e-3
max_iters = 700
lr_decay_iters = 700
min_lr = 1e-4
beta2 = 0.99

warmup_iters = 100

# device optimizations will automatically be set via launch command (e.g. cuda vs cpu)

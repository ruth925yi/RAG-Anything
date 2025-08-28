# config/train_my_corpus_bpe_cpu.py
# Minimal, CPU-friendly training config for nanoGPT, with clear comments.
# Designed for small runs now, but easy to scale later.

# === Data ===
# Directory produced by your prepare.py:
data_dir = 'data/my_corpus'

# === Logging & checkpoints ===
out_dir = 'out-my-corpus-cpu'   # where checkpoints and logs go
eval_interval = 200             # how often to run eval (in steps)
eval_iters = 100                # how many minibatches per eval
log_interval = 10               # how often to print train logs
always_save_checkpoint = True   # save even if val loss didn't improve

# === Model size (small for CPU) ===
block_size = 128                # context length (tokens)
n_layer = 4
n_head  = 4
n_embd  = 256
dropout = 0.0                   # keep 0.0 for deterministic small runs
bias    = False                 # use bias in LayerNorm/Linear if you like (nanoGPT default: False)

# === Optimization ===
batch_size = 8                  # if CPU is slow or RAM tight, try 4
gradient_accumulation_steps = 1 # increase if you want larger effective batch
learning_rate = 3e-4
max_iters = 2000                # increase for longer training
weight_decay = 0.1
grad_clip = 1.0

# === LR schedule ===
decay_lr = True
warmup_iters = 100
lr_decay_iters = max_iters      # cosine decay down to min_lr over training
min_lr = 3e-5

# === Initialization ===
# 'scratch' = train from random init. Later you can try 'gpt2' to finetune.
init_from = 'scratch'

# === Device / dtype ===
device = 'cpu'                  # switch to 'cuda' when you move to GPU
dtype  = 'float32'              # on GPU later consider 'bfloat16' or 'float16'
compile = False                 # PyTorch compile is not helpful on CPU small runs

# === Reproducibility ===
seed = 1337

# === Weights & Biases (optional) ===
wandb_log = False               # set True to log to Weights & Biases
wandb_project = 'nanogpt'
wandb_run_name = 'my-corpus-cpu'

# === Notes ===
# To scale up later:
# - Increase n_layer/n_head/n_embd and block_size.
# - Switch device='cuda', dtype='bfloat16' (or 'float16' if appropriate), compile=True.
# - Increase batch_size and/or gradient_accumulation_steps.
# - Use a larger dataset prepared by your streamed prepare.py if needed.


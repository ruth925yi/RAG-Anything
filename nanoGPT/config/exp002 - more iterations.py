# auto-generated config for exp002 - more iterations
dataset = 'my_corpus'
data_dir = 'data/my_corpus'

out_dir = 'runs/exp002 - more iterations'
eval_interval = 100
eval_iters = 50
log_interval = 10
always_save_checkpoint = True

# --- Model size (keep small for CPU) ---
block_size = 32
n_layer = 3
n_head  = 3
n_embd  = 192
dropout = 0.0
bias = False

# --- Optimization ---
batch_size = 4
gradient_accumulation_steps = 1
learning_rate = 0.0003
max_iters = 800
weight_decay = 0.1
grad_clip = 1.0

# --- LR schedule (warmup + cosine decay) ---
decay_lr = True
warmup_iters = max(50, 100)
lr_decay_iters = max_iters
min_lr = 2.9999999999999997e-05

# --- Init & device ---
init_from = 'scratch'
device = 'cpu'
dtype  = 'float32'
compile = False

# --- Reproducibility ---
seed = 1337

# --- (Optional) W&B logging ---
wandb_log = False
wandb_project = 'nanogpt'
wandb_run_name = 'exp002 - more iterations'

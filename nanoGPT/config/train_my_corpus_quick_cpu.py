# config/train_my_corpus_quick_cpu.py
# Tiny/quick run on CPU to smoke-test the pipeline end-to-end.

# === Data ===
dataset = 'my_corpus'
data_dir = 'data/my_corpus'

# === Logging & checkpoints ===
out_dir = 'out-my-corpus-quick'
eval_interval = 100
eval_iters = 50
log_interval = 10
always_save_checkpoint = True

# === Smaller model for quick CPU run ===
block_size = 32
n_layer = 3
n_head  = 3
n_embd  = 192
dropout = 0.0
bias    = False

# === Optimization ===
batch_size = 4
gradient_accumulation_steps = 1
learning_rate = 3e-4
max_iters = 400         # short run
weight_decay = 0.1
grad_clip = 1.0

# === LR schedule ===
decay_lr = True
warmup_iters = 50
lr_decay_iters = max_iters
min_lr = 3e-5

# === Initialization ===
init_from = 'scratch'

# === Device / dtype ===
device = 'cpu'
dtype  = 'float32'
compile = False

# === Reproducibility ===
seed = 1337

# === W&B (optional) ===
wandb_log = False
wandb_project = 'nanogpt'
wandb_run_name = 'my-corpus-quick'



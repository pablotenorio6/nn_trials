import os
import torch

# Global vars
vocab_size = 65
batch_size = os.getenv('BATCH_SIZE', 64) # how many independent sequences/batches we process in parallel
block_size = os.getenv('BLOCK_SIZE', 256) # the size of the batch that goes into the transformer, of type n tokens
eval_interval = 500
eval_iters = 100
n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.2
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
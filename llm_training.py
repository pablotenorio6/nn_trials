import torch
import torch.nn as nn
import torch.optim as optim
import logging
from config import *
from model_class import GPT

logging.basicConfig(level=logging.INFO)
torch.manual_seed(1337)

# Load and prepare text data
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# Create character level tokenization
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# Prepare data
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(mode: str):
    data = train_data if mode == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss(model: nn.Module):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            a, b = get_batch(split)
            __, loss = model(a, b)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

def llm_training():
    model = GPT()
    m = model.to(device)
    optimizer = optim.Adam(m.parameters(), lr=0.0001, weight_decay=1e-5)

    print(sum(p.numel() for p in m.parameters()) / 1e6, 'M parameters')

    for iter in range(3000):
        if iter % eval_interval == 0:
            losses = estimate_loss(m)
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        x, y = get_batch('train')
        _, loss = m(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    logging.info('Entrenamiento completado')
    torch.save(m.state_dict(), 'models/llm_model.pth')

if __name__ == '__main__':
    llm_training() 
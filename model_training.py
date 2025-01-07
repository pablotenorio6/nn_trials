import pandas as pd
import torch
import torch.nn as nn
import os
import torch.optim as optim
import logging
import numpy as np

from config import *
from model_class import SimpleModel, GPT

logging.basicConfig(level=logging.INFO)

torch.manual_seed(1337)


# Get Data
data = pd.read_csv('test_data.csv')
input_data = np.random.randint(0, 1001, size=1000)
output_data = np.sqrt(input_data)
x_tensor = torch.tensor(input_data, dtype=torch.float32).unsqueeze(1)  # Entrada (como columna)
y_tensor = torch.tensor(output_data, dtype=torch.float32).unsqueeze(1)# Salida (como columna)


# Function to get multiple batches of data at the same time to train the nn
# In this case the x, y batches are
def get_batch_simple(mode: str):
    n = int(0.9*len(data))
    a = data[:n] if mode == 'train' else data[n:]
    idx = torch.randint(len(a)-block_size, (batch_size,))
    x = torch.stack([x_tensor[i:i+block_size] for i in idx])
    y = torch.stack([y_tensor[i:i+block_size] for i in idx])
    x, y = x.to(device), y.to(device)
    return x, y


def get_batch(mode: str):
    # generate a small batch of data of inputs x and targets y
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

def simple_nn():
    net = SimpleModel(150).to(device)
    loss_func = torch.nn.MSELoss()
    optimizer  = optim.Adam(net.parameters(), lr=0.0001, weight_decay=1e-5)
    samples = []

    for iter in range(10000):

        # every once in a while evaluate the loss on train and val sets
        if iter % eval_interval == 0:
            losses = estimate_loss(net)
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        # Get a batch
        x, y = get_batch('train')

        # Evaluate its loss
        _, loss = net(x, y)
        optimizer.zero_grad(set_to_none=True)

        # Run backwards pass
        loss.backward()
        optimizer.step()


    logging.info('Entrenamiento completado')

    torch.save(net.state_dict(), 'models/sqrt_model.pth')

# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# here are all the unique characters that occur in this text
chars = sorted(list(set(text)))
vocab_size = len(chars)
# create a mapping from characters to integers
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))  # first 90% will be train, rest val
train_data = data[:n]
val_data = data[n:]

def llm_training():
    # Train and test splits
    model = GPT()
    m = model.to(device)
    optimizer = optim.Adam(m.parameters(), lr=0.0001, weight_decay=1e-5)

    # print the number of parameters in the model
    print(sum(p.numel() for p in m.parameters()) / 1e6, 'M parameters')

    for iter in range(3000):

        # every once in a while evaluate the loss on train and val sets
        if iter % eval_interval == 0:
            losses = estimate_loss(m)
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        # Get a batch
        x, y = get_batch('train')

        # Evaluate its loss
        _, loss = m(x, y)
        optimizer.zero_grad(set_to_none=True)

        # Run backwards pass
        loss.backward()
        optimizer.step()

    logging.info('Entrenamiento completado')

    torch.save(m.state_dict(), 'models/llm_model.pth')


if __name__ == '__main__':
    llm_training()
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import logging
import numpy as np
from config import *
from model_class import SimpleModel

logging.basicConfig(level=logging.INFO)
torch.manual_seed(1337)

# Get Data
data = pd.read_csv('test_data.csv')
input_data = np.random.randint(0, 1001, size=1000)
output_data = np.sqrt(input_data)
x_tensor = torch.tensor(input_data, dtype=torch.float32).unsqueeze(1)
y_tensor = torch.tensor(output_data, dtype=torch.float32).unsqueeze(1)

def get_batch_simple(mode: str):
    n = int(0.9*len(input_data))
    if mode == 'train':
        indices = range(0, n)
    else:
        indices = range(n, len(input_data))
    
    idx = torch.randint(len(indices), (batch_size,))
    x = x_tensor[idx]
    y = y_tensor[idx]
    
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss(model: nn.Module):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            a, b = get_batch_simple(split)
            __, loss = model(a, b)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

def simple_nn():
    net = SimpleModel(150).to(device)
    loss_func = torch.nn.MSELoss()
    optimizer = optim.Adam(net.parameters(), lr=0.0001, weight_decay=1e-5)
    samples = []

    for iter in range(10000):
        if iter % eval_interval == 0:
            losses = estimate_loss(net)
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        x, y = get_batch_simple('train')
        _, loss = net(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    logging.info('Entrenamiento completado')
    torch.save(net.state_dict(), 'models/sqrt_model.pth')

if __name__ == '__main__':
    simple_nn() 
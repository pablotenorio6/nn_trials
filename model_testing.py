import numpy as np
import torch

from model_class import SimpleModel
import logging

logging.basicConfig(level=logging.INFO)


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

test = SimpleModel(150)
test.load_state_dict(torch.load('models/sqrt_model.pth'))
test.eval()

y_pred = test(torch.tensor([[870]], dtype=torch.float32))
print(y_pred)
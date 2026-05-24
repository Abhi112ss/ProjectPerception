import torch
print(torch.cuda.is_available())
torch.zeros(1).cuda()
print(torch.__version__)

import paddle

print(f"PyTorch version: {torch.__version__}")
print(f"PyTorch sees GPU: {torch.cuda.is_available()}")

print(f"Paddle version: {paddle.__version__}")
print(f"Paddle sees GPU: {paddle.device.is_compiled_with_cuda()}")
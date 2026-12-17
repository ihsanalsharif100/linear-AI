import torch
from torch import nn

x = torch.linspace(-5, 5, 100).unsqueeze(1)   # shape (100, 1)
y = x * 7

model = nn.Linear(1, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

for epoch in range(500):
    loss = nn.functional.mse_loss(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"w = {model.weight.item():.3f}, b = {model.bias.item():.3f}")
    with torch.no_grad():
        print(model(torch.tensor([[10.0]])).item())   #25

    if(epoch == 499):
        x = float(input("chose a number:"))
        y = x * 7
        print(f"the correct answer is {y}")
        with torch.no_grad():
            print(model(torch.tensor([[x]])).item())

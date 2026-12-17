import torch
from torch import nn

length = 1000 #the length of the trenning

def math(x):
    return x * 2 / 7 

x = torch.linspace(-5, 5, 1000).unsqueeze(1)
y = math(x)

model = nn.Linear(1, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

for epoch in range(length):
    loss = nn.functional.mse_loss(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"w = {model.weight.item():.3f}, b = {model.bias.item():.3f}")
    with torch.no_grad():
        print(model(torch.tensor([[10.0]])).item())

    if(epoch == length-1):
        x = float(input("choose a number:"))
        y = math(x)
        print(f"the correct answer is {y}")
        with torch.no_grad():
            answer = model(torch.tensor([[x]])).item()
print("")
print(f"ai answer:{answer}")
print("")
print("made by ihsan and mohamad")

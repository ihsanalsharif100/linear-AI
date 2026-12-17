# linear-ai
this is a simple single ai neuron program that predicts the result of a linear math equation

# How it works
1. imports torch
```python
import torch
from torch import nn
```
this part imports the needed libraries

2. math function
```python
def math(x):
    return x * 2 / 7 
```
this part is the equation it could be any linear equation

3. setting up the training data
```python
x = torch.linspace(-5, 5, 1000).unsqueeze(1)
y = math(x)
```
in here x is a list of 1000 numbers between -5 and 5
y is the x list but after the equation has been done to the entire list

4. training
```python
for epoch in range(length):
    loss = nn.functional.mse_loss(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```
this trains the ai

5. left out parts
```python
length = 1000 #the length of the trenning
```
this is the 4th line of code and it's explained by the comment
```python
print(f"w = {model.weight.item():.3f}, b = {model.bias.item():.3f}")#this line isn't important

with torch.no_grad():#this just prints the ai's answer for 10 could be changed to anything
print(model(torch.tensor([[10.0]])).item())

if(epoch == length-1):#this part just asks the user for input to test the ai it could be moved to run after the loop
  x = float(input("choose a number:"))
  y = math(x)
  print(f"the correct answer is {y}")
  with torch.no_grad():
    answer = model(torch.tensor([[x]])).item()
```
##### the way the left-out parts work is left out in the comments

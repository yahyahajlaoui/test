#===================please note : this is just for testing the node============================
import torch
import torch.nn as nn
import torch.optim as optim
import time

# ----- DEVICE -----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ----- CREATE A BIGGER SYNTHETIC DATASET -----
# 3000 batches × batch_size 128 → HEAVY ENOUGH FOR 5–10 MIN RUN
num_batches = 3000
batch_size = 128
input_dim = 256
output_dim = 10

inputs = torch.randn(num_batches, batch_size, input_dim).to(device)
targets = torch.randint(0, output_dim, (num_batches, batch_size)).to(device)

# ----- MODEL (DEEPER + MORE PARAMETERS) -----
model = nn.Sequential(
    nn.Linear(input_dim, 512),
    nn.ReLU(),
    nn.Linear(512, 512),
    nn.ReLU(),
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Linear(256, output_dim)
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0008)

# ----- TRAINING LOOP -----
num_epochs = 20  # Adjust this for more or less duration

print("\nStarting long training...\n")

for epoch in range(num_epochs):
    epoch_loss = 0.0
    start = time.time()

    for batch in range(num_batches):
        x = inputs[batch]
        y = targets[batch]

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

        # Print every 200 batches
        if batch % 200 == 0:
            print(f"Epoch {epoch+1}/{num_epochs} - Batch {batch}/{num_batches} - Loss: {loss.item():.4f}")

    duration = time.time() - start
    print(f"\nEpoch {epoch+1} DONE — Avg Loss: {epoch_loss/num_batches:.4f} — Time: {duration:.2f}s\n")

print("Training finished!")
#===================please note : this is just for testing the node============================
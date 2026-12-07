**Title:** `[FAQ] Homework 8: "ValueError: Target size ... must be the same as input size" with BCEWithLogitsLoss after adapting the PyTorch workshop loop`

**Question:**

I adapted the PyTorch workshop's training loop for Homework 8. Why does `loss = criterion(outputs, labels)` fail with "ValueError: Target size (torch.Size([20])) must be the same as input size (torch.Size([20, 1]))", or with "RuntimeError: result type Float can't be cast to the desired output type Long" after I add `.unsqueeze(1)`?

**Answer:**

Convert the labels once at the top of the loop (training and evaluation), so the loss and the accuracy both use them:

```python
correct = 0
for images, labels in train_loader:
    labels = labels.float().unsqueeze(1)   # (20,) int64 -> (20, 1) float32
    optimizer.zero_grad()
    logits = model(images)                 # (20, 1)
    loss = criterion(logits, labels)
    loss.backward()
    optimizer.step()
    correct += ((torch.sigmoid(logits) >= 0.5) == labels).sum().item()
```

Alternatively, use `model(images).squeeze(1)` with `labels.float()`. Don't convert only inside the loss call: the accuracy line then compares `(20, 1)` with `(20,)`, which silently broadcasts to `(20, 20)` and gives an "accuracy" around 10.

Why: the workshop uses `CrossEntropyLoss`, which takes the `DataLoader`'s int64 `(batch,)` labels as-is. The homework's `BCEWithLogitsLoss` needs float targets with the same shape as the logits, `(batch, 1)`. See [BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html).
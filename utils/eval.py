import torch
import torch.nn as nn
import numpy as np
from utils import globalvar as gl

# Evaluate classification loss and accuracy.
def test(model, loader):
    DEVICE = gl.get_value('DEVICE')
    logger = gl.get_value('logger')

    model.eval()
    total_loss, correct = 0, 0
    size = 0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model.get_fc_features(inputs)
            loss = criterion(outputs, labels)
            preds = torch.max(outputs, 1)[1]

            total_loss += loss.item() * inputs.size(0)
            correct += torch.sum(preds == labels.data).item()
            size += inputs.size(0)
        avg_loss = total_loss / size
        avg_acc = 100.0 * float(correct) / size

    logger.info(f'Test set: Average loss: {avg_loss:.6f}, Accuracy: {correct}/{size} ({avg_acc:.2f}%)')

    if hasattr(logger, 'handlers'):
        for handler in logger.handlers:
            handler.flush()

    return avg_loss, avg_acc

# Collect predicted class labels.
def predict(model, loader):
    DEVICE = gl.get_value('DEVICE')
    model.eval()
    labels = []
    with torch.no_grad():

        for inputs, _ in loader:
            inputs = inputs.to(DEVICE)
            outputs = model.get_fc_features(inputs)
            preds = torch.max(outputs, 1)[1].tolist()
            labels += preds
    return labels

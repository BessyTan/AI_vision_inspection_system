import csv
import os

os.makedirs("logs", exist_ok=True)
with open("logs/training_metrics.csv", "a", newline="") as f:
    writer = csv.writer(f)
    if f.tell() == 0:
        writer.writerow(["epoch", "loss", "val_acc"])
    writer.writerow([epoch + 1, epoch_loss, val_acc])

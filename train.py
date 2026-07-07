import os
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import config
from dataset import SatelliteDataset
from models import create_swinir_model
from losses import get_loss
from utils import download_weights

def train():
    print(f"Using device: {config.DEVICE}")
    
    # Optional: Download pre-trained weights if fine-tuning
    download_weights(config.PRETRAINED_WEIGHTS_URL, config.PRETRAINED_WEIGHTS_PATH)

    # 1. Dataset & DataLoader
    train_dataset = SatelliteDataset(
        hr_dir=os.path.join(config.DATASET_DIR, "train", "HR") if os.path.exists(os.path.join(config.DATASET_DIR, "train", "HR")) else config.HR_DIR,
        lr_dir=os.path.join(config.DATASET_DIR, "train", "LR") if os.path.exists(os.path.join(config.DATASET_DIR, "train", "LR")) else config.LR_DIR,
        scale=config.SCALE_FACTOR,
        patch_size=config.PATCH_SIZE,
        mode="train"
    )
    
    if len(train_dataset) == 0:
        print("Error: Training dataset is empty. Please add HR images to the dataset/HR folder.")
        return

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0, # set to 0 for Windows CPU stability
        drop_last=True
    )

    # 2. Model, Loss, Optimizer
    model = create_swinir_model(
        scale=config.SCALE_FACTOR,
        pretrained_path=config.PRETRAINED_WEIGHTS_PATH,
        device=config.DEVICE
    )
    
    criterion = get_loss("l1").to(config.DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    # 3. Logging
    writer = SummaryWriter(log_dir=os.path.join(config.BASE_DIR, "runs"))

    # 4. Training Loop
    print("Starting training...")
    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        
        # Use tqdm for progress bar
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{config.EPOCHS}")
        for lr_imgs, hr_imgs in pbar:
            lr_imgs = lr_imgs.to(config.DEVICE)
            hr_imgs = hr_imgs.to(config.DEVICE)

            optimizer.zero_grad()
            sr_imgs = model(lr_imgs)
            
            loss = criterion(sr_imgs, hr_imgs)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({"Loss": f"{loss.item():.4f}"})
            
        avg_loss = epoch_loss / len(train_loader)
        writer.add_scalar("Loss/train", avg_loss, epoch)
        
        print(f"Epoch [{epoch}/{config.EPOCHS}] Average Loss: {avg_loss:.4f}")
        
        # Save checkpoint periodically
        if epoch % 5 == 0 or epoch == config.EPOCHS:
            save_path = os.path.join(config.MODELS_DIR, f"swinir_epoch_{epoch}.pth")
            torch.save(model.state_dict(), save_path)
            print(f"Model saved to {save_path}")

    writer.close()
    print("Training finished.")

if __name__ == "__main__":
    train()

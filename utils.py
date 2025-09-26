import torch
import config
import os
from torchvision.utils import save_image

def save_some_examples(gen_P, gen_V, val_loader, epoch, folder):
    vangogh, photo = next(iter(val_loader))
    vangogh, photo = vangogh.to(config.DEVICE), photo.to(config.DEVICE)
    
    gen_P.eval()
    gen_V.eval()
    
    if not os.path.exists(folder):
        os.makedirs(folder)
        
    with torch.no_grad():
        fake_vangogh = gen_V(photo)
        cycle_photo = gen_P(fake_vangogh)
        fake_photo = gen_P(vangogh)
        cycle_vangogh = gen_V(fake_photo)

        photo = photo * 0.5 + 0.5
        vangogh = vangogh * 0.5 + 0.5
        fake_photo = fake_photo * 0.5 + 0.5
        fake_vangogh = fake_vangogh * 0.5 + 0.5
        cycle_photo = cycle_photo * 0.5 + 0.5
        cycle_vangogh = cycle_vangogh * 0.5 + 0.5
        
        img_sample = torch.cat(
            [photo, fake_vangogh, cycle_photo, vangogh, fake_photo, cycle_vangogh], dim=0
        )
        
        save_path = os.path.join(folder, f"epoch_{epoch}.png")
        save_image(img_sample, save_path, nrow=3, normalize=False)

    gen_P.train()
    gen_V.train()

def save_checkpoint(model, optimizer, filename="my_checkpoint.pth.tar"):
    print("=> Saving checkpoint")
    checkpoint = {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict()}
    torch.save(checkpoint, filename)

def load_checkpoint(checkpoint_file, model, optimizer, lr):
    if os.path.exists(checkpoint_file):
        print("=> Loading checkpoint")
        checkpoint = torch.load(checkpoint_file, map_location=config.DEVICE)
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
    else:
        print(f"=> No checkpoint found at {checkpoint_file}")

def log_losses(epoch, losses, log_file):
    log_message = f"Epoch {epoch}: " + ", ".join([f"{key}: {value:.4f}" for key, value in losses.items()])
    print(log_message)
    with open(log_file, "a") as f:
        f.write(log_message + "\n")


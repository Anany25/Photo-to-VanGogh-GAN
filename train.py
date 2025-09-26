import torch
from dataset import VanGoghDataset
from utils import save_checkpoint, log_losses, save_some_examples
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import config
from tqdm import tqdm
from model import Generator, Discriminator
import os

def train_fn(disc_V, disc_P, gen_P, gen_V, loader, opt_disc, opt_gen, l1, mse, d_scaler, g_scaler):
    loop = tqdm(loader, leave=True)

    epoch_losses = {
        "D_V_loss": [], "D_P_loss": [], "G_loss": [], "adv_V_loss": [], 
        "adv_P_loss": [], "cycle_V_loss": [], "cycle_P_loss": [], 
        "identity_V_loss": [], "identity_P_loss": []
    }

    for idx, (vangogh, photo) in enumerate(loop):
        vangogh = vangogh.to(config.DEVICE)
        photo = photo.to(config.DEVICE)

        # Train Discriminators
        with torch.amp.autocast("cuda"):
            fake_photo = gen_P(vangogh)
            D_V_real = disc_V(vangogh)
            D_V_fake = disc_V(fake_photo.detach())
            D_V_real_loss = mse(D_V_real, torch.ones_like(D_V_real))
            D_V_fake_loss = mse(D_V_fake, torch.zeros_like(D_V_fake))
            D_V_loss = D_V_real_loss + D_V_fake_loss

            fake_vangogh = gen_V(photo)
            D_P_real = disc_P(photo)
            D_P_fake = disc_P(fake_vangogh.detach())
            D_P_real_loss = mse(D_P_real, torch.ones_like(D_P_real))
            D_P_fake_loss = mse(D_P_fake, torch.zeros_like(D_P_fake))
            D_P_loss = D_P_real_loss + D_P_fake_loss
            
            D_loss = (D_V_loss + D_P_loss) / 2

        opt_disc.zero_grad()
        d_scaler.scale(D_loss).backward()
        d_scaler.step(opt_disc)
        d_scaler.update()

        # Train Generators
        with torch.amp.autocast("cuda"):
            D_V_fake = disc_V(fake_photo)
            D_P_fake = disc_P(fake_vangogh)
            loss_G_V = mse(D_V_fake, torch.ones_like(D_V_fake))
            loss_G_P = mse(D_P_fake, torch.ones_like(D_P_fake))

            cycle_vangogh = gen_V(fake_photo)
            cycle_photo = gen_P(fake_vangogh)
            cycle_vangogh_loss = l1(vangogh, cycle_vangogh)
            cycle_photo_loss = l1(photo, cycle_photo)

            identity_vangogh = gen_V(vangogh)
            identity_photo = gen_P(photo)
            identity_vangogh_loss = l1(vangogh, identity_vangogh)
            identity_photo_loss = l1(photo, identity_photo)

            G_loss = (
                loss_G_V + loss_G_P
                + cycle_vangogh_loss * config.LAMBDA_CYCLE
                + cycle_photo_loss * config.LAMBDA_CYCLE
                + identity_vangogh_loss * config.LAMBDA_IDENTITY
                + identity_photo_loss * config.LAMBDA_IDENTITY
            )

        opt_gen.zero_grad()
        g_scaler.scale(G_loss).backward()
        g_scaler.step(opt_gen)
        g_scaler.update()
        
        epoch_losses["D_V_loss"].append(D_V_loss.item())
        epoch_losses["D_P_loss"].append(D_P_loss.item())
        epoch_losses["G_loss"].append(G_loss.item())
        epoch_losses["adv_V_loss"].append(loss_G_V.item())
        epoch_losses["adv_P_loss"].append(loss_G_P.item())
        epoch_losses["cycle_V_loss"].append(cycle_vangogh_loss.item())
        epoch_losses["cycle_P_loss"].append(cycle_photo_loss.item())
        epoch_losses["identity_V_loss"].append(identity_vangogh_loss.item())
        epoch_losses["identity_P_loss"].append(identity_photo_loss.item())
        
        loop.set_postfix(D_loss=D_loss.item(), G_loss=G_loss.item())

    avg_losses = {key: sum(value) / len(value) for key, value in epoch_losses.items()}
    return avg_losses

def main():
    os.makedirs(config.CHECKPOINTS_DIR, exist_ok=True)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    disc_V = Discriminator(in_channels=3).to(config.DEVICE)
    disc_P = Discriminator(in_channels=3).to(config.DEVICE)
    gen_P = Generator(img_channels=3, num_residuals=9).to(config.DEVICE)
    gen_V = Generator(img_channels=3, num_residuals=9).to(config.DEVICE)

    opt_disc = optim.Adam(list(disc_V.parameters()) + list(disc_P.parameters()), lr=config.LEARNING_RATE, betas=(0.5, 0.999))
    opt_gen = optim.Adam(list(gen_P.parameters()) + list(gen_V.parameters()), lr=config.LEARNING_RATE, betas=(0.5, 0.999))
    
    lambda_rule = lambda epoch: 1.0 - max(0, epoch - config.NUM_EPOCHS / 2) / (config.NUM_EPOCHS / 2)
    scheduler_gen = torch.optim.lr_scheduler.LambdaLR(opt_gen, lr_lambda=lambda_rule)
    scheduler_disc = torch.optim.lr_scheduler.LambdaLR(opt_disc, lr_lambda=lambda_rule)

    L1 = nn.L1Loss()
    mse = nn.MSELoss()

    g_scaler = torch.amp.GradScaler("cuda")
    d_scaler = torch.amp.GradScaler("cuda")

    train_dataset = VanGoghDataset(root_vangogh=config.TRAIN_DIR_A, root_photo=config.TRAIN_DIR_B, transform=config.transforms)
    val_dataset = VanGoghDataset(root_vangogh=config.VAL_DIR_A, root_photo=config.VAL_DIR_B, transform=config.transforms)
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, pin_memory=True)
    
    torch.backends.cudnn.benchmark = True
    
    with open(config.LOG_FILE, "w") as f:
        f.write("Starting new training session with LSGAN and Resize-Conv.\n")

    for epoch in range(config.NUM_EPOCHS):
        losses = train_fn(disc_V, disc_P, gen_P, gen_V, train_loader, opt_disc, opt_gen, L1, mse, d_scaler, g_scaler)
        
        scheduler_gen.step()
        scheduler_disc.step()
        
        log_losses(epoch, losses, config.LOG_FILE)

        if config.SAVE_MODEL:
            save_checkpoint(gen_V, opt_gen, filename=os.path.join(config.CHECKPOINTS_DIR, f"gen_v.pth.tar"))
            save_checkpoint(gen_P, opt_gen, filename=os.path.join(config.CHECKPOINTS_DIR, f"gen_p.pth.tar"))
            save_checkpoint(disc_V, opt_disc, filename=os.path.join(config.CHECKPOINTS_DIR, f"disc_v.pth.tar"))
            save_checkpoint(disc_P, opt_disc, filename=os.path.join(config.CHECKPOINTS_DIR, f"disc_p.pth.tar"))

        save_some_examples(gen_P, gen_V, val_loader, epoch, folder=config.RESULTS_DIR)

if __name__ == "__main__":
    main()


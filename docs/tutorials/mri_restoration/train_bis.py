import os
import yaml
import argparse
import pprint

import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from dataset import fastMriData, kspace_mask
from models.deepnet_mri import DeepNetMRI
from utils import get_params


def main(cfg):
    # -----------------------
    # Sanity checks
    # -----------------------
    required_keys = [
        'data_folder', 'res_dir', 'kspace_shape',
        'acceleration_factor', 'epochs', 'batch_size',
        'lr', 'device', 'model'
    ]
    for k in required_keys:
        if cfg.get(k) is None:
            raise ValueError(f"Missing config key: {k}")

    os.makedirs(cfg['res_dir'], exist_ok=True)

    # -----------------------
    # Save config
    # -----------------------
    with open(os.path.join(cfg['res_dir'], 'train_config.yaml'), 'w') as f:
        yaml.dump(cfg, f)

    # -----------------------
    # Mask
    # -----------------------
    mask_path = os.path.join(cfg['res_dir'], 'kspace_mask.pt')
    if os.path.exists(mask_path):
        mask = torch.load(mask_path)
    else:
        np.random.seed(cfg.get('seed', 0))
        mask = kspace_mask(
            cfg['kspace_shape'],
            acceleration_factor=cfg['acceleration_factor']
        )
        torch.save(mask, mask_path)

    # -----------------------
    # Dataset / Loader
    # -----------------------
    train_dataset = fastMriData(
        cfg['data_folder'],
        mask=mask,
        mean=cfg.get('data_mean', 0.0),
        std=cfg.get('data_std', 1.0)
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=cfg['batch_size'],
        shuffle=True
    )

    # -----------------------
    # Model
    # -----------------------
    model_cfg = cfg['model']
    model = DeepNetMRI(
        n_channels=2,
        nc=model_cfg.get('nc', 5),
        nd=model_cfg.get('nd', 5),
        nf=model_cfg.get('nf', 64),
        kernel_size=model_cfg.get('kernel_size', 3),
        noise_level=model_cfg.get('noise_level', None)
    )

    params = get_params(model)
    print(f"Total parameters: {params / 1e6:.2f} M")

    # -----------------------
    # Optimizer / Loss
    # -----------------------
    optimizer = optim.Adam(model.parameters(), lr=float(cfg['lr']))
    criterion = torch.nn.L1Loss()

    # -----------------------
    # Device
    # -----------------------
    device = 'cuda' if cfg['device'] == 'cuda' and torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    mask = mask.to(device)

    # -----------------------
    # Training loop
    # -----------------------
    model.train()
    best_loss = float('inf')
    metrics = {'train': {'loss': []}}

    print("Start training...")
    for epoch in range(cfg['epochs']):
        epoch_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg['epochs']}")

        for image, kspace, target_image, _ in loop:
            # Shapes:
            # image        : (B, 2, H, W)
            # kspace       : (B, H, W) complex
            # target_image : (B, 2, H, W)

            image = image.to(device)
            kspace = kspace.to(device)
            target_image = target_image.to(device)

            optimizer.zero_grad()

            # image: (H, W) or (B, H, W)
            if image.dim() == 2:
                # single image: (H, W)
                image = image.unsqueeze(0)          # (1, H, W) -> batch dim
                image = torch.cat([image, torch.zeros_like(image)], dim=1)  # (1, 2, H, W)
            elif image.dim() == 3:
                # batch of single-channel images: (B, H, W)
                image = image.unsqueeze(1)          # (B, 1, H, W)
                image = torch.cat([image, torch.zeros_like(image)], dim=1)  # (B, 2, H, W)
            elif image.dim() == 4 and image.shape[1] == 1:
                # already (B,1,H,W)
                image = torch.cat([image, torch.zeros_like(image)], dim=1)  # (B, 2, H, W)

            pred = model(image, kspace, mask)
            loss = criterion(pred[:, 0, :, :], target_image)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            loop.set_postfix(L1_loss=loss.item())

        epoch_loss /= len(train_loader)
        metrics['train']['loss'].append(epoch_loss)

        print(f"Epoch {epoch+1} | L1 loss: {epoch_loss:.6f}")

        # -----------------------
        # Save best model
        # -----------------------
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(
                {
                    'epoch': epoch,
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict()
                },
                os.path.join(cfg['res_dir'], 'best_model.pth_deep_net_mri.tar')
            )

        # # -----------------------
        # # Early stop + visualize
        # # -----------------------
        # if cfg.get('min_loss') is not None and epoch_loss < cfg['min_loss']:
        #     print("Early stopping at loss:", epoch_loss)
        #     fig, ax = plt.subplots(1, 2)
        #     ax[0].imshow(pred[0, 0].detach().cpu(), cmap='gray')
        #     ax[1].imshow(target_image[0, 0].cpu(), cmap='gray')
        #     plt.show()
        #     break


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg_file', type=str, required=True)
    args = parser.parse_args()

    with open(args.cfg_file, 'r') as f:
        cfg = yaml.safe_load(f)

    pprint.pprint(cfg)
    main(cfg)

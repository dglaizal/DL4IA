import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepNetMRI(nn.Module):
    """
    Re-implementation of DeepNetMRI for Dynamic MRI Reconstruction:
    https://github.com/js3611/Deep-MRI-Reconstruction/tree/master
    https://arxiv.org/pdf/1703.00555

    Quote from the paper:
    "Our CNN takes in a two-channeled image $\mathbb{R}^{\sqrt{n} \times \sqrt{n} \times 2},
    where each channel stores real and imaginary parts of the undersampled image.
    Based on literature, we used the following network architecture for CNN, illus-
    trated in Figure 1: it has $n_d - 1$ convolution layers $C_i$, which are all followed by
    Rectifier Linear Units (ReLU) as a choice of nonlinearity. For each of them, we
    used a kernel size k = 3 [23] and the number of filters were set to nf = 64. The
    network is followed by another convolution layer $C_{rec}$ with kernel size k = 3 and
    $n_f$ = 2, which projects the extracted representation back to image domain. We
    also used residual connection [5], which sums the output of the CNN module
    with its input. Finally, we form a cascading network by using the DC layers
    interleaved with the CNN reconstruction modules. For our experiment, we chose
    $n_d$ = 5 and $n_c$ = 5." $n_c$ is the number of cascaded CNNs.
    """
    def __init__(self, n_channels=2, nc=5, nd=5, nf=64, kernel_size=3, noise_level=None):
        super(DeepNetMRI, self).__init__()

        self.n_channels = n_channels

        self.cascaded_cnns = nn.ModuleList([
            CNN(n_channels, nd, nf, kernel_size) for _ in range(nc)
        ])

        self.dc_layer = DataConsistency(noise_level)

    def forward(self, x, kspace, mask):
        for cnn in self.cascaded_cnns:
            # 1. CNN de-aliasing
            x = cnn(x)

            # 2. Data Consistency: enforce measured k-space
            x = self.dc_layer(x, kspace, mask)

        return x  # (B, 2, H, W)


class DataConsistency(nn.Module):
    """ Data consistency layer as described in https://arxiv.org/pdf/1703.00555.
    Re-implementation of DataConsistencyInKspace in 
    https://github.com/js3611/Deep-MRI-Reconstruction/blob/master/cascadenet_pytorch/kspace_pytorch.py.
    """
    def __init__(self, noise_level):
        super(DataConsistency, self).__init__()
        if noise_level is None:
            self.noise_level = None
        else:
            self.noise_level = float(noise_level)

    def forward(self, image: torch.Tensor, kspace: torch.Tensor, mask: torch.Tensor):
        image_cplx = torch.view_as_complex(
            image.permute(0,2,3,1).contiguous()
        ) #(B,2,H,W) -> complex

        k_est = torch.fft.fftn(image_cplx, dim=(-2,-1))
        k_est_shift = torch.fft.fftshift(k_est, dim=(-2,-1))

        mask = mask.bool()

        if self.noise_level is None:
            k_dc = torch.where(mask, kspace, k_est_shift)
        else:
            lambda_dc = 1.0 / (self.noise_level * self.noise_level)
            k_dc = torch.where(
                mask,
                (k_est_shift + lambda_dc * kspace) / (1.0 + lambda_dc),
                k_est_shift
            )

        k_dc = torch.fft.ifftshift(k_dc, dim=(-2,-1))
        image_res = torch.fft.ifftn(k_dc, dim=(-2,-1))

        image_res = torch.view_as_real(image_res)
        image_res = image_res.permute(0,3,1,2).contiguous().float()

        return image_res #(B,2,H,W)

      

class CNN(nn.Module):
    """2D convolutional network with one residual connection.
    """
    def __init__(self, n_channels, nd=5, nf=64, kernel_size=3):
        super(CNN, self).__init__()
        assert nd > 1, "CNN should have at least 2 layers."
        
        # First layer: input -> nf feature maps + ReLU
        in_layer = nn.Sequential(
            nn.Conv2d(
                in_channels=n_channels, 
                out_channels=nf, 
                kernel_size=kernel_size, 
                padding=kernel_size//2),
            nn.ReLU()
        )

        out_layer = nn.Conv2d(
            in_channels=nf,
            out_channels=n_channels,
            kernel_size=kernel_size,
            padding=kernel_size//2
        )

        if nd == 2:
            self.layers = nn.ModuleList([in_layer, out_layer])
        else:
            int_layers = [
                nn.Sequential(
                    nn.Conv2d(in_channels=nf, out_channels=nf, kernel_size=kernel_size, padding=kernel_size//2),
                    nn.ReLU()
                ) for _ in range(nd - 2)
            ]
            self.layers = nn.ModuleList([in_layer] + int_layers + [out_layer])

    def forward(self, x):
        residual = x
        for layer in self.layers:
            x = layer(x)
        # Residual connection
        x = x + residual
        return x
import torch
import torch.nn as nn
import torch.nn.functional as F


class Automap(nn.Module):
    def __init__(self, m, K, dim_bottleneck=64, conv_channels=64):
        """PyTorch implementation of AUTOMAP
        Zhu, B., Liu, J. Z., Cauley, S. F., Rosen, B. R., & Rosen, M. S. (2018). 
        Image reconstruction by domain-transform manifold learning. Nature, 555(7697), 487-492
        """
        super().__init__()
        self.m = m
        self.K = K
        self.fc1 = nn.Linear(in_features = 2*m, out_features = 64)
        self.fc2 = nn.Linear(in_features = dim_bottleneck, out_features = K*K)
        self.layer_norm = nn.LayerNorm(K**2)
        # x.view (K,K)
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()

        self.conv1 = nn.Conv2d(in_channels = 1, out_channels = dim_bottleneck, kernel_size = 5, stride=1, padding = 2)
        self.conv2 = nn.Conv2d(in_channels = dim_bottleneck, out_channels = dim_bottleneck, kernel_size = 5, stride=1, padding = 2)
        self.tconv = nn.ConvTranspose2d(in_channels = dim_bottleneck, out_channels = 1, kernel_size = 7, stride=1,padding =3)

    def forward(self, kspace, mask):
        kspace_real = torch.view_as_real(kspace)

        mask = mask.bool()                         # 0/1 -> bool
        mask = mask.expand(1, 320, 320)                # (B,H,W)
        mask = mask.unsqueeze(-1).expand(-1,-1,-1,2)  # (B,H,W,2)

        # Keep only sampled points (mask==1)
        x = kspace_real[mask]                      # 1D tensor of all kept values
        x = x.view(1, -1)                          # (B, 2*m_sampled)

        #print(x.shape)

        x = self.tanh(self.fc1(x))
        x = self.layer_norm(self.fc2(x))
        x = x.view(-1,1,self.K,self.K)
        x = self.tanh(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.tconv(x)
        return x.squeeze(1)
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

        #Save the parameters of the model 
        self.m = m #size of the kspace array after masking and removing the columns with 0 as values
        self.K = K #Size of the kspace array

        #Architecture of the modele based on the description in the paper 

        # linear layer to go from 2m dimension (two times the value of m becuase m is complex) to a hidden dimension of 64 (not 2500 like in the paper)
        self.fc1 = nn.Linear(in_features = 2*m, out_features = dim_bottleneck) 
        #linear layer to go from a hidden dimension of 64 to a hidden dimension of K*K 
        self.fc2 = nn.Linear(in_features = dim_bottleneck, out_features = K*K)
        #Layer for normalisation with an input of dimension K*K
        self.layer_norm = nn.LayerNorm(K**2)

        #two different activation functions 
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()

        #2 different conv Layers. They bothreturn dim_bottleneck (64) channels.Padding and stride are the same as the one used in the article 
        self.conv1 = nn.Conv2d(in_channels = 1, out_channels = dim_bottleneck, kernel_size = 5, stride=1, padding = 2)
        self.conv2 = nn.Conv2d(in_channels = dim_bottleneck, out_channels = dim_bottleneck, kernel_size = 5, stride=1, padding = 2)
        #One deconvolution layer that aggregates the values from the 64 channel into 1 while keeping the same size. this is the layer producing the output from the extracted features
        self.tconv = nn.ConvTranspose2d(in_channels = dim_bottleneck, out_channels = 1, kernel_size = 7, stride=1,padding =3)

    def forward(self, kspace, mask):
        #kspace is in complex, so first things is to transform it into a real number so it can be used in NN
        kspace_real = torch.view_as_real(kspace) #dimension from (Batch,Height,Width) to (Batch,Height,Width,2) because of complex and real part 

        mask = mask.bool()   #change the mask into a boolean from (0,1) to (False,True)                    
        mask = mask.expand(1, 320, 320) #modify the size of the mask to fit the dimension of kspace (Batch,Height,Width)
        
        # add one dimension with unsqueeze (B,H,W,1) and expand it to both dimension (real and complex)
        # final dimension is (B,H,W,2)
        mask = mask.unsqueeze(-1).expand(-1,-1,-1,2)  

        # Keep only points where (mask==1)
        x = kspace_real[mask]                      # x is a 1D tensor that contains all the values where (mask==1)
        # reshape it to get the correct dimension (B, 2*m_sampled) which is the dimension of the input of the first layer
        x = x.view(1, -1)                          

        #apply the different layer and transformation just as stated in the article.
        x = self.tanh(self.fc1(x))
        x = self.layer_norm(self.fc2(x))
        x = x.view(-1,1,self.K,self.K)
        x = self.tanh(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.tconv(x)
        #return x without the channel dimension, x is dimension (B,H,W)
        return x.squeeze(1)
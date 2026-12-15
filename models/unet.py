import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    Convolutional Block with double convolution and batch normalization
    """
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class MultiTaskUNet(nn.Module):
    """
    Multi-Task U-Net with segmentation and classification heads

    The mask is returned before sigmoid, this is more stable for training
    """
    def __init__(self, in_channels=1, out_channels=1, num_classes=3):
        super(MultiTaskUNet, self).__init__()

        # Encoder path
        self.enc1 = ConvBlock(in_channels, 64)
        self.enc2 = ConvBlock(64, 128)
        self.enc3 = ConvBlock(128, 256)
        self.enc4 = ConvBlock(256, 512)

        # Bottleneck
        self.bottleneck = ConvBlock(512, 1024)

        # Decoder path
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(1024, 512)  # 512 + 512 = 1024 due to skip connection

        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(512, 256)   # 256 + 256 = 512 due to skip connection

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(256, 128)   # 128 + 128 = 256 due to skip connection

        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(128, 64)    # 64 + 64 = 128 due to skip connection

        # Final segmentation layer
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

        # Classification head
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1024, 512),  # Increased first layer size for better feature extraction
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),       # Increased dropout for better regularization
            nn.Linear(512, 256),   # Added extra layer for deeper classification network
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

        # Max pooling operation
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Initialize weights for better convergence
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # The image is halved 4 times
        if x.shape[-1] % 16 or x.shape[-2] % 16:
            raise ValueError(f"Image size {tuple(x.shape[-2:])} must be a multiple of 16")

        # Encoder path with skip connections
        e1 = self.enc1(x)
        e2 = self.enc2(self.maxpool(e1))
        e3 = self.enc3(self.maxpool(e2))
        e4 = self.enc4(self.maxpool(e3))

        # Bottleneck
        b = self.bottleneck(self.maxpool(e4))

        # Classification head
        c = self.classifier(self.pool(b))

        # Standard U-Net decoder path
        d1 = self.dec1(torch.cat([self.up1(b), e4], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d1), e3], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d2), e2], dim=1))
        d4 = self.dec4(torch.cat([self.up4(d3), e1], dim=1))

        # Final segmentation
        return self.final_conv(d4).float(), c.float()

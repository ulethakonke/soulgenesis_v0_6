# soulgenesis_cnn.py
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image

# Set page config
st.set_page_config(
    page_title="SoulGenesis CNN - Complex Image Compression",
    page_icon="🚀",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #6c5ce7;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #a29bfe;
        margin-bottom: 1rem;
    }
    .metric-box {
        background-color: #2d3436;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# CNN Model Definition
class CNNEncoder(nn.Module):
    def __init__(self, soul_dim=256, in_channels=3):
        super().__init__()
        self.net = nn.Sequential(
            # 64x64 → 32x32
            nn.Conv2d(in_channels, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # 32x32 → 16x16
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # 16x16 → 8x8
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # 8x8 → 4x4
            nn.Conv2d(256, 512, 4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            
            nn.Flatten(),
            nn.Linear(512 * 4 * 4, soul_dim)
        )
    
    def forward(self, x):
        return self.net(x)

class CNNDecoder(nn.Module):
    def __init__(self, soul_dim=256, out_channels=3):
        super().__init__()
        self.initial_size = 4
        self.initial_channels = 512
        
        self.fc = nn.Linear(soul_dim, self.initial_channels * self.initial_size * self.initial_size)
        
        self.net = nn.Sequential(
            # 4x4 → 8x8
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # 8x8 → 16x16
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # 16x16 → 32x32
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # 32x32 → 64x64
            nn.ConvTranspose2d(64, out_channels, 4, stride=2, padding=1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, self.initial_channels, self.initial_size, self.initial_size)
        return self.net(x)

class SoulGenesisCNN(nn.Module):
    def __init__(self, soul_dim=256, in_channels=3, out_channels=3):
        super().__init__()
        self.encoder = CNNEncoder(soul_dim, in_channels)
        self.decoder = CNNDecoder(soul_dim, out_channels)
    
    def forward(self, x):
        soul_seed = self.encoder(x)
        reconstructed = self.decoder(soul_seed)
        return reconstructed, soul_seed

# Simple color dataset for CIFAR-like images
class ColorShapeDataset(Dataset):
    def __init__(self, num_samples=1000, img_size=64):
        self.num_samples = num_samples
        self.img_size = img_size
        self.data = self._generate_color_shapes()
    
    def _generate_color_shapes(self):
        images = []
        for i in range(self.num_samples):
            # Create RGB image
            img = np.zeros((3, self.img_size, self.img_size), dtype=np.float32)
            
            shape_type = i % 6
            color_channel = i % 3
            
            # Different colored shapes
            if shape_type == 0:  # Red circle
                y, x = np.ogrid[-self.img_size//2:self.img_size//2, -self.img_size//2:self.img_size//2]
                mask = x*x + y*y <= (self.img_size//4)**2
                img[0, mask] = 1.0  # Red channel
                
            elif shape_type == 1:  # Green square
                size = self.img_size // 3
                start = (self.img_size - size) // 2
                img[1, start:start+size, start:start+size] = 1.0  # Green channel
                
            elif shape_type == 2:  # Blue triangle
                for row in range(self.img_size):
                    width = int((row / self.img_size) * (self.img_size // 2))
                    if width > 0:
                        start = (self.img_size - width) // 2
                        img[2, row, start:start+width] = 1.0  # Blue channel
                        
            elif shape_type == 3:  # Yellow cross (red + green)
                center = self.img_size // 2
                thickness = self.img_size // 20
                img[0, center-thickness:center+thickness, :] = 1.0  # Red
                img[1, center-thickness:center+thickness, :] = 1.0  # Green
                img[0, :, center-thickness:center+thickness] = 1.0  # Red
                img[1, :, center-thickness:center+thickness] = 1.0  # Green
                
            elif shape_type == 4:  # Magenta diamond (red + blue)
                for i in range(self.img_size):
                    for j in range(self.img_size):
                        if abs(i - self.img_size//2) + abs(j - self.img_size//2) < self.img_size//4:
                            img[0, i, j] = 1.0  # Red
                            img[2, i, j] = 1.0  # Blue
                            
            else:  # Cyan gradient (green + blue)
                for i in range(self.img_size):
                    for j in range(self.img_size):
                        intensity = (i + j) / (2 * self.img_size)
                        img[1, i, j] = intensity  # Green
                        img[2, i, j] = intensity  # Blue
            
            images.append(img)
        
        return torch.tensor(images)
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return self.data[idx], idx % 6

# Training function
def train_cnn_model(model, train_loader, epochs, lr, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)
    
    train_losses = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    loss_chart = st.empty()
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        batch_count = 0
        
        for imgs, _ in train_loader:
            imgs = imgs.to(device)
            optimizer.zero_grad()
            recon, _ = model(imgs)
            
            loss = F.l1_loss(recon, imgs)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * imgs.size(0)
            batch_count += 1
        
        if batch_count > 0:
            train_loss /= len(train_loader.dataset)
            train_losses.append(train_loss)
            scheduler.step(train_loss)
        
        # Update progress
        progress = (epoch + 1) / epochs
        progress_bar.progress(progress)
        status_text.text(f"Epoch {epoch+1}/{epochs} - Loss: {train_loss:.4f} - LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        # Update loss chart
        if len(train_losses) > 1:
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(train_losses, marker='o', color='#6c5ce7', linewidth=2)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('L1 Loss')
            ax.set_title('Training Progress')
            ax.grid(True, alpha=0.3)
            loss_chart.pyplot(fig)
            plt.close(fig)
    
    return train_losses

# Main app
def main():
    st.markdown('<h1 class="main-header">🚀 SoulGenesis CNN - Complex Image Compression</h1>', unsafe_allow_html=True)
    
    st.sidebar.header("Configuration")
    soul_dim = st.sidebar.slider("Soul Seed Dimension", 128, 512, 256)
    epochs = st.sidebar.slider("Training Epochs", 1, 20, 8)
    batch_size = st.sidebar.slider("Batch Size", 8, 32, 16)
    learning_rate = st.sidebar.slider("Learning Rate", 1e-4, 1e-2, 1e-3, format="%.4f")
    num_samples = st.sidebar.slider("Training Samples", 100, 2000, 500)
    img_size = st.sidebar.slider("Image Size", 32, 128, 64)
    
    device = "cpu"
    st.sidebar.info(f"Using {device.upper()} - Training complex images")
    
    # Create dataset
    @st.cache_resource
    def create_color_dataset(_num_samples, _img_size):
        return ColorShapeDataset(num_samples=_num_samples, img_size=_img_size)
    
    dataset = create_color_dataset(num_samples, img_size)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize model
    model = SoulGenesisCNN(soul_dim=soul_dim).to(device)
    
    # Calculate model size
    param_count = sum(p.numel() for p in model.parameters())
    st.sidebar.info(f"Model parameters: {param_count:,}")
    
    # Compression info
    original_size = 3 * img_size * img_size  # RGB pixels
    compressed_size = soul_dim  # soul seed dimension
    compression_ratio = original_size / compressed_size
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="metric-box">', unsafe_allow_html=True)
        st.metric("Original Size", f"{original_size} values")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-box">', unsafe_allow_html=True)
        st.metric("Soul Seed Size", f"{compressed_size} values")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-box">', unsafe_allow_html=True)
        st.metric("Compression Ratio", f"{compression_ratio:.1f}x")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Show sample images
    st.markdown('<div class="sub-header">🎨 Training Data Samples</div>', unsafe_allow_html=True)
    sample_images = dataset.data[:6].permute(0, 2, 3, 1).numpy()
    cols = st.columns(6)
    for i, col in enumerate(cols):
        with col:
            st.image(sample_images[i], use_column_width=True)
            st.caption(f"Sample {i+1}")
    
    # Training section
    if st.button("🚀 Start CNN Training", type="primary"):
        st.markdown('<div class="sub-header">📈 Training Progress</div>', unsafe_allow_html=True)
        
        with st.spinner("Training CNN compressor on complex color images..."):
            train_losses = train_cnn_model(model, train_loader, epochs, learning_rate, device)
        
        # Demonstration
        st.markdown('<div class="sub-header">🎯 Reconstruction Results</div>', unsafe_allow_html=True)
        
        model.eval()
        with torch.no_grad():
            test_batch = next(iter(train_loader))
            imgs, labels = test_batch
            imgs = imgs.to(device)
            recons, seeds = model(imgs[:6])
            
            # Display results
            st.write("**Original (top) vs Reconstructed (bottom):**")
            cols = st.columns(6)
            
            total_loss = 0
            for i in range(6):
                with cols[i]:
                    # Original
                    orig_img = imgs[i].cpu().permute(1, 2, 0).numpy()
                    st.image(orig_img, use_column_width=True, caption=f"Original {i+1}")
                    
                    # Reconstructed
                    recon_img = recons[i].cpu().permute(1, 2, 0).numpy()
                    st.image(recon_img, use_column_width=True, caption=f"Reconstructed {i+1}")
                    
                    # Calculate loss
                    loss = F.l1_loss(recons[i:i+1], imgs[i:i+1]).item()
                    total_loss += loss
                    st.caption(f"Error: {loss:.3f}")
            
            avg_loss = total_loss / 6
            st.success(f"✅ Average reconstruction error: {avg_loss:.4f}")
            
            if avg_loss < 0.1:
                st.balloons()
                
            # Show soul seed info
            st.markdown("---")
            st.markdown('<div class="sub-header">🔮 Soul Seed Analysis</div>', unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Soul Seed Statistics:**")
                for i in range(3):
                    seed_data = seeds[i].cpu().numpy()
                    st.write(f"Seed {i+1}: mean={seed_data.mean():.3f}, std={seed_data.std():.3f}")
            
            with col2:
                st.write("**Seed Value Distribution:**")
                fig, ax = plt.subplots(figsize=(8, 4))
                all_seeds = seeds.cpu().numpy().flatten()
                ax.hist(all_seeds, bins=50, alpha=0.7, color='#6c5ce7')
                ax.set_xlabel('Seed Value')
                ax.set_ylabel('Frequency')
                ax.set_title('Soul Seed Value Distribution')
                st.pyplot(fig)
    
    # Explanation
    st.markdown("---")
    st.markdown('<div class="sub-header">🧠 CNN Architecture Advantages</div>', unsafe_allow_html=True)
    
    st.info("""
    **Why CNNs for Complex Images:**
    - ✅ **Spatial Hierarchy**: Learns features at multiple scales (edges → patterns → objects)
    - ✅ **Parameter Sharing**: Same weights across spatial locations = more efficient
    - ✅ **Translation Invariance**: Recognizes patterns anywhere in the image
    - ✅ **Color Handling**: Processes RGB channels simultaneously
    - ✅ **Progressive Detail**: Encoder downsamples, decoder upsamples gradually
    """)
    
    st.success("""
    **Next Steps Ready:**
    - Increase image size to 128x128
    - Add real datasets (CIFAR-10, TinyImageNet)
    - Implement VAE for better generalization
    - Add quantization for actual compression
    """)

if __name__ == "__main__":
    main()
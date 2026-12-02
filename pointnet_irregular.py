"""
PointNet encoder and HeightMap CNN encoder for irregular bin packing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
import numpy as np


class PointNetEncoder(nn.Module):
    """
    PointNet encoder for extracting geometric features from point clouds.
    
    Input: (batch, num_points, 3) - point cloud
    Output: (batch, 128) - global shape feature via max pooling
    """
    def __init__(self, point_dim=3, hidden_dim=128):
        super(PointNetEncoder, self).__init__()
        self.linear1 = nn.Linear(point_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.activation = nn.LeakyReLU()
        
    def forward(self, point_cloud):
        """
        Args:
            point_cloud: (batch, num_points, 3) - sampled points from mesh
        Returns:
            features: (batch, 128) - global shape descriptor
        """
        # Local features
        x = self.linear1(point_cloud)  # (batch, num_points, 128)
        x = self.activation(x)
        x = self.linear2(x)  # (batch, num_points, 128)
        x = self.activation(x)
        
        # Global feature via max pooling
        global_feature = torch.max(x, dim=1)[0]  # (batch, 128)
        return global_feature


class HeightMapCNN(nn.Module):
    """
    CNN encoder for processing heightmap observations.
    
    Input: (batch, 1, H, W) - heightmap (e.g., 32x32 with 0.01m resolution)
    Output: (batch, 256) - encoded heightmap features
    """
    def __init__(self, input_channels=1, output_dim=256):
        super(HeightMapCNN, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 16, kernel_size=4, stride=2, padding=1)  # 32->16
        self.conv2 = nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1)  # 16->8
        self.conv3 = nn.Conv2d(32, 4, kernel_size=3, stride=1, padding=1)   # 8->8
        self.activation = nn.LeakyReLU()
        
        # Output dimension depends on input size
        # For 32x32 input: conv1(16x16) -> conv2(8x8) -> conv3(8x8) -> flatten(256)
        self.output_dim = output_dim
        
    def forward(self, heightmap):
        """
        Args:
            heightmap: (batch, 1, H, W) - heightmap observation
        Returns:
            features: (batch, 256) - encoded map features
        """
        x = self.conv1(heightmap)
        x = self.activation(x)
        x = self.conv2(x)
        x = self.activation(x)
        x = self.conv3(x)
        x = self.activation(x)
        
        # Flatten
        x = x.view(x.size(0), -1)  # (batch, 256)
        return x


class IrregularFeatureExtractor(nn.Module):
    """
    Combined feature extractor for irregular bin packing.
    Fuses PointNet (mesh geometry) + CNN (heightmap state).
    
    This module processes:
    1. Point cloud from current item mesh -> PointNet -> shape_features (128)
    2. Heightmap of current bin state -> CNN -> map_features (256)
    3. Fusion -> combined_features (embed_dim)
    """
    def __init__(self, embed_dim=128, num_sample_points=1000):
        super(IrregularFeatureExtractor, self).__init__()
        self.pointnet = PointNetEncoder(point_dim=3, hidden_dim=128)
        self.heightmap_cnn = HeightMapCNN(input_channels=1, output_dim=256)
        self.num_sample_points = num_sample_points
        
        # Fusion layer: [shape(128) + map(256)] -> embed_dim
        self.fusion = nn.Sequential(
            nn.Linear(128 + 256, 256),
            nn.LeakyReLU(),
            nn.Linear(256, embed_dim)
        )
        
    def forward(self, point_cloud, heightmap):
        """
        Args:
            point_cloud: (batch, num_points, 3) - sampled from mesh
            heightmap: (batch, 1, H, W) - current bin heightmap
        Returns:
            fused_features: (batch, embed_dim) - combined state representation
        """
        shape_features = self.pointnet(point_cloud)  # (batch, 128)
        map_features = self.heightmap_cnn(heightmap)  # (batch, 256)
        
        # Concatenate and fuse
        combined = torch.cat([shape_features, map_features], dim=-1)  # (batch, 384)
        fused_features = self.fusion(combined)  # (batch, embed_dim)
        
        return fused_features


def sample_point_cloud_from_mesh(mesh, num_points=1000):
    """
    Sample point cloud uniformly from mesh surface.
    
    Args:
        mesh: trimesh.Trimesh object
        num_points: number of points to sample
    Returns:
        points: (num_points, 3) numpy array
    """
    points = mesh.sample(num_points)
    return points


def sample_point_cloud_batch(mesh_list, num_points=1000, device='cpu'):
    """
    Sample point clouds from a batch of meshes.
    
    Args:
        mesh_list: list of trimesh.Trimesh objects
        num_points: number of points per mesh
        device: torch device
    Returns:
        point_clouds: (batch, num_points, 3) torch tensor
    """
    batch_clouds = []
    for mesh in mesh_list:
        points = sample_point_cloud_from_mesh(mesh, num_points)
        batch_clouds.append(points)
    
    point_clouds = np.stack(batch_clouds, axis=0)  # (batch, num_points, 3)
    point_clouds = torch.FloatTensor(point_clouds).to(device)
    return point_clouds


if __name__ == "__main__":
    # Test PointNet
    print("Testing PointNet...")
    pointnet = PointNetEncoder()
    test_cloud = torch.randn(4, 1000, 3)  # batch=4, 1000 points
    shape_feat = pointnet(test_cloud)
    print(f"PointNet output shape: {shape_feat.shape}")  # Should be (4, 128)
    
    # Test HeightMap CNN
    print("\nTesting HeightMap CNN...")
    cnn = HeightMapCNN()
    test_map = torch.randn(4, 1, 32, 32)  # batch=4, 1 channel, 32x32
    map_feat = cnn(test_map)
    print(f"HeightMap CNN output shape: {map_feat.shape}")  # Should be (4, 256)
    
    # Test combined extractor
    print("\nTesting IrregularFeatureExtractor...")
    extractor = IrregularFeatureExtractor(embed_dim=128)
    fused_feat = extractor(test_cloud, test_map)
    print(f"Fused features shape: {fused_feat.shape}")  # Should be (4, 128)
    
    print("\nAll tests passed!")

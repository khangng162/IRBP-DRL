"""
Neural network model for Irregular Bin Packing with PointNet + HeightMap.

Architecture:
1. PointNet: Extract geometric features from mesh point clouds
2. HeightMap CNN: Encode bin state from heightmap
3. Candidate Encoder: Embed placement candidates (rot, x, y, z)
4. Fusion Layer: Combine shape + map + candidate features
5. Transformer: Cross-attention between item and placements
6. Actor Head: Select placement via dot-product attention
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Any, Dict, Tuple, Union

from pointnet_irregular import PointNetEncoder, HeightMapCNN


def init_(module, weight_init_fn=nn.init.orthogonal_, bias_init_fn=lambda x: nn.init.constant_(x, 0)):
    """Initialize network weights."""
    weight_init_fn(module.weight.data)
    if module.bias is not None:
        bias_init_fn(module.bias.data)
    return module


class TransformerBlock(nn.Module):
    """
    Transformer block for cross-attention between items and placements.
    """
    def __init__(self, embed_size, heads, dropout, forward_expansion):
        super(TransformerBlock, self).__init__()
        self.attention = nn.MultiheadAttention(embed_size, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.ReLU(),
            nn.Linear(forward_expansion * embed_size, embed_size),
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: (batch, query_len, embed_size)
            key: (batch, key_len, embed_size)
            value: (batch, value_len, embed_size)
            mask: (batch, query_len, key_len) attention mask
        """
        attn_output, _ = self.attention(query, key, value, key_padding_mask=mask)
        x = self.dropout(self.norm1(attn_output + query))
        forward = self.feed_forward(x)
        out = self.dropout(self.norm2(forward + x))
        return out


class IrregularShareNet(nn.Module):
    """
    Shared feature extractor for irregular bin packing.
    Combines PointNet + HeightMap CNN + Transformer encoder.
    
    This network is shared between Actor and Critic heads.
    """
    def __init__(
        self,
        k_placement: int,
        heightmap_size: Tuple[int, int] = (32, 32),
        embed_size: int = 128,
        num_layers: int = 4,
        heads: int = 8,
        forward_expansion: int = 4,
        dropout: float = 0.0,
        device: Union[str, torch.device] = 'cpu'
    ):
        super(IrregularShareNet, self).__init__()
        
        self.k_placement = k_placement
        self.heightmap_size = heightmap_size
        self.embed_size = embed_size
        self.device = device
        
        # Feature extractors
        self.pointnet = PointNetEncoder(point_dim=3, hidden_dim=128)
        self.heightmap_cnn = HeightMapCNN(input_channels=1, output_dim=256)
        
        # Candidate encoder: [rot, x, y, z] -> embed_size
        self.candidate_encoder = nn.Sequential(
            init_(nn.Linear(4, 64)),
            nn.LeakyReLU(),
            init_(nn.Linear(64, embed_size))
        )
        
        # Fusion layer: [shape(128) + map(256) + candidate(embed_size)] -> embed_size
        self.fusion_item = nn.Sequential(
            init_(nn.Linear(128 + 256, 256)),
            nn.LeakyReLU(),
            init_(nn.Linear(256, embed_size))
        )
        
        self.fusion_placement = nn.Sequential(
            init_(nn.Linear(128 + 256 + embed_size, 256)),
            nn.LeakyReLU(),
            init_(nn.Linear(256, embed_size))
        )
        
        # Transformer layers
        self.transformer_layers = nn.ModuleList([
            TransformerBlock(embed_size, heads, dropout, forward_expansion)
            for _ in range(num_layers)
        ])
    
    def forward(self, obs, state=None, mask=None):
        """
        Args:
            obs: observation tensor or dict with:
                - 'obs': (batch, obs_size) - flattened [item_id, heightmap, candidates]
                - 'point_cloud': (batch, num_points, 3) - sampled mesh points
                - 'mask': (batch, k_placement) - valid candidate mask
            state: optional recurrent state (unused)
            mask: optional attention mask
        Returns:
            item_embedding: (batch, 1, embed_size)
            placement_embedding: (batch, k_placement, embed_size)
            hidden_state: None
        """
        # Extract components from observation
        if isinstance(obs, dict):
            obs_flat = obs['obs']
            point_cloud = obs['point_cloud']
            candidate_mask = obs['mask']
        else:
            # Assume obs is Batch object from Tianshou
            obs_flat = obs.obs
            point_cloud = obs.point_cloud
            candidate_mask = obs.mask
        
        # Convert to tensors
        if not isinstance(obs_flat, torch.Tensor):
            obs_flat = torch.as_tensor(obs_flat, dtype=torch.float32, device=self.device)
        if not isinstance(point_cloud, torch.Tensor):
            point_cloud = torch.as_tensor(point_cloud, dtype=torch.float32, device=self.device)
        if not isinstance(candidate_mask, torch.Tensor):
            candidate_mask = torch.as_tensor(candidate_mask, dtype=torch.float32, device=self.device)
        
        batch_size = obs_flat.shape[0]
        
        # Parse observation
        # Format: [item_id(1), heightmap(H*W), candidates(k*4)]
        heightmap_size = self.heightmap_size[0] * self.heightmap_size[1]
        
        item_id = obs_flat[:, 0:1]  # (batch, 1)
        heightmap = obs_flat[:, 1:1+heightmap_size].reshape(batch_size, 1, self.heightmap_size[0], self.heightmap_size[1])
        candidates = obs_flat[:, 1+heightmap_size:].reshape(batch_size, self.k_placement, 4)
        
        # Extract features
        shape_features = self.pointnet(point_cloud)  # (batch, 128)
        map_features = self.heightmap_cnn(heightmap)  # (batch, 256)
        candidate_features = self.candidate_encoder(candidates)  # (batch, k_placement, embed_size)
        
        # Fuse features for item embedding
        item_fused = torch.cat([shape_features, map_features], dim=-1)  # (batch, 384)
        item_embedding = self.fusion_item(item_fused).unsqueeze(1)  # (batch, 1, embed_size)
        
        # Fuse features for placement embeddings
        # Broadcast shape and map features to all placements
        shape_broadcast = shape_features.unsqueeze(1).expand(batch_size, self.k_placement, 128)
        map_broadcast = map_features.unsqueeze(1).expand(batch_size, self.k_placement, 256)
        placement_fused = torch.cat([shape_broadcast, map_broadcast, candidate_features], dim=-1)  # (batch, k, 384+embed)
        placement_embedding = self.fusion_placement(placement_fused)  # (batch, k_placement, embed_size)
        
        # Apply transformer layers with cross-attention
        query = item_embedding  # (batch, 1, embed_size)
        key_value = placement_embedding  # (batch, k_placement, embed_size)
        
        for layer in self.transformer_layers:
            query = layer(query, key_value, key_value, mask=None)  # Cross-attention
        
        item_embedding = query  # (batch, 1, embed_size)
        
        # Also process placement embeddings through transformer (self-attention)
        placement_query = placement_embedding
        for layer in self.transformer_layers:
            placement_query = layer(placement_query, placement_query, placement_query, mask=None)
        
        placement_embedding = placement_query  # (batch, k_placement, embed_size)
        
        return item_embedding, placement_embedding, None


class IrregularActorHead(nn.Module):
    """
    Actor head for policy network.
    Computes action logits via dot-product attention between item and placements.
    """
    def __init__(
        self,
        preprocess_net: nn.Module,
        embed_size: int,
        device: Union[str, torch.device] = 'cpu',
        num_atoms: int = 1
    ):
        super(IrregularActorHead, self).__init__()
        self.preprocess = preprocess_net
        self.embed_size = embed_size
        self.device = device
        self.num_atoms = num_atoms
        
        self.item_proj = nn.Sequential(
            init_(nn.Linear(embed_size, embed_size)),
            nn.LeakyReLU()
        )
        self.placement_proj = nn.Sequential(
            init_(nn.Linear(embed_size, embed_size * num_atoms)),  # Output atoms dimension
            nn.LeakyReLU()
        )
    
    def forward(self, obs, state=None, info=None):
        """
        Args:
            obs: observation dict or Batch
            state: optional recurrent state
            info: optional info dict
        Returns:
            logits: (batch, k_placement) for DQN Q-values
            hidden: None
        """
        batch_size = obs.obs.shape[0] if hasattr(obs, 'obs') else obs['obs'].shape[0]
        
        # Get embeddings from shared network
        item_embedding, placement_embedding, hidden = self.preprocess(obs, state)
        
        # Project embeddings
        item_emb = self.item_proj(item_embedding)  # (batch, 1, embed_size)
        placement_emb = self.placement_proj(placement_embedding)  # (batch, k_placement, embed_size * num_atoms)
        
        if self.num_atoms > 1:
            # Distributional RL: reshape to (batch, k_placement, num_atoms, embed_size)
            k_placement = placement_emb.shape[1]
            placement_emb = placement_emb.view(batch_size, k_placement, self.num_atoms, self.embed_size)
            
            # Dot-product attention: item_emb @ placement_emb for each atom
            # item_emb: (batch, 1, embed_size) -> (batch, 1, 1, embed_size)
            # placement_emb: (batch, k_placement, num_atoms, embed_size)
            item_emb_exp = item_emb.unsqueeze(2)  # (batch, 1, 1, embed_size)
            
            # Element-wise multiply and sum over embed_size dimension
            # (batch, 1, 1, embed_size) * (batch, k_placement, num_atoms, embed_size) -> (batch, k_placement, num_atoms, embed_size)
            # Sum over last dim -> (batch, k_placement, num_atoms)
            logits = (item_emb_exp * placement_emb).sum(dim=-1).squeeze(1)  # (batch, k_placement, num_atoms)
        else:
            # Standard DQN: dot-product attention for Q-values
            placement_emb_t = placement_emb.permute(0, 2, 1)  # (batch, embed_size, k_placement)
            logits = torch.bmm(item_emb, placement_emb_t).squeeze(1)  # (batch, k_placement)
        
        return logits, hidden


class IrregularCriticHead(nn.Module):
    """
    Critic head for value network.
    Aggregates item and placement embeddings to estimate state value.
    """
    def __init__(
        self,
        k_placement: int,
        preprocess_net: nn.Module,
        embed_size: int,
        device: Union[str, torch.device] = 'cpu'
    ):
        super(IrregularCriticHead, self).__init__()
        self.preprocess = preprocess_net
        self.k_placement = k_placement
        self.embed_size = embed_size
        self.device = device
        
        self.item_proj = nn.Sequential(
            init_(nn.Linear(embed_size, embed_size)),
            nn.LeakyReLU()
        )
        self.placement_proj = nn.Sequential(
            init_(nn.Linear(embed_size, embed_size)),
            nn.LeakyReLU()
        )
        
        # Value head: [item + placements] -> value
        self.value_head = nn.Sequential(
            init_(nn.Linear(2 * embed_size, embed_size)),
            nn.LeakyReLU(),
            init_(nn.Linear(embed_size, embed_size)),
            nn.LeakyReLU(),
            init_(nn.Linear(embed_size, 1))
        )
    
    def forward(self, obs, **kwargs):
        """
        Args:
            obs: observation dict or Batch
        Returns:
            value: (batch, 1) state value
        """
        batch_size = obs.obs.shape[0] if hasattr(obs, 'obs') else obs['obs'].shape[0]
        
        # Get mask
        if hasattr(obs, 'mask'):
            mask = torch.as_tensor(obs.mask, dtype=torch.float32, device=self.device)
        else:
            mask = obs['mask']
        
        # Get embeddings from shared network
        item_embedding, placement_embedding, _ = self.preprocess(obs)
        
        # Project embeddings
        item_emb = self.item_proj(item_embedding).squeeze(1)  # (batch, embed_size)
        placement_emb = self.placement_proj(placement_embedding)  # (batch, k_placement, embed_size)
        
        # Aggregate placement embeddings (masked average)
        mask_expanded = mask.unsqueeze(-1)  # (batch, k_placement, 1)
        placement_sum = torch.sum(placement_emb * mask_expanded, dim=1)  # (batch, embed_size)
        mask_count = torch.sum(mask, dim=1, keepdim=True).clamp(min=1)  # (batch, 1)
        placement_avg = placement_sum / mask_count  # (batch, embed_size)
        
        # Concatenate item and placement features
        joint_embedding = torch.cat([item_emb, placement_avg], dim=-1)  # (batch, 2*embed_size)
        
        # Compute value
        value = self.value_head(joint_embedding)  # (batch, 1)
        
        return value


if __name__ == "__main__":
    print("Testing IrregularShareNet model...")
    
    batch_size = 4
    k_placement = 50
    num_points = 1000
    heightmap_size = (32, 32)
    
    # Create dummy observation
    obs = {
        'obs': torch.randn(batch_size, 1 + 32*32 + k_placement*4),
        'point_cloud': torch.randn(batch_size, num_points, 3),
        'mask': torch.randint(0, 2, (batch_size, k_placement)).float()
    }
    
    # Test ShareNet
    print("\n1. Testing ShareNet...")
    share_net = IrregularShareNet(k_placement=k_placement, embed_size=128, num_layers=2)
    item_emb, placement_emb, _ = share_net(obs)
    print(f"  Item embedding: {item_emb.shape}")  # (4, 1, 128)
    print(f"  Placement embedding: {placement_emb.shape}")  # (4, 50, 128)
    
    # Test Actor
    print("\n2. Testing ActorHead...")
    actor = IrregularActorHead(share_net, embed_size=128)
    logits, _ = actor(obs)
    print(f"  Logits shape: {logits.shape}")  # (4, 50)
    
    # Test Critic
    print("\n3. Testing CriticHead...")
    critic = IrregularCriticHead(k_placement=k_placement, preprocess_net=share_net, embed_size=128)
    value = critic(obs)
    print(f"  Value shape: {value.shape}")  # (4, 1)
    
    print("\nAll model tests passed!")

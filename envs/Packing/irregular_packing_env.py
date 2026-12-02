"""
Irregular Bin Packing Environment with PointNet + HeightMap + Convex Hull.

- PointNet feature extraction from mesh point clouds
- Ray-casting heightmap for bin state representation
- Convex Hull candidate generation from heightmap
- Compatible with Tianshou/Gymnasium interface
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import trimesh
import os
import sys
from collections import OrderedDict

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from irregular_packing_utils import (
    gen_ray_origin_direction,
    shot_item,
    shot_after_item_placement,
    compute_posZ_and_mask_from_heightmap,
    getConvexHullActions,
    getRotationMatrix
)
from pointnet_irregular import sample_point_cloud_from_mesh


class IrregularPackingEnv(gym.Env):
    """
    Gymnasium environment for irregular bin packing with PointNet + heightmap.
    
    Observation Space:
        - heightmap: (H, W) float array of current bin heights
        - item_features: point cloud from current item mesh
        - candidate_placements: (k, 4) array of [rot_idx, x, y, z] positions
        - mask: (k,) binary mask of valid candidates
    
    Action Space:
        - Discrete(k) - select one of k candidate placements
    
    Reward:
        - ratio: volume_placed / volume_total (cumulative utilization)
        - C+P+S: compactness + pyramid + stability
    """
    
    metadata = {"render_modes": []}
    
    def __init__(
        self,
        dataset_path="D:/data/kitchen",
        bin_dimension=[0.32, 0.32, 0.30],
        resolution_heightmap=0.01,  # 1cm grid
        resolution_action=0.04,      # 4cm action grid
        num_z_rotations=4,
        num_downfaces=6,  # 1=only upright, 6=all 6 face orientations (3-axis rotation)
        num_items=100,
        num_sample_points=1000,
        k_placement=100,
        reward_type="ratio",
        is_render=False,
        render_backend="pybullet",
        use_physics_render=False,  # Physics only for visualization, not planning
        visualize_heightmap=False,  # Visualize heightmap after each step
        save_image=False,
        log_dir=None,
        **kwargs
    ):
        super().__init__()
        
        self.dataset_path = dataset_path
        self.bin_dimension = np.array(bin_dimension, dtype=np.float32)
        self.bin_volume = np.prod(bin_dimension)  # For reward calculation
        self.resolution_heightmap = resolution_heightmap
        self.resolution_action = resolution_action
        self.num_z_rotations = num_z_rotations
        self.num_downfaces = num_downfaces  # 6 = all face orientations for 3-axis rotation
        self.max_items = num_items  # Soft limit for safety, episode ends when bin full
        self.num_sample_points = num_sample_points
        self.k_placement = k_placement
        self.reward_type = reward_type
        self.is_render = is_render
        self.render_backend = "pybullet"
        
        # Physics simulation control:
        self.use_physics_render = use_physics_render
        
        self.visualize_heightmap = visualize_heightmap
        self.save_image = save_image
        self.log_dir = log_dir
        self.episode_counter = 0
        self._heightmap_fig = None
        self._heightmap_ax = None
        self._heightmap_im = None
        
        # Heightmap dimensions
        self.rangeX_H = int(np.ceil(bin_dimension[0] / resolution_heightmap))
        self.rangeY_H = int(np.ceil(bin_dimension[1] / resolution_heightmap))
        self.rangeX_A = int(np.ceil(bin_dimension[0] / resolution_action))
        self.rangeY_A = int(np.ceil(bin_dimension[1] / resolution_action))
        
        # Load dataset
        self.meshes, self.mesh_names, self.volumes = self._load_dataset()
        self.num_unique_items = len(self.meshes)
        
        # Generate rotations
        self._setup_rotations()
        
        # Ray casting setup
        self.ray_origins, self.ray_directions = gen_ray_origin_direction(
            self.rangeX_H, self.rangeY_H, resolution_heightmap
        )
        
        # Action space: select from candidate placements
        self.action_space = spaces.Discrete(k_placement)
        
        # Observation space: dict with heightmap, point_cloud, candidates, mask
        obs_size = 1 + self.rangeX_H * self.rangeY_H + k_placement * 4  # item_id + heightmap + candidates
        self.observation_space = spaces.Dict({
            'obs': spaces.Box(low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32),
            'mask': spaces.Box(low=0, high=1, shape=(k_placement,), dtype=np.float32),
            'point_cloud': spaces.Box(low=-np.inf, high=np.inf, shape=(num_sample_points, 3), dtype=np.float32)
        })
        
        # State variables
        self.heightmap = None
        self.current_step = 0
        self.current_item_idx = None
        self.total_volume_placed = 0.0
        self.placed_meshes = []
        
        # Renderer (PyBullet exclusively)
        self.renderer = None
        if self.use_physics_render or self.is_render:
            try:
                from render_pybullet import PyBulletRender
                self.renderer = PyBulletRender(
                    tuple(bin_dimension),
                    use_gui=self.is_render,
                    auto_render=self.is_render,
                    scale=[1.0, 1.0, 1.0],
                    simulation_scale=1.0,
                    use_physics=self.use_physics_render,
                    keep_alive=self.is_render
                )
                mode = "physics" if self.use_physics_render else "visualization"
                print(f"[IrregularPackingEnv] PyBullet renderer initialized ({mode})")
            except ImportError as e:
                print(f"Warning: PyBullet renderer not available: {e}")
                self.use_physics_render = False
        
    def _compute_gap_metric(self):
        """Compute gap metric: ratio of empty space to occupied space.
        
        Gap metric indicates how much wasted space exists in the packing.
        Lower gap = better packing quality (more compact).
        
        Uses SUM of heightmap instead of bounding box for accurate irregular shape measurement.
        
        Returns:
            float: Gap ratio (0 = perfect packing, >0 = has gaps)
        """
        if len(self.placed_meshes) == 0:
            return 0.0
        
        # Check if heightmap has any occupied cells
        if not np.any(self.heightmap > 0):
            return 0.0
        
        # Volume calculation using heightmap
        # Each cell represents cell_area × height at that cell
        cell_area = self.resolution_heightmap ** 2
        
        # Actual volume occupied on the heightmap
        occupied_volume = np.sum(self.heightmap) * cell_area
        
        # Gap = (heightmap_volume - actual_items_volume) / actual_items_volume
        # This measures wasted space due to:
        # 1. Gaps between items
        # 2. Irregular shape inefficiency
        # 3. Poor placement choices
        if self.total_volume_placed > 0 and occupied_volume > 0:
            gap_ratio = (occupied_volume - self.total_volume_placed) / self.total_volume_placed
            return max(0.0, gap_ratio)
        return 0.0
    
    def _load_dataset(self):
        """Load irregular mesh dataset from shape_vhacd folder."""
        # Normalize path separators
        dataset_path = os.path.normpath(self.dataset_path)
        mesh_folder = os.path.join(dataset_path, "shape_vhacd")
        
        if not os.path.exists(mesh_folder):
            # Try without shape_vhacd subfolder
            if os.path.exists(dataset_path):
                mesh_folder = dataset_path
            else:
                raise FileNotFoundError(f"Dataset folder not found: {mesh_folder} or {dataset_path}")
        
        meshes = []
        mesh_names = []
        volumes = []
        
        # Walk through all subdirectories to find .obj files
        for root, dirs, files in os.walk(mesh_folder):
            for filename in files:
                if not filename.endswith('.obj'):
                    continue
                
                filepath = os.path.join(root, filename)
                try:
                    mesh = trimesh.load(filepath, force='mesh')
                    if mesh.is_empty:
                        continue
                    
                    meshes.append(mesh)
                    mesh_names.append(filename[:-4])  # Remove .obj
                    volumes.append(mesh.volume)
                except Exception as e:
                    print(f"Warning: Failed to load {filename}: {e}")
        
        if len(meshes) == 0:
            raise ValueError(f"No valid mesh files found in {mesh_folder} or its subdirectories")
        
        print(f"[IrregularPackingEnv] Loaded {len(meshes)} meshes from {mesh_folder}")
        return meshes, mesh_names, np.array(volumes)
    
    def _setup_rotations(self):
        """Generate rotation matrices for multi-axis rotations.
        
        With num_downfaces=6 and num_z_rotations=4:
        - 6 face orientations (which face points down)
        - 4 Z-axis rotations per face
        - Total: 6 * 4 = 24 unique orientations
        
        This allows objects to be placed in any orientation,
        not just upright with Z-rotation.
        """
        down_faces, z_rots = getRotationMatrix(
            num_downfaces=self.num_downfaces, 
            num_z_rotations=self.num_z_rotations
        )
        
        self.rotation_matrices = []
        for d in down_faces:
            for z in z_rots:
                self.rotation_matrices.append(np.dot(z, d))
        
        print(f"[IrregularPackingEnv] Generated {len(self.rotation_matrices)} rotations "
              f"({self.num_downfaces} faces x {self.num_z_rotations} z-rotations)")
    
    def _get_rotated_mesh(self, mesh_idx, rot_idx):
        """Apply rotation to mesh."""
        mesh = self.meshes[mesh_idx].copy()
        rotation = self.rotation_matrices[rot_idx]
        
        # Apply rotation
        mesh.apply_transform(np.eye(4))  # Ensure 4x4 transform
        transform = np.eye(4)
        transform[:3, :3] = rotation
        mesh.apply_transform(transform)
        
        # Normalize to origin
        mesh.apply_translation(-mesh.bounds[0])
        
        return mesh
    
    def _compute_candidates(self, mesh_idx):
        """
        Compute Convex Hull candidate placements for current item.
        Extract convex vertices from height layers.
        Returns candidates for each rotation.
        """
        # Step 1: Compute posZ map and valid mask for all rotations
        posZ_all_rotations = []
        mask_all_rotations = []
        
        for rot_idx in range(len(self.rotation_matrices)):
            rotated_mesh = self._get_rotated_mesh(mesh_idx, rot_idx)
            
            # Compute placement heights and validity mask
            posZ_map, valid_mask = compute_posZ_and_mask_from_heightmap(
                self.heightmap,
                rotated_mesh,
                self.resolution_heightmap,
                self.resolution_action,
                self.bin_dimension
            )
            
            posZ_all_rotations.append(posZ_map)
            mask_all_rotations.append(valid_mask)
        
        # Step 2: Extract Convex Hull candidates across all rotations
        posZ_valid = np.array(posZ_all_rotations)  # (num_rotations, H, W)
        mask_valid = np.array(mask_all_rotations)  # (num_rotations, H, W)
        
        # Apply Convex Hull extraction
        candidates_raw = getConvexHullActions(
            posZ_valid, 
            mask_valid, 
            heightResolution=self.resolution_action  # Use action resolution for height discretization
        )
        
        # Step 3: Convert to environment format and handle empty/overflow cases
        all_candidates = []
        all_masks = []
        
        if candidates_raw is not None:
            # candidates_raw format: [rotation, x_idx, y_idx, height, valid]
            for cand in candidates_raw:
                rot_idx = int(cand[0])
                x_idx = int(cand[1])
                y_idx = int(cand[2])
                z_height = cand[3]
                valid = cand[4]
                
                # Convert grid indices to continuous coordinates
                x = x_idx * self.resolution_action
                y = y_idx * self.resolution_action
                
                all_candidates.append([rot_idx, x, y, z_height])
                all_masks.append(valid)
        
        # Step 4: Sample or pad to k_placement
        if len(all_candidates) == 0:
            # No valid placements - return dummy candidates with mask=0
            all_candidates = [[0, 0, 0, 0]] * self.k_placement
            all_masks = [0.0] * self.k_placement
        elif len(all_candidates) > self.k_placement:
            # Sort by height (lower is better) and take top k
            sorted_indices = np.argsort([c[3] for c in all_candidates])[:self.k_placement]
            all_candidates = [all_candidates[i] for i in sorted_indices]
            all_masks = [all_masks[i] for i in sorted_indices]
        else:
            # Pad with dummy candidates
            num_valid = len(all_candidates)
            all_candidates += [[0, 0, 0, 0]] * (self.k_placement - num_valid)
            all_masks += [0.0] * (self.k_placement - num_valid)
        
        candidates = np.array(all_candidates, dtype=np.float32)
        mask = np.array(all_masks, dtype=np.float32)
        
        return candidates, mask
    
    def _get_observation(self):
        """Construct observation dict."""
        mesh_idx = self.current_item_idx
        
        # Sample point cloud from current item (first rotation)
        mesh = self._get_rotated_mesh(mesh_idx, 0)
        point_cloud = sample_point_cloud_from_mesh(mesh, self.num_sample_points)
        
        # Compute candidate placements
        candidates, mask = self._compute_candidates(mesh_idx)
        
        # Flatten observation
        obs_flat = np.concatenate([
            [float(mesh_idx)],  # Item ID
            self.heightmap.flatten(),  # Heightmap
            candidates.flatten()  # Candidates
        ]).astype(np.float32)
        
        observation = {
            'obs': obs_flat,
            'mask': mask,
            'point_cloud': point_cloud.astype(np.float32)
        }
        
        return observation
    
    def reset(self, seed=None, options=None):
        """Reset environment for new episode"""
        super().reset(seed=seed)
        
        if seed is not None:
            np.random.seed(seed)
        
        # Clear PyBullet scene if rendering (for multi-episode visualization)
        if self.renderer is not None:
            self.renderer.clear_scene()
        
        # Reset state
        self.heightmap = np.zeros((self.rangeX_H, self.rangeY_H), dtype=np.float32)
        self.current_step = 0
        self.total_volume_placed = 0.0
        self.placed_meshes = []
        self.episode_counter += 1
        
        # Generate first item dynamically
        self.current_item_idx = np.random.randint(0, self.num_unique_items)
        
        observation = self._get_observation()
        info = {'counter': 0, 'ratio': 0.0, 'utilization': 0.0, 'gap': 0.0, 'max_height': 0.0, 'avg_height': 0.0}
        
        return observation, info
    
    def step(self, action):
        # Current item (generated dynamically in reset/previous step)
        mesh_idx = self.current_item_idx
        
        # Get observation to extract candidates
        obs = self._get_observation()
        candidates = obs['obs'][1 + self.rangeX_H * self.rangeY_H:].reshape(-1, 4)
        mask = obs['mask']
        
        # Check if bin is full (no valid candidates)
        if np.sum(mask) == 0:
            reward = 0.0
            terminated = True
            truncated = False
            
            utilization = self.total_volume_placed / self.bin_volume
            gap_ratio = self._compute_gap_metric()
            max_height = np.max(self.heightmap) if len(self.placed_meshes) > 0 else 0.0
            avg_height = np.mean(self.heightmap[self.heightmap > 0]) if np.any(self.heightmap > 0) else 0.0
            
            info = {
                'counter': len(self.placed_meshes),
                'ratio': utilization,
                'utilization': utilization * 100.0,
                'gap': gap_ratio,
                'max_height': max_height,
                'avg_height': avg_height,
                'Valid': True
            }
            
            # Return dummy observation
            observation = {
                'obs': np.zeros(1 + self.rangeX_H * self.rangeY_H + self.k_placement * 4, dtype=np.float32),
                'mask': np.zeros(self.k_placement, dtype=np.float32),
                'point_cloud': np.zeros((self.num_sample_points, 3), dtype=np.float32)
            }
            if (terminated or truncated) and getattr(self, 'save_image', False) and getattr(self, 'renderer', None) is not None:
                if hasattr(self.renderer, 'save_img'):
                    util = self.total_volume_placed / self.bin_volume
                    self.renderer.save_img(filename=f"episode_{self.episode_counter}_items_{len(self.placed_meshes)}_util_{util:.4f}.png", log_dir=getattr(self, 'log_dir', None))
            return observation, reward, terminated, truncated, info
        
        # Check if action is valid
        if mask[action] == 0:
            # Invalid action - continue episode with 0 reward
            reward = 0.0
            placed = False
            terminated = False
            truncated = False
            
            utilization = self.total_volume_placed / self.bin_volume
            gap_ratio = self._compute_gap_metric()
            max_height = np.max(self.heightmap) if len(self.placed_meshes) > 0 else 0.0
            avg_height = np.mean(self.heightmap[self.heightmap > 0]) if np.any(self.heightmap > 0) else 0.0
            
            info = {
                'counter': len(self.placed_meshes),
                'ratio': utilization,
                'utilization': utilization * 100.0,
                'gap': gap_ratio,
                'max_height': max_height,
                'avg_height': avg_height,
                'Valid': False
            }
            
            # Generate next item and continue
            self.current_step += 1
            self.current_item_idx = np.random.randint(0, self.num_unique_items)
            
            # Safety check
            if self.current_step >= self.max_items:
                truncated = True
                observation = {
                    'obs': np.zeros(1 + self.rangeX_H * self.rangeY_H + self.k_placement * 4, dtype=np.float32),
                    'mask': np.zeros(self.k_placement, dtype=np.float32),
                    'point_cloud': np.zeros((self.num_sample_points, 3), dtype=np.float32)
                }
            else:
                observation = self._get_observation()
            
            if (terminated or truncated) and getattr(self, 'save_image', False) and getattr(self, 'renderer', None) is not None:
                if hasattr(self.renderer, 'save_img'):
                    util = self.total_volume_placed / self.bin_volume
                    self.renderer.save_img(filename=f"episode_{self.episode_counter}_items_{len(self.placed_meshes)}_util_{util:.4f}.png", log_dir=getattr(self, 'log_dir', None))
            return observation, reward, terminated, truncated, info
        
        # Valid action - place item
        rot_idx, x, y, z = candidates[action]
        rot_idx = int(rot_idx)
        placed = True
        
        # Get rotated mesh (creates a copy)
        rotated_mesh = self._get_rotated_mesh(mesh_idx, rot_idx)
        
        # Check if placing this item would exceed bin capacity
        item_volume = self.volumes[mesh_idx]
        would_exceed_capacity = (self.total_volume_placed + item_volume) > self.bin_volume
        
        if would_exceed_capacity:
            # Bin is full - cannot place this item without exceeding 100%
            # Terminate episode naturally
            reward = 0.0
            terminated = True
            truncated = False
            utilization = self.total_volume_placed / self.bin_volume
            gap_ratio = self._compute_gap_metric()
            max_height = np.max(self.heightmap) if len(self.placed_meshes) > 0 else 0.0
            avg_height = np.mean(self.heightmap[self.heightmap > 0]) if np.any(self.heightmap > 0) else 0.0
            
            info = {
                'counter': len(self.placed_meshes),
                'ratio': utilization,
                'utilization': utilization * 100.0,
                'gap': gap_ratio,
                'max_height': max_height,
                'avg_height': avg_height,
                'Valid': True,
                'termination_reason': 'bin_full_before_placement'
            }
            
            observation = {
                'obs': np.zeros(1 + self.rangeX_H * self.rangeY_H + self.k_placement * 4, dtype=np.float32),
                'mask': np.zeros(self.k_placement, dtype=np.float32),
                'point_cloud': np.zeros((self.num_sample_points, 3), dtype=np.float32)
            }
            
            if (terminated or truncated) and getattr(self, 'save_image', False) and getattr(self, 'renderer', None) is not None:
                if hasattr(self.renderer, 'save_img'):
                    util = self.total_volume_placed / self.bin_volume
                    self.renderer.save_img(filename=f"episode_{self.episode_counter}_items_{len(self.placed_meshes)}_util_{util:.4f}.png", log_dir=getattr(self, 'log_dir', None))
            return observation, reward, terminated, truncated, info
        
        # Get rotated mesh and check bounds BEFORE placing
        # Must check actual mesh bounds at target position
        rotated_mesh_temp = self._get_rotated_mesh(mesh_idx, rot_idx)
        mesh_extents = rotated_mesh_temp.extents
        mesh_bounds_relative = rotated_mesh_temp.bounds  # Relative to mesh origin
        
        # Compute actual bounds at target position [x, y, z]
        item_min_x = x + mesh_bounds_relative[0][0]
        item_min_y = y + mesh_bounds_relative[0][1]
        item_min_z = z + mesh_bounds_relative[0][2]
        item_max_x = x + mesh_bounds_relative[1][0]
        item_max_y = y + mesh_bounds_relative[1][1]
        item_max_z = z + mesh_bounds_relative[1][2]
        
        # STRICT bounds check - item must be COMPLETELY inside bin
        # When physics enabled, allow small tolerance since objects may shift slightly
        tolerance = 0.005 if self.use_physics_render else 0.0  # 5mm tolerance for physics
        out_of_bounds = (
            item_max_x > self.bin_dimension[0] + tolerance or
            item_max_y > self.bin_dimension[1] + tolerance or
            item_max_z > self.bin_dimension[2] + tolerance or
            item_min_x < -tolerance or 
            item_min_y < -tolerance or 
            item_min_z < -tolerance
        )
        
        if out_of_bounds:
            # Item goes out of bounds
            # If physics is enabled, let physics validation handle it (may shift back in)
            # If physics is disabled, this is a critical failure - terminate
            if self.use_physics_render:
                # With physics: Don't terminate yet, let physics settle and validate
                # If still out after physics, we'll handle it in the physics validation block
                pass  # Continue to placement
            else:
                # Without physics: Terminate immediately
                reward = 0.0
                placed = False
                terminated = True  # TERMINATE when out of bounds
                truncated = False
                
                utilization = self.total_volume_placed / self.bin_volume
                gap_ratio = self._compute_gap_metric()
                max_height = np.max(self.heightmap) if len(self.placed_meshes) > 0 else 0.0
                avg_height = np.mean(self.heightmap[self.heightmap > 0]) if np.any(self.heightmap > 0) else 0.0
                
                info = {
                    'counter': len(self.placed_meshes),
                    'ratio': utilization,
                    'utilization': utilization * 100.0,
                    'gap': gap_ratio,
                    'max_height': max_height,
                    'avg_height': avg_height,
                    'Valid': False,
                    'termination_reason': 'out_of_bounds'
                }
                
                # Generate next item and continue
                self.current_step += 1
                self.current_item_idx = np.random.randint(0, self.num_unique_items)
                
                # Safety check
                if self.current_step >= self.max_items:
                    truncated = True
                    observation = {
                        'obs': np.zeros(1 + self.rangeX_H * self.rangeY_H + self.k_placement * 4, dtype=np.float32),
                        'mask': np.zeros(self.k_placement, dtype=np.float32),
                        'point_cloud': np.zeros((self.num_sample_points, 3), dtype=np.float32)
                    }
                else:
                    observation = self._get_observation()
                
                if (terminated or truncated) and getattr(self, 'save_image', False) and getattr(self, 'renderer', None) is not None:
                    if hasattr(self.renderer, 'save_img'):
                        util = self.total_volume_placed / self.bin_volume
                        self.renderer.save_img(filename=f"episode_{self.episode_counter}_items_{len(self.placed_meshes)}_util_{util:.4f}.png", log_dir=getattr(self, 'log_dir', None))
                return observation, reward, terminated, truncated, info
        
        # Valid placement - proceed with item placement
        # Re-use rotated mesh from bounds check
        rotated_mesh = rotated_mesh_temp
        
        # Verify placement validity (debug check for heightmap)
        x_grid_start = int(x / self.resolution_action)
        y_grid_start = int(y / self.resolution_action)
        rangeX_item_H = int(np.ceil(mesh_extents[0] / self.resolution_heightmap))
        rangeY_item_H = int(np.ceil(mesh_extents[1] / self.resolution_heightmap))
        
        # Convert to heightmap grid
        x_h = int(x / self.resolution_heightmap)
        y_h = int(y / self.resolution_heightmap)
        
        # Check heightmap region
        x_h_end = min(x_h + rangeX_item_H, self.rangeX_H)
        y_h_end = min(y_h + rangeY_item_H, self.rangeY_H)
        
        if x_h_end > x_h and y_h_end > y_h:
            max_height_below = np.max(self.heightmap[x_h:x_h_end, y_h:y_h_end])
            expected_min_z = max_height_below
            
            # Warn if placement z is below existing heightmap
            if z < expected_min_z - 0.001:  # 1mm tolerance
                pass  # Disabled warning
                # print(f"Warning: Item {mesh_idx} rot {rot_idx} placed at z={z:.4f} but heightmap shows {max_height_below:.4f}")
        
        # Create a copy for rendering (before modifying)
        mesh_for_render = rotated_mesh.copy() if self.renderer is not None else None
        
        # Position mesh (modifies in-place for heightmap computation)
        rotated_mesh.apply_translation([x, y, z])
        
        # Update heightmap
        min_bounds = np.maximum(rotated_mesh.bounds[0], [0, 0, 0])
        max_bounds = np.minimum(rotated_mesh.bounds[1], self.bin_dimension)
        
        min_int = np.floor(min_bounds / self.resolution_heightmap).astype(int)
        max_int = np.ceil(max_bounds / self.resolution_heightmap).astype(int)
        
        rangeX_local = max_int[0] - min_int[0]
        rangeY_local = max_int[1] - min_int[1]
        
        if rangeX_local > 0 and rangeY_local > 0:
            heightMapT, maskT = shot_after_item_placement(
                rotated_mesh,
                self.ray_origins,
                self.ray_directions,
                rangeX_local,
                rangeY_local,
                start=min_int
            )
            
            # Verify shapes match
            expected_shape = (max_int[0] - min_int[0], max_int[1] - min_int[1])
            if heightMapT.shape != expected_shape:
                print(f"Warning: heightMapT shape {heightMapT.shape} != expected {expected_shape}")
                # Resize if needed
                if heightMapT.shape[0] > expected_shape[0] or heightMapT.shape[1] > expected_shape[1]:
                    heightMapT = heightMapT[:expected_shape[0], :expected_shape[1]]
            
            # ONLY update heightmap if physics is disabled
            # If physics enabled, we'll update after object settles
            if not self.use_physics_render:
                self.heightmap[min_int[0]:max_int[0], min_int[1]:max_int[1]] = np.maximum(
                    self.heightmap[min_int[0]:max_int[0], min_int[1]:max_int[1]],
                    heightMapT
                )
        
        # Render if enabled - use add_mesh() with actual mesh geometry
        body_id = None
        if self.renderer is not None:
            try:
                # IMPORTANT: mesh_for_render has origin at [0,0,0] (not centered at COM yet)
                # When passed to renderer, it will be centered at COM
                # So we need to adjust position to account for the mesh's COM offset
                # Position [x, y, z] should place the mesh's CORNER (min bounds), not its COM
                # After centering, we need: position_com = [x,y,z] + mesh.center_mass
                mesh_com = mesh_for_render.center_mass
                adjusted_position = [x + mesh_com[0], y + mesh_com[1], z + mesh_com[2]]
                
                body_id = self.renderer.add_mesh(
                    mesh_for_render, 
                    position=adjusted_position,  # Adjusted to account for COM centering
                    orientation=[0, 0, 0, 1]
                )
            except Exception as e:
                print(f"Warning: Failed to render mesh: {e}")
        
        # If physics enabled, validate settled position and update heightmap
        if self.use_physics_render and body_id is not None:
            import pybullet as p
            
            # Wait for object to settle before validation (sufficient time for stability)
            # Uses 200 steps for complex irregular shapes
            # Increased max_steps and relaxed velocity threshold to reduce false negatives
            settled = self.renderer.wait_for_settle(body_id, max_steps=400, velocity_threshold=0.03)
            if not settled:
                print(f"[WARNING] Object {mesh_idx} did not settle after 400 steps - treating as invalid placement")
                # Object still moving - INVALID placement
                # Remove from PyBullet scene immediately
                self.renderer.remove_body(body_id)
                
                # Invalid action - continue episode with 0 reward
                reward = 0.0
                terminated = False
                truncated = False
                utilization = self.total_volume_placed / self.bin_volume
                gap_ratio = self._compute_gap_metric()
                max_height = np.max(self.heightmap) if len(self.placed_meshes) > 0 else 0.0
                avg_height = np.mean(self.heightmap[self.heightmap > 0]) if np.any(self.heightmap > 0) else 0.0
                
                info = {
                    'counter': len(self.placed_meshes),
                    'ratio': utilization,
                    'utilization': utilization * 100.0,
                    'gap': gap_ratio,
                    'max_height': max_height,
                    'avg_height': avg_height,
                    'Valid': False,
                    'reason': 'physics_not_settled'
                }
                
                # Generate next item and continue
                self.current_step += 1
                self.current_item_idx = np.random.randint(0, self.num_unique_items)
                
                # Safety check
                if self.current_step >= self.max_items:
                    truncated = True
                    observation = {
                        'obs': np.zeros(1 + self.rangeX_H * self.rangeY_H + self.k_placement * 4, dtype=np.float32),
                        'mask': np.zeros(self.k_placement, dtype=np.float32),
                        'point_cloud': np.zeros((self.num_sample_points, 3), dtype=np.float32)
                    }
                else:
                    observation = self._get_observation()
                
                if (terminated or truncated) and getattr(self, 'save_image', False) and getattr(self, 'renderer', None) is not None:
                    if hasattr(self.renderer, 'save_img'):
                        util = self.total_volume_placed / self.bin_volume
                        self.renderer.save_img(filename=f"episode_{self.episode_counter}_items_{len(self.placed_meshes)}_util_{util:.4f}.png", log_dir=getattr(self, 'log_dir', None))
                return observation, reward, terminated, truncated, info
            
            # CRITICAL: Check if object stayed within bin bounds after physics
            # Get actual AABB from PyBullet (not planned position)
            aabb_min, aabb_max = p.getAABB(body_id)
            
            # Add tolerance for physics settling (objects may shift slightly)
            # Increased tolerance to 5cm to account for physics simulation noise
            tolerance = 0.05  # 5cm tolerance for physics settling
            
            # Check if object fell out of bounds or exceeds bin height
            # Use AABB bounds (not just center) to catch height violations
            out_of_bounds = (
                aabb_min[0] < -tolerance or aabb_max[0] > self.bin_dimension[0] + tolerance or  # X bounds
                aabb_min[1] < -tolerance or aabb_max[1] > self.bin_dimension[1] + tolerance or  # Y bounds
                aabb_min[2] < -tolerance or aabb_max[2] > self.bin_dimension[2] + tolerance     # Z bounds (floor + ceiling)
            )
            
            # Debug: Print AABB if out of bounds
            if out_of_bounds:
                print(f"[PHYSICS OUT OF BOUNDS] Item {mesh_idx}")
                print(f"  AABB min: [{aabb_min[0]:.4f}, {aabb_min[1]:.4f}, {aabb_min[2]:.4f}]")
                print(f"  AABB max: [{aabb_max[0]:.4f}, {aabb_max[1]:.4f}, {aabb_max[2]:.4f}]")
                print(f"  Bin dims: [{self.bin_dimension[0]:.4f}, {self.bin_dimension[1]:.4f}, {self.bin_dimension[2]:.4f}]")
                print(f"  Planned position: [{x:.4f}, {y:.4f}, {z:.4f}]")
            
            if out_of_bounds:
                # Object fell out after physics - INVALID placement
                # Remove from PyBullet scene
                self.renderer.remove_body(body_id)
                
                # Invalid action - continue episode with 0 reward
                reward = 0.0
                terminated = False
                truncated = False
                utilization = self.total_volume_placed / self.bin_volume
                gap_ratio = self._compute_gap_metric()
                max_height = np.max(self.heightmap) if len(self.placed_meshes) > 0 else 0.0
                avg_height = np.mean(self.heightmap[self.heightmap > 0]) if np.any(self.heightmap > 0) else 0.0
                
                info = {
                    'counter': len(self.placed_meshes),
                    'ratio': utilization,
                    'utilization': utilization * 100.0,
                    'gap': gap_ratio,
                    'max_height': max_height,
                    'avg_height': avg_height,
                    'Valid': False,
                    'reason': 'physics_out_of_bounds'
                }
                
                # Generate next item and continue
                self.current_step += 1
                self.current_item_idx = np.random.randint(0, self.num_unique_items)
                
                # Safety check
                if self.current_step >= self.max_items:
                    truncated = True
                    observation = {
                        'obs': np.zeros(1 + self.rangeX_H * self.rangeY_H + self.k_placement * 4, dtype=np.float32),
                        'mask': np.zeros(self.k_placement, dtype=np.float32),
                        'point_cloud': np.zeros((self.num_sample_points, 3), dtype=np.float32)
                    }
                else:
                    observation = self._get_observation()
                
                if (terminated or truncated) and getattr(self, 'save_image', False) and getattr(self, 'renderer', None) is not None:
                    if hasattr(self.renderer, 'save_img'):
                        util = self.total_volume_placed / self.bin_volume
                        self.renderer.save_img(filename=f"episode_{self.episode_counter}_items_{len(self.placed_meshes)}_util_{util:.4f}.png", log_dir=getattr(self, 'log_dir', None))
                return observation, reward, terminated, truncated, info
            
            # Object stayed in bounds - update heightmap from settled position
            # Re-raycast ENTIRE bin from PyBullet scene (not just new object)
            # This captures all objects including ones that might have moved
            
            # IMPORTANT: Get ACTUAL settled position for reward calculation
            actual_position, actual_orientation = p.getBasePositionAndOrientation(body_id)
            actual_x, actual_y, actual_z = actual_position
            
            # Create rays from above bin, shooting downward at each heightmap grid point
            ray_origins_list = []
            ray_ends_list = []
            
            for i in range(self.rangeX_H):
                for j in range(self.rangeY_H):
                    # Grid cell center in world coordinates
                    x_world = (i + 0.5) * self.resolution_heightmap
                    y_world = (j + 0.5) * self.resolution_heightmap
                    
                    # Ray starts above bin, shoots downward
                    ray_origin = [x_world, y_world, self.bin_dimension[2] + 0.5]
                    ray_end = [x_world, y_world, -0.1]
                    
                    ray_origins_list.append(ray_origin)
                    ray_ends_list.append(ray_end)
            
            # PyBullet rayTestBatch
            intersections = p.rayTestBatch(ray_origins_list, ray_ends_list, numThreads=0)
            
            # Compute heights
            new_heightmap = np.zeros((self.rangeX_H, self.rangeY_H))
            idx = 0
            for i in range(self.rangeX_H):
                for j in range(self.rangeY_H):
                    hit_object_id = intersections[idx][0]
                    hit_fraction = intersections[idx][2]
                    
                    if hit_object_id >= 0:  # Ray hit something
                        # Compute intersection height
                        ray_start_z = ray_origins_list[idx][2]
                        ray_end_z = ray_ends_list[idx][2]
                        height = ray_start_z + (ray_end_z - ray_start_z) * hit_fraction
                        new_heightmap[i, j] = max(0, height)  # Clamp to positive
                    else:
                        new_heightmap[i, j] = 0.0  # No hit = floor level
                    
                    idx += 1
            
            # Update heightmap
            self.heightmap = new_heightmap
            
            # Debug: Print heightmap stats after physics update
            if len(self.placed_meshes) % 5 == 0:  # Every 5 objects
                print(f"[Physics Heightmap] Items: {len(self.placed_meshes)}, "
                      f"Max height: {self.heightmap.max():.3f}m, "
                      f"Mean height: {self.heightmap.mean():.3f}m, "
                      f"Coverage: {(self.heightmap > 0.001).sum()}/{self.heightmap.size} "
                      f"({(self.heightmap > 0.001).sum()/self.heightmap.size*100:.1f}%)")
        
        # Update volume and placement record
        item_volume = self.volumes[mesh_idx]
        self.total_volume_placed += item_volume
        
        # Use ACTUAL settled position if physics enabled, otherwise use planned position
        if self.use_physics_render and body_id is not None:
            # actual_x, actual_y, actual_z already extracted above after physics settle
            reward_x, reward_y, reward_z = actual_x, actual_y, actual_z
        else:
            reward_x, reward_y, reward_z = x, y, z
            
        self.placed_meshes.append((mesh_idx, rot_idx, [reward_x, reward_y, reward_z]))
        
        # Check if bin is now full after placing this item
        # Note: Don't terminate just based on volume
        # Let the episode continue until no valid candidates found
        current_utilization = self.total_volume_placed / self.bin_volume
        
        # Reward calculation based on reward_type (using ACTUAL settled position)
        if self.reward_type == "ratio":
            # Simple volume ratio
            # Reward is purely based on volume utilization
            item_ratio = item_volume / self.bin_volume
            reward = item_ratio * 10.0
        
        elif self.reward_type == "ratio_height":
            # Volume ratio with height penalty AND compactness reward
            item_ratio = item_volume / self.bin_volume
            base_reward = item_ratio * 10.0
            
            # 1. Height penalty: Penalize high placements PROPORTIONAL to item value
            # Use ACTUAL settled z (reward_z), not planned z
            item_height_normalized = reward_z / self.bin_dimension[2]  # 0 = bottom, 1 = top
            
            # Scale penalty relative to base_reward to avoid overwhelming it
            # At mid-height (0.5): penalty = -0.5 * base_reward
            # At top (1.0): penalty = -2.0 * base_reward (very large!)
            height_penalty = -2.0 * base_reward * (item_height_normalized ** 2)
            
            # 2. Compactness bonus: Encourage dense packing (more coverage with lower height)
            # Measure how efficiently the heightmap is used
            if len(self.placed_meshes) > 2:  # Need at least 3 items for meaningful gap
                current_gap = self._compute_gap_metric()
                # Gap penalty: Higher gap = more wasted space = lower reward
                # Scale relative to base_reward
                # At gap=0.5 (50% waste): penalty = -0.25 * base_reward
                # At gap=1.0 (100% waste): penalty = -0.5 * base_reward
                gap_penalty = -0.2 * base_reward * min(1.0, current_gap)
            else:
                gap_penalty = 0.0
            
            reward = base_reward + height_penalty + gap_penalty
        
        elif self.reward_type == "shaped":
            # NEW: Improved reward shaping for better learning
            # Base reward: volume utilization (SCALED DOWN to 0-1 range)
            item_ratio = item_volume / self.bin_volume
            base_reward = item_ratio  # 0-1 instead of 0-10
            
            # 1. Height penalty: Strongly encourage low placements
            # Penalize high placements exponentially to guide agent to fill from bottom
            item_height_normalized = z / self.bin_dimension[2]  # 0 = bottom, 1 = top
            height_penalty = -0.3 * (item_height_normalized ** 2)  # Scaled down from -2.0
            
            # 2. Compactness reward: Encourage placing near existing items
            # Measure how much of heightmap is "activated" (non-zero)
            heightmap_coverage = np.count_nonzero(self.heightmap) / self.heightmap.size
            compactness_bonus = heightmap_coverage * 0.1  # Scaled down from 0.5
            
            # 3. Stability bonus: Reward placements on flat, stable surfaces
            # Check local heightmap variance in placement region
            x_h = int(x / self.resolution_heightmap)
            y_h = int(y / self.resolution_heightmap)
            x_h_end = min(x_h + 3, self.rangeX_H)  # 3x3 region
            y_h_end = min(y_h + 3, self.rangeY_H)
            
            if x_h_end > x_h and y_h_end > y_h:
                local_heightmap = self.heightmap[x_h:x_h_end, y_h:y_h_end]
                height_variance = np.var(local_heightmap)
                stability_bonus = 0.1 / (1.0 + height_variance * 20)  # Flat surface = high bonus (scaled down from 0.4)
            else:
                stability_bonus = 0.03
            
            # 4. Gap penalty: Penalize creating isolated high regions
            # Compare placed height to average heightmap height
            avg_height = np.mean(self.heightmap[self.heightmap > 0]) if np.any(self.heightmap > 0) else 0
            height_diff = abs(z - avg_height)
            gap_penalty = -0.1 * (height_diff / self.bin_dimension[2])  # Penalize large height differences (scaled down from -0.5)
            
            # Combined reward (target range: ~0-1.5 per step)
            reward = base_reward + height_penalty + compactness_bonus + stability_bonus + gap_penalty
        
        elif self.reward_type == "C+P+S":
            # Compactness + Pyramid + Stability (original shaping)
            item_ratio = item_volume / self.bin_volume
            
            # Compactness (C): Prefer lower center of mass
            item_height_normalized = z / self.bin_dimension[2]
            compactness_bonus = 1.0 - item_height_normalized
            
            # Pyramid (P): Prefer placements near bin center
            bin_center_x = self.bin_dimension[0] / 2
            bin_center_y = self.bin_dimension[1] / 2
            distance_to_center = np.sqrt((x - bin_center_x)**2 + (y - bin_center_y)**2)
            max_distance = np.sqrt(bin_center_x**2 + bin_center_y**2)
            pyramid_bonus = 1.0 - (distance_to_center / max_distance)
            
            # Stability (S): Prefer placements on stable heightmap
            x_h = int(x / self.resolution_heightmap)
            y_h = int(y / self.resolution_heightmap)
            x_h_end = min(x_h + 3, self.rangeX_H)
            y_h_end = min(y_h + 3, self.rangeY_H)
            
            if x_h_end > x_h and y_h_end > y_h:
                local_heightmap = self.heightmap[x_h:x_h_end, y_h:y_h_end]
                height_variance = np.var(local_heightmap)
                stability_bonus = 1.0 / (1.0 + height_variance * 10)
            else:
                stability_bonus = 0.5
            
            reward = item_ratio * 10.0 + \
                     compactness_bonus * 0.5 + \
                     pyramid_bonus * 0.2 + \
                     stability_bonus * 0.3
        
        else:
            # Fallback to simple ratio
            item_ratio = item_volume / self.bin_volume
            reward = item_ratio * 10.0
        
        # Compute comprehensive metrics
        utilization = self.total_volume_placed / self.bin_volume
        gap_ratio = self._compute_gap_metric()
        max_height = np.max(self.heightmap) if len(self.placed_meshes) > 0 else 0.0
        avg_height = np.mean(self.heightmap[self.heightmap > 0]) if np.any(self.heightmap > 0) else 0.0
        
        info = {
            'counter': len(self.placed_meshes),
            'ratio': utilization,
            'utilization': utilization * 100.0,  # Percentage for easier reading
            'gap': gap_ratio,
            'max_height': max_height,
            'avg_height': avg_height,
            'Valid': True
        }
        
        # Visualize heightmap if enabled
        if self.visualize_heightmap and placed:
            self._visualize_heightmap_step()
        
        # Move to next item
        self.current_step += 1
        
        # Generate next item
        self.current_item_idx = np.random.randint(0, self.num_unique_items)
        
        # Check termination conditions
        terminated = False
        truncated = False
        
        if self.current_step >= self.max_items:
            # Hit safety limit
            truncated = True
                
        if terminated or truncated:
            # Episode finished
            observation = {
                'obs': np.zeros(1 + self.rangeX_H * self.rangeY_H + self.k_placement * 4, dtype=np.float32),
                'mask': np.zeros(self.k_placement, dtype=np.float32),
                'point_cloud': np.zeros((self.num_sample_points, 3), dtype=np.float32)
            }
        else:
            observation = self._get_observation()
            
            # Check if next observation has valid candidates
            # If not, episode terminates
            if np.sum(observation['mask']) == 0:
                terminated = True
                
                utilization = self.total_volume_placed / self.bin_volume
                gap_ratio = self._compute_gap_metric()
                max_height = np.max(self.heightmap) if len(self.placed_meshes) > 0 else 0.0
                avg_height = np.mean(self.heightmap[self.heightmap > 0]) if np.any(self.heightmap > 0) else 0.0
                
                # Update info to reflect final state
                info = {
                    'counter': len(self.placed_meshes),
                    'ratio': utilization,
                    'utilization': utilization * 100.0,
                    'gap': gap_ratio,
                    'max_height': max_height,
                    'avg_height': avg_height,
                    'Valid': True
                }
        
        if (terminated or truncated) and getattr(self, 'save_image', False) and getattr(self, 'renderer', None) is not None:
            if hasattr(self.renderer, 'save_img'):
                util = self.total_volume_placed / self.bin_volume
                self.renderer.save_img(filename=f"episode_{self.episode_counter}_items_{len(self.placed_meshes)}_util_{util:.4f}.png", log_dir=getattr(self, 'log_dir', None))
                
        return observation, reward, terminated, truncated, info
    
    def render(self):
        """Render current packing state."""
        if self.renderer is not None:
            # Renderer auto-renders on add_item calls
            pass
    
    def _visualize_heightmap_step(self):
        """Visualize heightmap after placing an item (updates same window)."""
        try:
            import matplotlib.pyplot as plt
            
            # Create figure on first call
            if self._heightmap_fig is None:
                plt.ion()  # Enable interactive mode
                self._heightmap_fig, self._heightmap_ax = plt.subplots(figsize=(10, 8))
                self._heightmap_im = self._heightmap_ax.imshow(
                    self.heightmap, cmap='viridis', origin='lower',
                    vmin=0, vmax=self.bin_dimension[2]
                )
                self._heightmap_cbar = self._heightmap_fig.colorbar(self._heightmap_im, ax=self._heightmap_ax, label='Height (m)')
                self._heightmap_ax.set_xlabel('Y grid')
                self._heightmap_ax.set_ylabel('X grid')
                self._heightmap_ax.grid(True, alpha=0.3, color='white', linewidth=0.5)
                # Create text object for stats
                self._heightmap_text = self._heightmap_ax.text(
                    0.02, 0.98, '', transform=self._heightmap_ax.transAxes,
                    fontsize=10, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
                )
            
            # Update data
            self._heightmap_im.set_data(self.heightmap)
            
            # Update title
            self._heightmap_ax.set_title(f'Heightmap - Step {len(self.placed_meshes)} (Utilization: {self.total_volume_placed/self.bin_volume*100:.1f}%)')
            
            # Update stats text
            stats_text = (f"Items: {len(self.placed_meshes)}\n"
                         f"Max height: {self.heightmap.max():.3f}m\n"
                         f"Mean height: {self.heightmap.mean():.3f}m\n"
                         f"Coverage: {(self.heightmap > 0).sum()}/{self.heightmap.size} "
                         f"({(self.heightmap > 0).sum()/self.heightmap.size*100:.1f}%)")
            self._heightmap_text.set_text(stats_text)
            
            # Redraw
            self._heightmap_fig.canvas.draw()
            self._heightmap_fig.canvas.flush_events()
            plt.pause(0.01)  # Brief pause to update display
            
        except ImportError:
            print("Warning: matplotlib not available for heightmap visualization")
        except Exception as e:
            print(f"Warning: Failed to visualize heightmap: {e}")
    
    def close(self):
        """Cleanup resources."""
        # Don't close renderer or heightmap visualization - let user close manually
        # This allows inspection after testing
        pass


if __name__ == "__main__":
    # Test environment
    print("Testing IrregularPackingEnv...")
    
    env = IrregularPackingEnv(
        dataset_path="D:/data/kitchen",
        bin_dimension=[0.32, 0.32, 0.30],
        num_items=10,
        k_placement=30
    )
    
    obs, info = env.reset(seed=42)
    print(f"Observation keys: {obs.keys()}")
    print(f"  obs shape: {obs['obs'].shape}")
    print(f"  mask shape: {obs['mask'].shape}")
    print(f"  point_cloud shape: {obs['point_cloud'].shape}")
    print(f"  valid actions: {obs['mask'].sum()}")
    
    # Test step
    valid_actions = np.where(obs['mask'] == 1)[0]
    if len(valid_actions) > 0:
        action = valid_actions[0]
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"\nAfter step:")
        print(f"  reward: {reward:.4f}")
        print(f"  terminated: {terminated}")
        print(f"  heightmap max: {obs['obs'][1:1+32*32].max():.4f}")
    
    print("\nEnvironment test passed!")

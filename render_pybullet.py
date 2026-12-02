from typing import List
import os
import time
import datetime
import numpy as np
import pybullet as p
import pybullet_data


# Color palette for boxes
COLOR_PALETTE = [
    [1.0, 0.0, 0.0, 1],      # Red
    [0.0, 1.0, 0.0, 1],      # Green
    [0.0, 0.0, 1.0, 1],      # Blue
    [1.0, 1.0, 0.0, 1],      # Yellow
    [1.0, 0.0, 1.0, 1],      # Magenta
    [0.0, 1.0, 1.0, 1],      # Cyan
    [1.0, 0.5, 0.0, 1],      # Orange
    [0.5, 0.0, 1.0, 1],      # Purple
    [0.0, 0.5, 1.0, 1],      # Sky Blue
    [1.0, 0.0, 0.5, 1],      # Pink
    [0.5, 1.0, 0.0, 1],      # Lime
    [0.0, 1.0, 0.5, 1],      # Spring Green
]


class PyBulletRender:
    """
    PyBullet-based renderer for 3D bin packing visualization.
    Provides interactive camera control and physics-based rendering.
    """
    
    def __init__(
            self,
            container_size: List[int],
            win_size: List[int] = [600, 600],
            use_gui: bool = True,
            auto_render: bool = True,
            scale: List[float] = [1.0, 1.0, 1.0],
            simulation_scale: float = 1.0,
            use_physics: bool = True,
            keep_alive: bool = False
        ) -> None:
        """
        Initialize PyBullet renderer.
        
        Args:
            container_size: [width, height, depth] of the container
            win_size: Window size [width, height]
            use_gui: If True, use GUI mode (interactive), else DIRECT mode
            auto_render: If True, automatically hold on after adding items
            scale: Scale factor for container and items [x, y, z]
            simulation_scale: Additional simulation scale (for compatibility)
            use_physics: If True, objects have mass and gravity (realistic physics)
            keep_alive: If True, don't auto-close PyBullet window on cleanup (for testing/visualization)
        """
        self.container_size = np.array(container_size, dtype=float)
        self.scale = np.array(scale, dtype=float)
        self.simulation_scale = simulation_scale
        self.item_idx = 0
        self.auto_render = auto_render
        self.use_physics = use_physics
        self.keep_alive = keep_alive
        self.item_ids = []  # Store all item body IDs
        
        # Connect to PyBullet
        if use_gui:
            self.client = p.connect(p.GUI)
            # Hide GUI panels - only show 3D viewer
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)  # Hide side panels
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)  # Enable shadows
        else:
            # DIRECT mode for headless simulation (multiprocessing-safe)
            self.client = p.connect(p.DIRECT)
        
        # Limit PyBullet thread pool to reduce resource conflicts in multiprocessing
        # Default is 11 threads per process, reduce to 4 for stability
        p.setPhysicsEngineParameter(numSolverIterations=10, numSubSteps=1)
        
        # Set additional search path for plane.urdf
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        
        # Setup physics - use standard Earth gravity
        p.setGravity(0, 0, -10.0)
        
        # Physics engine parameters
        p.setPhysicsEngineParameter(
            constraintSolverType=p.CONSTRAINT_SOLVER_LCP_PGS,  # LCP-PGS solver
            globalCFM=0.0001,  # Constraint Force Mixing
            numSolverIterations=10  # Solver iterations for accuracy
        )
        
        # Create container
        self._init_container()
        
        # Setup camera
        self._setup_camera()
        
    def _setup_camera(self) -> None:
        """Setup camera position and orientation (top-down view)."""
        bin_size = self.container_size * self.scale
        
        # Camera parameters (top-down view for better packing visualization)
        camera_distance = 1.5 * max(bin_size)  # Closer to see details
        camera_yaw = 90.0                      # 90 degrees (side view rotated)
        camera_pitch = -85.0                   # -85 degrees (almost top-down)
        camera_target = [bin_size[0]/2, bin_size[1]/2, 0.0]  # Look at bin floor center
        
        p.resetDebugVisualizerCamera(
            cameraDistance=camera_distance,
            cameraYaw=camera_yaw,
            cameraPitch=camera_pitch,
            cameraTargetPosition=camera_target
        )
    
    def wait_for_settle(self, body_id: int, max_steps: int = 30, velocity_threshold: float = 0.03) -> bool:
        """Wait for object to settle (stop moving).
        
        Args:
            body_id: PyBullet body ID to monitor
            max_steps: Maximum simulation steps to wait (reduced for training speed)
            velocity_threshold: Consider settled if velocity < this threshold (relaxed)
            
        Returns:
            True if settled, False if timeout
        """
        for step in range(max_steps):
            p.stepSimulation()
            
            # Get linear and angular velocity
            linear_vel, angular_vel = p.getBaseVelocity(body_id)
            linear_speed = np.linalg.norm(linear_vel)
            angular_speed = np.linalg.norm(angular_vel)
            
            # Check if settled
            if linear_speed < velocity_threshold and angular_speed < velocity_threshold:
                # Wait a few more steps to be sure
                for _ in range(10):
                    p.stepSimulation()
                return True
        
        # Timeout - object still moving
        return False
    
    def _init_scene(self) -> None:
        """Placeholder for scene initialization."""
        pass
    
    def _init_container(self) -> None:
        """Create container with collision walls (floor + 4 sides)."""
        w, h, d = self.container_size * self.scale
        
        # Create collision walls
        wall_thickness = 0.01  # 1cm thick walls
        wall_color = [0.7, 0.7, 0.7, 0.3]  # Light gray, semi-transparent
        
        # Floor (bottom)
        floor_shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[w/2, h/2, wall_thickness/2]
        )
        floor_visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[w/2, h/2, wall_thickness/2],
            rgbaColor=wall_color
        )
        p.createMultiBody(
            baseMass=0,  # Static
            baseCollisionShapeIndex=floor_shape,
            baseVisualShapeIndex=floor_visual,
            basePosition=[w/2, h/2, -wall_thickness/2]
        )
        
        # Wall 1: Front (y=0)
        wall1_shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[w/2, wall_thickness/2, d/2]
        )
        wall1_visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[w/2, wall_thickness/2, d/2],
            rgbaColor=wall_color
        )
        p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=wall1_shape,
            baseVisualShapeIndex=wall1_visual,
            basePosition=[w/2, -wall_thickness/2, d/2]
        )
        
        # Wall 2: Back (y=h)
        wall2_shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[w/2, wall_thickness/2, d/2]
        )
        wall2_visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[w/2, wall_thickness/2, d/2],
            rgbaColor=wall_color
        )
        p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=wall2_shape,
            baseVisualShapeIndex=wall2_visual,
            basePosition=[w/2, h+wall_thickness/2, d/2]
        )
        
        # Wall 3: Left (x=0)
        wall3_shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[wall_thickness/2, h/2, d/2]
        )
        wall3_visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[wall_thickness/2, h/2, d/2],
            rgbaColor=wall_color
        )
        p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=wall3_shape,
            baseVisualShapeIndex=wall3_visual,
            basePosition=[-wall_thickness/2, h/2, d/2]
        )
        
        # Wall 4: Right (x=w)
        wall4_shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[wall_thickness/2, h/2, d/2]
        )
        wall4_visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[wall_thickness/2, h/2, d/2],
            rgbaColor=wall_color
        )
        p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=wall4_shape,
            baseVisualShapeIndex=wall4_visual,
            basePosition=[w+wall_thickness/2, h/2, d/2]
        )
        
        # Draw wireframe edges for visualization
        corners = [
            [0, 0, 0],      # 0: bottom-front-left
            [w, 0, 0],      # 1: bottom-front-right
            [w, h, 0],      # 2: bottom-back-right
            [0, h, 0],      # 3: bottom-back-left
            [0, 0, d],      # 4: top-front-left
            [w, 0, d],      # 5: top-front-right
            [w, h, d],      # 6: top-back-right
            [0, h, d],      # 7: top-back-left
        ]
        
        edges = [
            # Bottom face
            (0, 1), (1, 2), (2, 3), (3, 0),
            # Top face
            (4, 5), (5, 6), (6, 7), (7, 4),
            # Vertical edges
            (0, 4), (1, 5), (2, 6), (3, 7)
        ]
        
        line_color = [0, 0, 0]
        for edge in edges:
            p.addUserDebugLine(
                corners[edge[0]],
                corners[edge[1]],
                lineColorRGB=line_color,
                lineWidth=2,
                lifeTime=0
            )
    
    def add_item(self, item_size: List[int], item_pos: List[int], dir: str = "") -> None:
        """
        Add a box item to the visualization.
        
        Args:
            item_size: [width, height, depth] of the item
            item_pos: [x, y, z] position (bottom-left-front corner)
            dir: Direction/orientation (currently unused)
        """
        # Convert to numpy arrays
        size = np.array(item_size, dtype=float) * self.scale
        pos = np.array(item_pos, dtype=float) * self.scale
        
        # Calculate center position
        center_pos = pos + size / 2
        
        # Create box collision shape
        half_extents = size / 2
        collision_shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=half_extents.tolist()
        )
        
        # Create visual shape with color
        color = COLOR_PALETTE[self.item_idx % len(COLOR_PALETTE)]
        visual_shape = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half_extents.tolist(),
            rgbaColor=color
        )
        
        # Create multi-body with physics-based mass
        mass = 1.0 if self.use_physics else 0.0  # Dynamic vs static
        body_id = p.createMultiBody(
            baseMass=mass,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=center_pos.tolist(),
            baseOrientation=[0, 0, 0, 1]  # No rotation
        )
        
        self.item_ids.append(body_id)
        self.item_idx += 1
        
        # Run physics simulation to let object settle
        if self.use_physics:
            self.simulate(steps=60)  # ~1 second at 60Hz
        
        # Brief update
        if self.auto_render:
            self.render()
    
    def add_mesh(self, mesh, position: List[float] = None, orientation: List[float] = None, 
                 show_bbox: bool = False, show_convex: bool = False) -> int:
        """
        Add an irregular mesh item to the visualization.
        
        Args:
            mesh: Trimesh object
            position: [x, y, z] position (default: [0, 0, 0])
            orientation: Quaternion [x, y, z, w] (default: [0, 0, 0, 1])
            show_bbox: If True, draw bounding box wireframe
            show_convex: If True, draw convex hull decomposition wireframe
        
        Returns:
            body_id: PyBullet body ID
        """
        if position is None:
            position = [0, 0, 0]
        if orientation is None:
            orientation = [0, 0, 0, 1]
        
        # Scale position
        position = np.array(position) * self.scale
        
        # IMPORTANT: Center mesh at its COM before loading to PyBullet
        # This ensures the mesh origin is at the center of mass
        # so PyBullet will compute physics correctly
        mesh_centered = mesh.copy()
        mesh_centered.vertices -= mesh.center_mass
        
        # Create temporary mesh file with unique timestamp to avoid caching
        import time
        timestamp = str(time.time()).replace('.', '_')
        temp_file = f"temp_mesh_{self.item_idx}_{timestamp}.obj"
        mesh_centered.export(temp_file)
        
        # Disable file caching in PyBullet
        import pybullet as p
        p.setPhysicsEngineParameter(enableFileCaching=0)
        
        # Create visual shape
        color = COLOR_PALETTE[self.item_idx % len(COLOR_PALETTE)]
        visual_shape = p.createVisualShape(
            shapeType=p.GEOM_MESH,
            fileName=temp_file,
            rgbaColor=color,
            specularColor=[0.4, 0.4, 0.4]
        )
        
        # Create collision shape
        collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_MESH,
            fileName=temp_file
        )
        
        # Calculate mass based on volume
        mass = mesh.volume if self.use_physics else 0.0  # mass = volume (density = 1.0)
        
        # Create multi-body with physics
        # Now baseInertialFramePosition=[0,0,0] is correct because mesh is centered at COM
        body_id = p.createMultiBody(
            baseMass=mass,
            baseInertialFramePosition=[0, 0, 0],  # COM is at origin now
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=position.tolist(),
            baseOrientation=orientation,
            useMaximalCoordinates=True
        )
        
        # Set dynamics properties
        if self.use_physics:
            p.changeDynamics(
                body_id, -1,
                linearDamping=0.1,
                angularDamping=0.1,
                contactProcessingThreshold=0
            )
        
        # Clean up temp file immediately
        if os.path.exists(temp_file):
            try:
                os.remove(temp_file)
            except:
                pass  # Ignore if file is locked
        
        # Draw visualizations if requested
        if show_bbox:
            self.draw_mesh_bbox(mesh, position)
        if show_convex:
            self.draw_convex_hull(mesh, position)
        
        self.item_ids.append(body_id)
        self.item_idx += 1
        
        # Run physics simulation to let object settle
        if self.use_physics:
            self.simulate(steps=60)  # ~1 second at 60Hz
        
        # Brief update
        if self.auto_render:
            self.render()
        
        return body_id
    
    def draw_mesh_bbox(self, mesh, position: np.ndarray) -> None:
        """
        Draw bounding box wireframe for a mesh.
        
        Args:
            mesh: Trimesh object
            position: Position where mesh is placed
        """
        # Get bounding box from trimesh
        bounds = mesh.bounds  # [[min_x, min_y, min_z], [max_x, max_y, max_z]]
        extents = mesh.extents  # [width, height, depth]
        
        # Calculate corners in local coordinates
        min_corner = bounds[0]
        max_corner = bounds[1]
        
        corners = [
            min_corner,
            [max_corner[0], min_corner[1], min_corner[2]],
            [max_corner[0], max_corner[1], min_corner[2]],
            [min_corner[0], max_corner[1], min_corner[2]],
            [min_corner[0], min_corner[1], max_corner[2]],
            [max_corner[0], min_corner[1], max_corner[2]],
            max_corner,
            [min_corner[0], max_corner[1], max_corner[2]],
        ]
        
        # Transform to world coordinates
        corners = [np.array(c) + position for c in corners]
        
        # Define edges
        edges = [
            # Bottom face
            (0, 1), (1, 2), (2, 3), (3, 0),
            # Top face
            (4, 5), (5, 6), (6, 7), (7, 4),
            # Vertical edges
            (0, 4), (1, 5), (2, 6), (3, 7)
        ]
        
        # Draw edges in yellow to distinguish from container
        bbox_color = [1, 1, 0]  # Yellow
        for edge in edges:
            p.addUserDebugLine(
                corners[edge[0]].tolist(),
                corners[edge[1]].tolist(),
                lineColorRGB=bbox_color,
                lineWidth=1.5,
                lifeTime=0
            )
    
    def draw_convex_hull(self, mesh, position: np.ndarray) -> None:
        """
        Draw convex hull wireframe for a mesh.
        
        This shows the actual convex hull of the mesh, which is used by
        PyBullet for collision detection (via VHACD decomposition).
        
        Args:
            mesh: Trimesh object
            position: Position where mesh is placed
        """
        try:
            import trimesh
            
            # Compute convex hull of the mesh
            # VHACD decomposes complex meshes into multiple convex hulls
            # For visualization, we show the overall convex hull
            hull = mesh.convex_hull
            
            # Transform hull vertices to world coordinates
            hull_vertices = hull.vertices + position
            
            # Draw edges of convex hull
            convex_color = [0, 1, 0]  # Green for convex hull
            for edge in hull.edges_unique:
                p.addUserDebugLine(
                    hull_vertices[edge[0]].tolist(),
                    hull_vertices[edge[1]].tolist(),
                    lineColorRGB=convex_color,
                    lineWidth=2,
                    lifeTime=0
                )
            
            print(f"[DEBUG] Convex hull: {len(hull.vertices)} vertices, {len(hull.edges_unique)} edges")
            print(f"[DEBUG] Original mesh: {len(mesh.vertices)} vertices")
            print(f"[DEBUG] Convex hull volume ratio: {hull.volume / mesh.volume:.2%}")
            
        except Exception as e:
            print(f"[WARNING] Failed to compute convex hull: {e}")
    
    def render(self) -> None:
        """Update the visualization."""
        if p.isConnected():
            p.stepSimulation()
            time.sleep(0.01)
    
    def simulate(self, steps: int = 60, sleep_per_step: float = 0.001) -> None:
        """
        Run physics simulation for a number of steps to let objects settle.
        
        Args:
            steps: Number of simulation steps (default 60 = ~1 second at 60Hz)
            sleep_per_step: Sleep time per step for visualization
        """
        if not p.isConnected() or not self.use_physics:
            return
        
        for _ in range(steps):
            p.stepSimulation()
            if sleep_per_step > 0:
                time.sleep(sleep_per_step)
    
    def hold_on(self) -> None:
        """Keep the window open for interaction."""
        print("Visualization active. Close the window to continue...")
        while p.isConnected():
            p.stepSimulation()  # Keep simulation running
            time.sleep(1./240.)  # 240 Hz
    
    def save_img(self, filename: str = None, log_dir: str = None) -> None:
        """
        Save screenshot of current view.
        
        Args:
            filename: Output filename. If None, auto-generate with timestamp.
            log_dir: Directory to save the image. If None, uses "images/tmp".
        """
        if filename is None:
            time_str = datetime.datetime.now().strftime("%Y.%m.%d-%H-%M-%S")
            filename = f"packing_{time_str}.png"
        
        if log_dir is not None:
            path = os.path.join(log_dir, "images")
        else:
            path = os.path.join("images", "tmp")
            
        if not os.path.exists(path):
            os.makedirs(path)
        
        full_path = os.path.join(path, filename)
        
        # Get camera info
        width, height = 1024, 1024
        
        # Calculate centered top-down view that fits the whole bin
        bin_size = self.container_size * self.scale
        cam_target = [bin_size[0]/2, bin_size[1]/2, 0.0]
        # Camera distance must account for bin height so the top of the bin isn't clipped
        cam_distance = bin_size[2] + max(bin_size) * 1.1
        
        import pybullet as p
        view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=cam_target,
            distance=cam_distance,
            yaw=0.0,
            pitch=-89.9,
            roll=0,
            upAxisIndex=2
        )
        
        proj_matrix = p.computeProjectionMatrixFOV(
            fov=60, aspect=1.0, nearVal=0.01, farVal=100.0
        )
        
        # Capture image
        img_arr = p.getCameraImage(
            width, height,
            viewMatrix=view_matrix,
            projectionMatrix=proj_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL
        )
        
        # Save image
        rgb_array = np.array(img_arr[2]).reshape(height, width, 4)
        
        from PIL import Image
        img = Image.fromarray(rgb_array[:, :, :3], 'RGB')
        img.save(full_path)
        print(f"Screenshot saved to {full_path}")
    
    def remove_body(self, body_id: int) -> None:
        """Remove a body from the simulation (for invalid physics placements).
        
        Args:
            body_id: PyBullet body ID to remove
        """
        if p.isConnected():
            try:
                p.removeBody(body_id)
                # Remove from item_ids list if present
                if body_id in self.item_ids:
                    self.item_ids.remove(body_id)
            except Exception as e:
                print(f"Warning: Failed to remove body {body_id}: {e}")
    
    def clear_scene(self) -> None:
        """Clear all items from the scene (for multi-episode rendering).
        Keeps container/ground plane intact.
        """
        if p.isConnected():
            # Remove all tracked item bodies
            for body_id in list(self.item_ids):  # Use list() to avoid modification during iteration
                try:
                    p.removeBody(body_id)
                except Exception as e:
                    print(f"Warning: Failed to remove body {body_id}: {e}")
            
            # Clear the list
            self.item_ids.clear()
            self.item_idx = 0
    
    def close(self) -> None:
        """Close the PyBullet connection."""
        if not self.keep_alive and p.isConnected():
            p.disconnect()
    
    def __del__(self):
        """Destructor to ensure clean disconnect."""
        if not self.keep_alive and p.isConnected():
            p.disconnect()


if __name__ == "__main__":
    # Test the renderer
    render = PyBulletRender([10, 10, 10], use_gui=True, auto_render=False)
    
    # Add some test items
    render.add_item([2, 3, 2], [0, 0, 0])
    render.add_item([1, 1, 1], [2, 0, 0])
    render.add_item([3, 2, 1], [0, 3, 0])
    render.add_item([2, 2, 3], [3, 0, 0])
    
    # Keep window open
    render.hold_on()

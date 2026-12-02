"""
Utility functions for irregular bin packing with ray-casting heightmap.
"""

import numpy as np
import trimesh
import pybullet as p
import cv2


def gen_ray_origin_direction(xRange, yRange, resolution, shift=0.001):
    """
    Generate ray origins and directions for heightmap computation.
    Rays shoot UPWARD from below the bin to measure heights.
    
    Args:
        xRange: number of grid cells in X direction
        yRange: number of grid cells in Y direction  
        resolution: grid resolution in meters (e.g., 0.01 = 1cm)
        shift: small offset to avoid boundary issues
    Returns:
        ray_origins: (xRange, yRange, 3) - starting points below bin
        ray_directions: (xRange, yRange, 3) - upward direction vectors
    """
    origin = np.zeros((xRange * yRange, 3))
    
    # Grid coordinates
    for i in range(xRange):
        for j in range(yRange):
            idx = i * yRange + j
            # Ray starts at grid center, far below (z = -1000m)
            origin[idx] = [(i + 0.5) * resolution, (j + 0.5) * resolution, -10e2]
    
    origin = origin.reshape((xRange, yRange, 3))
    
    # Upward direction (positive Z) - rays shoot from below upward
    direction = np.zeros_like(origin)
    direction[:, :, 2] = 1
    
    return origin, direction


def shot_item(mesh, ray_origins, ray_directions, xRange, yRange, start=[0, 0, 0]):
    """
    Compute heightmap of an item mesh using ray-casting.
    Returns both top surface and bottom surface heights.
    
    Args:
        mesh: trimesh.Trimesh object (item to measure)
        ray_origins: (H, W, 3) - ray starting points
        ray_directions: (H, W, 3) - ray direction vectors
        xRange: number of rays in X
        yRange: number of rays in Y
        start: [x, y, z] offset for selecting ray subset
    Returns:
        heightMapT: (xRange, yRange) - top surface heights
        heightMapB: (xRange, yRange) - bottom surface heights  
        maskT: (xRange, yRange) - valid top intersections (1=hit, 0=miss)
        maskB: (xRange, yRange) - valid bottom intersections
    """
    mesh = mesh.copy()
    mesh.apply_translation(-mesh.bounding_box.vertices[0])  # Move to origin
    
    # Initialize outputs
    heightMapB = np.zeros(xRange * yRange)
    heightMapT = np.zeros(xRange * yRange)
    maskB = np.zeros(xRange * yRange)
    maskT = np.zeros(xRange * yRange)
    
    # Select ray subset
    ray_origins_subset = ray_origins[start[0]:start[0]+xRange, start[1]:start[1]+yRange].copy().reshape((-1, 3))
    ray_directions_subset = ray_directions[start[0]:start[0]+xRange, start[1]:start[1]+yRange].copy().reshape(-1, 3)
    
    # Shoot downward for bottom surface
    index_tri_B, index_ray_B, locations_B = mesh.ray.intersects_id(
        ray_origins=ray_origins_subset,
        ray_directions=ray_directions_subset,
        return_locations=True,
        multiple_hits=False
    )
    
    if len(index_ray_B) != 0:
        heightMapB[index_ray_B] = locations_B[:, 2]
        maskB[index_ray_B] = 1
    else:
        heightMapB[:] = 0
        maskB[:] = 1
    
    heightMapB = heightMapB.reshape((xRange, yRange))
    maskB = maskB.reshape((xRange, yRange))
    
    # Flip rays upward for top surface
    ray_origins_subset[:, 2] *= -1
    ray_directions_subset[:, 2] *= -1
    
    index_tri_T, index_ray_T, locations_T = mesh.ray.intersects_id(
        ray_origins=ray_origins_subset,
        ray_directions=ray_directions_subset,
        return_locations=True,
        multiple_hits=False
    )
    
    if len(index_ray_T) != 0:
        heightMapT[index_ray_T] = locations_T[:, 2]
        maskT[index_ray_T] = 1
    else:
        heightMapT[:] = mesh.extents[2]
        maskT[:] = 1
    
    heightMapT = heightMapT.reshape((xRange, yRange))
    maskT = maskT.reshape((xRange, yRange))
    
    return heightMapT, heightMapB, maskT, maskB


def shot_after_item_placement(mesh, ray_origins, ray_directions, xRange, yRange, start=[0, 0, 0]):
    """
    Update heightmap after placing an item (only top surface needed).

    
    Args:
        mesh: trimesh.Trimesh object (already positioned in bin)
        ray_origins: (H, W, 3) - ray starting points
        ray_directions: (H, W, 3) - ray direction vectors
        xRange: number of rays in X
        yRange: number of rays in Y
        start: [x, y, z] offset
    Returns:
        heightMapT: (xRange, yRange) - top surface heights
        maskT: (xRange, yRange) - valid intersections
    """
    mesh = mesh.copy()
    
    heightMapT = np.zeros(xRange * yRange)
    maskT = np.zeros(xRange * yRange)
    
    ray_origins_subset = ray_origins[start[0]:start[0]+xRange, start[1]:start[1]+yRange].copy().reshape((-1, 3))
    ray_directions_subset = ray_directions[start[0]:start[0]+xRange, start[1]:start[1]+yRange].copy().reshape(-1, 3)
    
    # Flip rays upward
    ray_origins_subset[:, 2] *= -1
    ray_directions_subset[:, 2] *= -1
    
    index_tri_T, index_ray_T, locations_T = mesh.ray.intersects_id(
        ray_origins=ray_origins_subset,
        ray_directions=ray_directions_subset,
        return_locations=True,
        multiple_hits=False
    )
    
    if len(index_ray_T) != 0:
        heightMapT[index_ray_T] = locations_T[:, 2]
        maskT[index_ray_T] = 1
    else:
        heightMapT[:] = mesh.extents[2]
        maskT[:] = 1
    
    heightMapT = heightMapT.reshape((xRange, yRange))
    maskT = maskT.reshape((xRange, yRange))
    
    return heightMapT, maskT


def compute_ems_from_heightmap(heightmap_bin, item_mesh, resolution_heightmap=0.01, resolution_action=0.04, bin_dimension=[0.32, 0.32, 0.30]):
    """
    Compute EMS (Empty Maximal Space) candidate positions from heightmap.

    
    Strategy:
    1. Ray-cast item mesh to get bottom heightmap
    2. For each action grid position, compute placement height: posZ = max(heightmap_bin - heightmap_item_bottom)
    3. Check if item fits: posZ + item_height <= bin_height
    
    Args:
        heightmap_bin: (H, W) - current bin heightmap (fine resolution)
        item_mesh: trimesh.Trimesh - item to place (in canonical orientation)
        resolution_heightmap: heightmap grid resolution (e.g., 0.01m = 1cm)
        resolution_action: action grid resolution (e.g., 0.04m = 4cm)
        bin_dimension: [x, y, z] bin size in meters
    Returns:
        valid_positions: list of [x, y, z] positions in action grid coordinates
        valid_mask: (rangeX_A, rangeY_A) - binary mask of valid positions
    """
    bin_dimension = np.array(bin_dimension)
    step_size = int(resolution_action / resolution_heightmap)
    assert step_size == resolution_action / resolution_heightmap, "Action resolution must be multiple of heightmap resolution"
    
    rangeX_H, rangeY_H = heightmap_bin.shape
    rangeX_A = int(np.ceil(bin_dimension[0] / resolution_action))
    rangeY_A = int(np.ceil(bin_dimension[1] / resolution_action))
    
    # Generate rays for item
    ray_origins, ray_directions = gen_ray_origin_direction(rangeX_H, rangeY_H, resolution_heightmap)
    
    # Get item dimensions
    item_extents = np.round(item_mesh.extents, decimals=6)
    rangeX_item_H = int(np.ceil(item_extents[0] / resolution_heightmap))
    rangeY_item_H = int(np.ceil(item_extents[1] / resolution_heightmap))
    rangeX_item_A = int(np.ceil(item_extents[0] / resolution_action))
    rangeY_item_A = int(np.ceil(item_extents[1] / resolution_action))
    
    # Ray-cast item to get bottom surface
    heightMapT, heightMapB, maskT, maskB = shot_item(
        item_mesh, ray_origins, ray_directions,
        rangeX_item_H, rangeY_item_H
    )
    
    # Check each action grid position
    valid_mask = np.zeros((rangeX_A, rangeY_A))
    posZ_map = np.ones((rangeX_A, rangeY_A)) * 1e3  # Initialize with large value
    
    for X in range(rangeX_A - rangeX_item_A + 1):
        for Y in range(rangeY_A - rangeY_item_A + 1):
            # Map to heightmap coordinates
            coorX = X * step_size
            coorY = Y * step_size
            
            # Compute placement height: maximum of (bin_height - item_bottom) over item footprint
            posZ = np.max(
                (heightmap_bin[coorX:coorX+rangeX_item_H, coorY:coorY+rangeY_item_H] - heightMapB) * maskB
            )
            
            posZ_map[X, Y] = posZ
            
            # Check if item fits vertically
            if np.round(posZ + item_extents[2] - bin_dimension[2], decimals=6) <= 0:
                valid_mask[X, Y] = 1
    
    # Extract valid positions
    valid_positions = []
    valid_indices = np.where(valid_mask == 1)
    for i in range(len(valid_indices[0])):
        x_idx = valid_indices[0][i]
        y_idx = valid_indices[1][i]
        z_height = posZ_map[x_idx, y_idx]
        valid_positions.append([x_idx, y_idx, z_height])
    
    return valid_positions, valid_mask, posZ_map


def compute_posZ_and_mask_from_heightmap(heightmap_bin, item_mesh, resolution_heightmap=0.01, 
                                          resolution_action=0.04, bin_dimension=[0.32, 0.32, 0.30]):
    """
    Compute posZ map and valid mask for candidate generation.
    This is the first step before applying Convex Hull or EMS extraction.
    
    Returns the full posZ grid and validity mask that can be used by either:
    - getConvexHullActions() for sparse candidate extraction
    - Direct grid sampling for dense candidate extraction
    
    Args:
        heightmap_bin: (H, W) - current bin heightmap
        item_mesh: trimesh.Trimesh - item in specific rotation
        resolution_heightmap: heightmap resolution
        resolution_action: action grid resolution
        bin_dimension: [x, y, z] bin size
        
    Returns:
        posZ_map: (rangeX_A, rangeY_A) - placement heights
        valid_mask: (rangeX_A, rangeY_A) - binary validity mask
    """
    bin_dimension = np.array(bin_dimension)
    step_size = int(resolution_action / resolution_heightmap)
    assert step_size == resolution_action / resolution_heightmap
    
    rangeX_H, rangeY_H = heightmap_bin.shape
    rangeX_A = int(np.ceil(bin_dimension[0] / resolution_action))
    rangeY_A = int(np.ceil(bin_dimension[1] / resolution_action))
    
    # Generate rays for item
    ray_origins, ray_directions = gen_ray_origin_direction(rangeX_H, rangeY_H, resolution_heightmap)
    
    # Get item dimensions
    item_extents = np.round(item_mesh.extents, decimals=6)
    rangeX_item_H = int(np.ceil(item_extents[0] / resolution_heightmap))
    rangeY_item_H = int(np.ceil(item_extents[1] / resolution_heightmap))
    rangeX_item_A = int(np.ceil(item_extents[0] / resolution_action))
    rangeY_item_A = int(np.ceil(item_extents[1] / resolution_action))
    
    # Ray-cast item to get bottom surface
    heightMapT, heightMapB, maskT, maskB = shot_item(
        item_mesh, ray_origins, ray_directions,
        rangeX_item_H, rangeY_item_H
    )
    
    # Check each action grid position
    valid_mask = np.zeros((rangeX_A, rangeY_A))
    posZ_map = np.ones((rangeX_A, rangeY_A)) * 1e3
    
    for X in range(rangeX_A):
        for Y in range(rangeY_A):
            # Compute actual position in meters
            x_pos = X * resolution_action
            y_pos = Y * resolution_action
            
            # Check if item would exceed bin bounds using ACTUAL extents
            # Prejudge: translation + extents must be <= bin_dimension
            item_max_x = x_pos + item_extents[0]
            item_max_y = y_pos + item_extents[1]
            
            # Strict bounds check
            if (np.round(item_max_x - bin_dimension[0], decimals=6) > 0 or
                np.round(item_max_y - bin_dimension[1], decimals=6) > 0 or
                x_pos < 0 or y_pos < 0):
                valid_mask[X, Y] = 0
                posZ_map[X, Y] = bin_dimension[2] + 1000  # Invalid height
                continue
            
            coorX = X * step_size
            coorY = Y * step_size
            
            # Check bounds in heightmap coordinates
            heightmap_x_end = min(coorX + rangeX_item_H, rangeX_H)
            heightmap_y_end = min(coorY + rangeY_item_H, rangeY_H)
            heightmap_x_size = heightmap_x_end - coorX
            heightmap_y_size = heightmap_y_end - coorY
            
            # If item doesn't fit in heightmap, mark invalid
            if heightmap_x_size < rangeX_item_H or heightmap_y_size < rangeY_item_H:
                valid_mask[X, Y] = 0
                posZ_map[X, Y] = bin_dimension[2] + 1000
                continue
            
            # Compute placement height from heightmap
            posZ = np.max(
                (heightmap_bin[coorX:heightmap_x_end, coorY:heightmap_y_end] - 
                 heightMapB[:heightmap_x_size, :heightmap_y_size]) * 
                maskB[:heightmap_x_size, :heightmap_y_size]
            )
            
            posZ_map[X, Y] = posZ
            
            # Check if item would exceed bin height
            # CRITICAL: Must ensure posZ + item_extents[2] <= bin_dimension[2]
            if np.round(posZ + item_extents[2] - bin_dimension[2], decimals=6) > 0:
                # Item would exceed bin height - INVALID
                valid_mask[X, Y] = 0
            else:
                # Valid placement
                valid_mask[X, Y] = 1
    
    return posZ_map, valid_mask


def getRotationMatrix(num_downfaces=1, num_z_rotations=8):
    """
    Generate rotation matrices for item orientations.
    
    Args:
        num_downfaces: number of different down-facing orientations (1=only upright, 6=all faces)
        num_z_rotations: number of rotations around Z-axis
    Returns:
        DownFaceList: list of 3x3 rotation matrices for down-face orientations
        ZRotList: list of 3x3 rotation matrices for Z-axis rotations
    """
    import transforms3d
    
    DownFaceList = []
    if num_downfaces == 1:
        # Only upright orientation
        DownFaceList.append(np.eye(3))
    elif num_downfaces == 6:
        # All 6 face orientations
        for axis in [[1,0,0], [0,1,0], [0,0,1]]:
            for angle in [0, np.pi]:
                mat = transforms3d.axangles.axangle2mat(axis, angle)
                DownFaceList.append(mat)
    
    ZRotList = []
    for i in range(num_z_rotations):
        angle = 2 * np.pi * i / num_z_rotations
        mat = transforms3d.axangles.axangle2mat([0, 0, 1], angle)
        ZRotList.append(mat)
    
    return DownFaceList, ZRotList


# ===== Convex Hull Candidate Generation =====

def find_out_contour(contour, hierarchy):
    """
    Find outer contours, filtering out holes.
    Hierarchy format: [Next, Previous, First_Child, Parent]
    """
    validIndexs = []
    inValidIndexs = []
    levelCounter = 0
    thisLevel = np.where(hierarchy[:, -1] == -1)[0]
    validIndexs.extend(thisLevel)
    
    while len(validIndexs) + len(inValidIndexs) != len(hierarchy):
        next_level = []
        for i in thisLevel:
            child = hierarchy[i, 2]
            if child != -1:
                next_level.append(child)
                pointer = child
                while hierarchy[pointer][0] != -1:
                    next_level.append(hierarchy[pointer][0])
                    pointer = hierarchy[pointer][0]

                pointer = child
                while hierarchy[pointer][1] != -1:
                    next_level.append(hierarchy[pointer][1])
                    pointer = hierarchy[pointer][1]

        if levelCounter % 2 != 0:
            validIndexs.extend(next_level)
        else:
            inValidIndexs.extend(next_level)
        levelCounter += 1
        thisLevel = next_level

    newContour = [contour[i] for i in validIndexs]
    return newContour, validIndexs


def find_convex_vetex(approx):
    """
    Find convex vertices in a polygon using cross product.
    Returns indices of vertices that form convex corners.
    """
    length = len(approx)
    if length <= 3:
        return np.arange(length)
    else:
        vertex = np.array((approx))[:, 0, :]  # B

        last_vertex = np.ones_like(vertex)  # A
        last_vertex[0] = vertex[length-1]
        last_vertex[1:length] = vertex[0:length-1]

        next_vertex = np.ones_like(vertex)  # C
        next_vertex[0:length-1] = vertex[1:length]
        next_vertex[length - 1] = vertex[0]

        AB = vertex - last_vertex
        AC = next_vertex - last_vertex
        cross = np.cross(AB, AC)

        return np.where(cross < 0)[0]


def convexHulls(posZMap, mask, heightResolution=0.01):
    """
    Extract convex hull vertices from a heightmap layer.
    
    Args:
        posZMap: (H, W) array of Z positions
        mask: (H, W) binary array of valid positions
        heightResolution: discretization resolution for height layers
        
    Returns:
        allCandidates: (N, 2) array of [x_idx, y_idx] positions
        V: (N,) array of validity flags
    """
    mapInt = (posZMap // heightResolution).astype(np.int32)
    mapInt[mask == 0] = -1
    uniqueHeight = np.unique(mapInt)
    allCandidates = []

    for h in uniqueHeight:
        if h == -1:
            continue
        check = np.where(mapInt == h, 255, 0).astype(np.uint8)
        contours, hierarchy = cv2.findContours(
            image=check, mode=cv2.RETR_TREE, method=cv2.CHAIN_APPROX_SIMPLE
        )
        newContour, outIdx = find_out_contour(contours, hierarchy[0])

        for i in range(len(newContour)):
            defects = None
            approx = cv2.approxPolyDP(newContour[i], 1, True)
            convexIndex = find_convex_vetex(approx)
            candidate = approx[convexIndex].reshape((-1, 2))
            allCandidates.append(candidate)
            if defects is not None:
                allCandidates.append(defects.reshape(-1, 2))

    V = None
    if len(allCandidates) != 0:
        allCandidates = np.concatenate(allCandidates, axis=0)
        allCandidates = np.unique(allCandidates, axis=0)
        V = mask[(allCandidates[:, 1], allCandidates[:, 0])]
    
    return allCandidates, V


def getConvexHullActions(posZValid, mask, heightResolution=0.01):
    """
    Generate candidate placements using convex hull extraction.
    
    Args:
        posZValid: (num_rotations, H, W) array of valid Z positions
        mask: (num_rotations, H, W) binary array of valid placements
        heightResolution: discretization resolution for height layers
        
    Returns:
        candidates: (N, 5) array of [rotation, x, y, height, valid]
        None if no candidates found
    """
    allCandidates = []
    for rotIdx in range(len(posZValid)):
        allHulls, V = convexHulls(posZValid[rotIdx], mask[rotIdx], heightResolution)
        if allHulls is not None and len(allHulls) != 0:
            H = posZValid[rotIdx][allHulls[:, 1], allHulls[:, 0]]
            ROT = np.ones((len(allHulls))) * rotIdx
            candidates = np.concatenate([
                ROT.reshape(-1, 1),
                allHulls[:, 1].reshape(-1, 1),  # x
                allHulls[:, 0].reshape(-1, 1),  # y
                H.reshape(-1, 1),
                V.reshape(-1, 1)
            ], axis=1)
            allCandidates.append(candidates)
    
    if len(allCandidates) != 0:
        allCandidates = np.concatenate(allCandidates, axis=0)
        return allCandidates
    else:
        return None


if __name__ == "__main__":
    print("Testing irregular packing utilities...")
    
    # Test ray generation
    ray_origins, ray_directions = gen_ray_origin_direction(32, 32, 0.01)
    print(f"Ray origins shape: {ray_origins.shape}")  # (32, 32, 3)
    print(f"Ray directions shape: {ray_directions.shape}")  # (32, 32, 3)
    
    # Test rotation matrices
    down_faces, z_rots = getRotationMatrix(num_downfaces=1, num_z_rotations=4)
    print(f"Down faces: {len(down_faces)}, Z rotations: {len(z_rots)}")
    
    print("\nAll tests passed!")

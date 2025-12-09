import numpy as np

def get_rotation_matrix(rx, ry, rz):
    """
    Converts Euler angles (degrees) to Rotation Matrix (ZYX Order).
    """
    rx, ry, rz = np.radians(rx), np.radians(ry), np.radians(rz)
    
    # Rotation matrices around X, Y, and Z axes
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    
    # Combined Rotation Matrix (R = Rz * Ry * Rx)
    return Rz @ Ry @ Rx

def calculate_strut_lengths(rx, ry, rz, tx, ty, tz, COR, base_points, p_local_centered, initial_height):
    """
    Calculates the lengths of the 6 struts and also returns the final position of the mobile points.
    """
    # Initial center of the mobile ring (before any perturbation/correction)
    center_mobile_initial = np.array([0, 0, initial_height]) 
    
    # Apply Transformation
    R = get_rotation_matrix(rx, ry, rz)
    T_total = np.array([tx, ty, tz])

    strut_lengths = []
    final_mobile_points = []

    for i in range(6):
        # Initial position of anchor point i in the global system
        p_initial_global = p_local_centered[i] + center_mobile_initial

        # 1. Rotate around the COR: R * (p_initial - COR) + COR
        p_rotated_around_cor = (R @ (p_initial_global - COR)) + COR
        
        # 2. Apply the total Translation
        p_final_global = p_rotated_around_cor + T_total

        final_mobile_points.append(p_final_global)

        # Calculate strut length (Euclidean Distance)
        dist = np.linalg.norm(p_final_global - base_points[i])
        strut_lengths.append(dist)
        
    return np.array(strut_lengths), np.array(final_mobile_points)

def get_cylinder_mesh(p1, p2, r, color='cyan'):
    """
    Generates coordinates for visualizing a bone/cylinder between two points p1 and p2.
    Returns dictionaries ready for Plotly (x, y, z, i, j, k).
    Note: Visual simplification using thick lines for animation performance, 
    or full meshes if high fidelity is required. 
    Here we use a visual approximation with very thick Scatter3D 'lines' for the demo.
    """
    return {
        'x': [p1[0], p2[0]],
        'y': [p1[1], p2[1]],
        'z': [p1[2], p2[2]],
        'line': dict(color=color, width=15)
    }

def get_bone_transform(rx, ry, rz, tx, ty, tz, COR, bone_origin, bone_end):
    """
    Calculates the transformed position of a bone (distal segment).
    """
    R = get_rotation_matrix(rx, ry, rz)
    T_total = np.array([tx, ty, tz])
    
    def transform_point(p):
        # Rotation and Translation around COR
        return (R @ (p - COR)) + COR + T_total
        
    p1_new = transform_point(bone_origin)
    p2_new = transform_point(bone_end)
    
    return p1_new, p2_new
import numpy as np
# Variables
dt = 0.01
timesteps = 100
theta = 0.5
num_bodies = 100
G = 1


# Initial position
positions = np.random.rand(num_bodies,2) * 100
velocities = np.random.rand(num_bodies,2) * 100
accelerations = np.zeros((num_bodies,2))
masses = np.ones(num_bodies)
ax = np.zeros(num_bodies)
ay = np.zeros(num_bodies)


# Tree indices for legibility
MASS_IDX = 0
COM_X_IDX = 1
COM_Y_IDX = 2
CHILD_0_IDX = 3  # NW
CHILD_1_IDX = 4  # NE
CHILD_2_IDX = 5  # SW
CHILD_3_IDX = 6  # SE


def create_quadtree(positions,masses):
    '''
    Creates a flat tree, a matrix where every row is a node that contains íts
    mass, center of mass and pointers to its children
    '''
    
    
    
    # Initialize tree with pessimistic node count estimate
    # For random bodies, tree size ~1.7N (should figure out why)
    # -1 in child index when child does not exist
    
    max_nodes = num_bodies * 3
    tree = np.zeros((max_nodes, 7))
    tree[:, CHILD_0_IDX:] = -1
    
    node_counter = 1  # root node is index 0
    
    
    # Manual stack to reduce python overhead
    # Stack consists of: (node_index, particle_indices, center_x, center_y, size, current depth)
    root_bodies = np.arange(num_bodies)
    root_cx = min_x + size / 2
    root_cy = min_y + size / 2
    
    stack = [(0, root_bodies, root_cx, root_cy, size, 0)]
    
    while stack:
        #pop off part of the stack to work with this loop
        node_idx, b_indices, cx, cy, s, depth = stack.pop()
        if len(b_indices) == 0:
            continue
        
        # Total mass and center of mass for this node
        node_masses = masses[b_indices]
        total_mass = np.sum(node_masses)
        if total_mass > 0:
            com_x = np.sum(positions[b_indices, 0] * node_masses) / total_mass
            com_y = np.sum(positions[b_indices, 1] * node_masses) / total_mass
        else:
            com_x, com_y = cx, cy
        
        tree[node_idx, MASS_IDX] = total_mass
        tree[node_idx, COM_X_IDX] = com_x
        tree[node_idx, COM_Y_IDX] = com_y
    
        # Stop condition
        if len(b_indices) <= 1:
            continue
        
        
        # Assign bodies to subdivided quadrants
        b_pos = positions[b_indices]
        
        # Boolean masks (Fast NumPy vectorization)
        west = b_pos[:, 0] < cx
        north = b_pos[:, 1] < cy
        masks = [
            west & north,   # 0: NW
            ~west & north,  # 1: NE
            west & ~north,  # 2: SW
            ~west & ~north  # 3: SE
        ]
        
        #Sub quadrant size and positions
        sub_size = s / 2
        offsets = [
            (-sub_size/2, -sub_size/2), # NW
            (sub_size/2, -sub_size/2),  # NE
            (-sub_size/2, sub_size/2),  # SW
            (sub_size/2, sub_size/2)    # SE
        ]
        
        #Enumerate over child nodes and bodies
        for i, mask in enumerate(masks):
            sub_b_indices = b_indices[mask]
            
            if len(sub_b_indices) > 0:
                child_idx = node_counter
                node_counter += 1
                
                # Put child node index pointer in parent node
                tree[node_idx, CHILD_0_IDX + i] = child_idx
                
                # calculate new node center
                sub_cx = cx + offsets[i][0]
                sub_cy = cy + offsets[i][1]
                
                # Push to stack
                stack.append((child_idx, sub_b_indices, sub_cx, sub_cy, sub_size, depth + 1))
            
            
            
            
    return tree[:node_counter]

def get_accelerations(tree, positions, masses, size, theta, G = 1.0, softening=1e-9):
    num_bodies = len(positions)
    accel = np.zeros((num_bodies, 2))
    
    for body in range(num_bodies):
        body_pos = positions[body]
        stack = [(0, 1)]  # Start with root node (index 0, depth 1)
        
        while stack:
            node_idx, depth = stack.pop()
            node = tree[node_idx]
            
            # Get the node center of mass
            node_com = node[COM_X_IDX:COM_Y_IDX+1]
            
            # Calculate distance between bodies
            disp = node_com - body_pos
            dist = np.linalg.norm(disp)
            
            # eliminate self acceleration
            # This doesn't always work if theta > 1/sqrt(2). If theta > 1/sqrt(2) becomes necessary, fix this
            if dist < 1e-10:
                continue
                
            # Multipole acceptance criterion
            if (size / 2**depth) / dist < theta:
                # Calculate acceleration
                inv_dist3 = 1.0 / (dist**2 + softening**2)**1.5
                accel[body] += G * node[MASS_IDX] * disp * inv_dist3
                
            else:
                # Add children to stack
                for child_col in [CHILD_0_IDX, CHILD_1_IDX, CHILD_2_IDX, CHILD_3_IDX]:
                    child_idx = int(node[child_col])
                    if child_idx != -1:  # Only push if child exists
                        stack.append((child_idx, depth + 1))
                        
    return accel




if __name__ == "__main__":
    #Calculation loop    
    for i in range(timesteps):
        
        #Find plane bounds
        min_x, min_y = np.min(positions, axis=0)
        max_x, max_y = np.max(positions, axis=0)
        size = max(max_x - min_x, max_y - min_y)
        
        #Update quadtree and accelerations
        tree = create_quadtree(positions, masses)
        accelerations = get_accelerations(tree, positions, masses, size, theta, G)
        
        #Forward euler integration
        velocities += accelerations * dt
        positions += velocities * dt




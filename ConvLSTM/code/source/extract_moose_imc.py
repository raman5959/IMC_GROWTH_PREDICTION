import netCDF4
import numpy as np
import os
import glob

def project_elem_to_node_multiblock(nc, varname, num_nodes, nblk):
    """
    Projects a block-constant elemental variable to nodal values,
    correctly covering ALL element blocks (not just block 1).
    Essential for variables like grain_angle where each block
    (Cu/Sn/IMC) genuinely has a different constant value.
    """
    elem_names = ["".join(c.decode() for c in row if c).strip()
                  for row in nc.variables['name_elem_var'][:]]
    if varname not in elem_names:
        raise KeyError(f"{varname} not found in name_elem_var: {elem_names}")
    var_idx = elem_names.index(varname) + 1

    # figure out how many timesteps we have from any known nodal var
    nodal_key_probe = next((k for k in nc.variables.keys()
                            if k.startswith('vals_nod_var1')), None)
    time_steps = nc.variables[nodal_key_probe].shape[0]

    nodal_data = np.zeros((time_steps, num_nodes))
    counts = np.zeros(num_nodes)

    for b in range(1, nblk + 1):
        ckey = f'connect{b}'
        if ckey not in nc.variables:
            continue
        conn_b = nc.variables[ckey][:].astype(np.int64) - 1  # 0-based, this block's elements only

        key = f'vals_elem_var{var_idx}eb{b}'
        if key not in nc.variables:
            continue
        elem_vals_b = nc.variables[key][:].filled(0.0) if hasattr(nc.variables[key][:], 'filled') \
            else np.asarray(nc.variables[key][:])

        for i in range(conn_b.shape[0]):
            for node in conn_b[i]:
                if node < num_nodes:
                    nodal_data[:, node] += elem_vals_b[:, i]
                    counts[node] += 1

    counts[counts == 0] = 1
    return nodal_data / counts[np.newaxis, :]
    
    
def project_elem_to_node(elem_data, conn, num_nodes):
    # Ensure input is standard numpy array, not masked
    elem_data = np.asarray(elem_data)
    time_steps = elem_data.shape[0]
    nodal_data = np.zeros((time_steps, num_nodes))
    counts = np.zeros(num_nodes)
    
    for i in range(conn.shape[0]):
        nodes = conn[i]
        for node in nodes:
            if node < num_nodes:
                nodal_data[:, node] += elem_data[:, i]
                counts[node] += 1
                
    counts[counts == 0] = 1 
    return nodal_data / counts[np.newaxis, :]

def extract_moose_to_npy(input_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    e_files = glob.glob(os.path.join(input_dir, "*.e"))
    
    for file in e_files:
        output_path = os.path.join(output_dir, os.path.basename(file).replace(".e", ".npy"))
        if os.path.exists(output_path): 
            continue
            
        print(f"PROCESSING: {file}")
        try:
            nc = netCDF4.Dataset(file, "r")
            
            # Connectivity & Mesh Setup
            conn = nc.variables['connect1'][:].filled(0) - 1
            num_nodes = nc.variables['coordx'].shape[0]
            cx = nc.variables['coordx'][:].filled(0.0).reshape(1, -1)
            cy = nc.variables['coordy'][:].filled(0.0).reshape(1, -1)
            nodal_channels = []
            
            # 1. Nodal channels
            nodal_names = ["".join(c.decode() for c in row if c).strip() for row in nc.variables['name_nod_var'][:]]
            
            for var in ['c']:
                if var in nodal_names:
                    idx = nodal_names.index(var) + 1
                    key = f'vals_nod_var{idx}eb1'
                    if key not in nc.variables: 
                        key = f'vals_nod_var{idx}'
                    nodal_channels.append(nc.variables[key][:].filled(0.0))
                    

            # 2. Elemental
            elem_names = ["".join(c.decode() for c in row if c).strip() for row in nc.variables['name_elem_var'][:]]
            for var in ['grain_angle']:
                if var in elem_names:
                    idx = elem_names.index(var) + 1
                    key = f'vals_elem_var{idx}eb1'
                    if key not in nc.variables:
                        key = f'vals_elem_var{idx}'
                    raw_data = nc.variables[key][:].filled(0.0)
                    nblk = nc.dimensions['num_el_blk'].size
                    var_nodal = project_elem_to_node_multiblock(nc, var, num_nodes, nblk)
                    nodal_channels.append(var_nodal)
        
            time_steps = nodal_channels[0].shape[0]
            nodal_channels = [np.tile(cx, (time_steps, 1)), np.tile(cy, (time_steps, 1))] + nodal_channels

            # 4. Stack
            data_stack = np.stack(nodal_channels, axis=-1)
            if data_stack.shape[0] > 1:
                data_stack = data_stack[1:]

            np.save(output_path, data_stack)
                    
            nc.close()
            print(f"SUCCESS: {os.path.basename(output_path)} shape {data_stack.shape}")
            
        except Exception as e:
            print(f"FAILED {file}: {e}")

if __name__ == "__main__":
    extract_moose_to_npy("/scratch/gilbreth/raman59/trainingData/slowerTraining/exodus", "/scratch/gilbreth/raman59/trainingData/slowerTraining/trainDS")

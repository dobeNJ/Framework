import h5py
import os

def print_h5_structure_fixed(name, obj, indent=""):
    """
    Fixed recursive function to print the structure of an HDF5 group or dataset,
    using an explicit indentation string.
    """
    if isinstance(obj, h5py.Group):
        # Print Group name and its attributes
        print(f"{indent}📁 {name} (Group)")
        
        # Print Group Attributes
        for attr_name, attr_value in obj.attrs.items():
            value_str = str(attr_value)
            # Truncate long attribute values for clean printing
            if len(value_str) > 50:
                 value_str = value_str[:47] + "..."
            print(f"{indent}   - Attribute: {attr_name}: {value_str}")
        
        # Recursively visit children with increased indentation
        obj.visititems(lambda n, o: print_h5_structure_fixed(n, o, indent + "  "))
            
    elif isinstance(obj, h5py.Dataset):
        # Print Dataset name, shape, and dtype
        print(f"{indent}📄 {name} (Dataset): Shape {obj.shape}, Dtype {obj.dtype}")

def analyze_h5_file_fixed(file_path):
    """
    Opens an HDF5 file and calls the recursive function to print its structure.
    """
    if not os.path.exists(file_path):
        print(f"❌ Error: File not found at path: {file_path}")
        return

    print(f"## 📋 HDF5 File Structure: {os.path.basename(file_path)}")
    print("---")
    
    try:
        with h5py.File(file_path, "r") as f:
            # Print root-level attributes
            print("📦 Root Attributes:")
            for attr_name, attr_value in f.attrs.items():
                value_str = str(attr_value)
                if len(value_str) > 50:
                    value_str = value_str[:47] + "..."
                print(f"   - {attr_name}: {value_str}")
            
            print("\n🌲 Groups and Datasets:")
            # Traverse the file structure starting from the root
            # Call the fixed function for items directly under the root group
            for name, obj in f.items():
                print_h5_structure_fixed(name, obj, indent="  ")


    except Exception as e:
        print(f"❌ Error analyzing HDF5 file: {e}")

# ====================================================================
# --- USAGE EXAMPLE ---
# ====================================================================
# 💡 IMPORTANT: Replace this path with the actual path to one of your HDF5 files 
H5_FILE_PATH = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/all_events_128_1pxperframe_training_format/events_circle_updown_leftright_training.h5"

# Run the fixed analysis function
analyze_h5_file_fixed(H5_FILE_PATH)
#===========================================================

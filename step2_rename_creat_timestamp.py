#%%
import os
import shutil
#%%
# ===== CONFIG =====
# 💡 IMPORTANT: Update this path to the actual directory 
# containing your shape sequence folders (e.g., shape_sequences_128_bouncing).
output_root = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/data_4pxperframe_bar_8directions_static10" 
# If your folder is on an external drive, use the full path, 
# e.g., output_root = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/shape_sequences_128_bouncing"
        
root_dir = output_root          # Main folder containing your shape sequence directories
output_dir = "all_timestamps_bar_4pxperframe_8directions_static10"   # The new folder where all timestamps will be collected
timestamp_filename = "timestamps.txt"     # Original name inside each sequence folder
# ===================

print(f"Searching for timestamp files in: **{root_dir}**")

# Create the output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# List subdirectories and process
for subdir in sorted(os.listdir(root_dir)):
    subpath = os.path.join(root_dir, subdir)
    
    # Check if it is a directory
    if not os.path.isdir(subpath):
        continue  # Skip non-folders

    old_ts_path = os.path.join(subpath, timestamp_filename)
    
    # Check if the timestamp file exists
    if not os.path.exists(old_ts_path):
        print(f"⚠️ No **{timestamp_filename}** found in **{subdir}**")
        continue

    # Create new name: e.g., timestamps_square_updown_leftright.txt
    new_ts_name = f"timestamps_{subdir}.txt"
    new_ts_path = os.path.join(output_dir, new_ts_name)

    try:
        # Move and rename the file
        shutil.move(old_ts_path, new_ts_path)
        print(f"✅ Moved: {subdir}/{timestamp_filename} → **{output_dir}/{new_ts_name}**")
    except Exception as e:
        print(f"❌ Error moving {old_ts_path}: {e}")

print("\n🎉 Done! All timestamps moved to:", output_dir)
# %%
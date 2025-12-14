import os

# ===== CONFIG =====
# 💡 Change this to the root directory where the v2e output was saved for the bouncing sequences.
root_dir = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/data_4pxperframe_bar_8directions_noise2"
# If you used the absolute path from the Bash script:
# root_dir = "/media/doha/Extreme SSD/Doha/Phd/Project/v2e/v2e_output_128_bouncing"

target_name_prefix = "events_"  # new filename prefix
ext = ".h5"

# ===================

print(f"Starting rename process in: **{root_dir}**")

for subdir, dirs, files in os.walk(root_dir):
    for f in files:
        # We are only looking for the default v2e output file
        if f == "events.h5":
            # Get the name of the subdirectory (e.g., square_updown_leftright)
            folder_name = os.path.basename(subdir.rstrip("/"))
            
            old_path = os.path.join(subdir, f)
            # Create the new filename (e.g., events_square_updown_leftright.h5)
            new_name = f"{target_name_prefix}{folder_name}{ext}"
            new_path = os.path.join(subdir, new_name)

            # Rename safely
            try:
                os.rename(old_path, new_path)
                print(f"✅ Renamed: {folder_name}/{f} → {folder_name}/{new_name}")
            except Exception as e:
                print(f"❌ Failed to rename {old_path}: {e}")

print("\n🎉 Done renaming all event files.")
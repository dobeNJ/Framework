# %%

import h5py
import numpy as np
import matplotlib.pyplot as plt
# NOTE: The imports below (YAMLParser, H5Loader, torch, random, numpy) 
# are not strictly necessary for file copying but are kept in case they 
# are used in other parts of your project or notebook environment.

import torch
import random
import numpy as np
import os
import glob
import shutil

# ===== CONFIGURATION UPDATE =====
# 1. Source Root: Directory containing the V2E output folders for the bouncing sequences.
ROOT_OUT_V2E = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/v2e_output_4pxperframe_bar_8directions_noise2"

# 2. Main Project Root (Kept consistent)
ROOT_OUT = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data"
    
# 3. Aggregation Folder: New name for the destination folder.
# This folder will be created inside ROOT_OUT/training_files/
AGG_DIR = os.path.join(ROOT_OUT, "all_events_128_4pxperframe_bar_8directions_noise2")
# ================================

os.makedirs(AGG_DIR, exist_ok=True)

print(f"Source folder: **{ROOT_OUT_V2E}**")
print(f"Destination folder: **{AGG_DIR}**")

for folder_name in sorted(os.listdir(ROOT_OUT_V2E)):
    seq_dir = os.path.join(ROOT_OUT_V2E, folder_name)
    if not os.path.isdir(seq_dir):
        continue

    # 1. Preferred Source File: Use the renamed filename convention: events_{folder_name}.h5
    src = os.path.join(seq_dir, f"events_{folder_name}.h5")
    
    # 2. Fallback: If the renamed file is missing, look for any .h5 file (e.g., the original events.h5)
    if not os.path.exists(src):
        candidates = glob.glob(os.path.join(seq_dir, "*.h5"))
        if not candidates:
            print(f"⚠️ Warning: No .h5 file found in {folder_name}. Skipping.")
            continue
        # If multiple candidates, it picks the first one found.
        src = candidates[0]

    # Destination path in the aggregated folder
    dest = os.path.join(AGG_DIR, os.path.basename(src))
    
    # Handle filename collision (if a file with the same name already exists in AGG_DIR)
    base, ext = os.path.splitext(dest)
    i = 1
    while os.path.exists(dest):
        dest = f"{base}_{i}{ext}"
        i += 1

    # Copy the file
    try:
        # copy2 copies metadata (like timestamps) along with the file
        shutil.copy2(src, dest)
        print(f"Copied {os.path.basename(seq_dir)}/{os.path.basename(src)} -> {os.path.basename(dest)}")
    except Exception as e:
        print(f"❌ Error copying {src}: {e}")

print(f"\n🎉 All event files copied to: **{AGG_DIR}**")
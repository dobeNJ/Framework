# %%
import os
import numpy as np
import h5py
import matplotlib.pyplot as plt

from PIL import Image # Needed to load PNG images
import glob

# NOTE: Removed unnecessary imports that are not used in the file processing loop
# from configs.parser import YAMLParser
# from dataloader.h5 import H5Loader
# import torch
# import random
#%%
###############################################################
#### MAIN LOOP OVER ALL FILES IN A FOLDER ############################
###############################################################
#%% ---------- paths ----------

IN_ROOT = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/all_events_128_4pxperframe_bar_8directions_noise2"
OUT_ROOT = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/all_events_128_4pxperframe_bar_8directions_noise2_training_format"
IMG_ROOT = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/data_4pxperframe_bar_8directions"

os.makedirs(OUT_ROOT, exist_ok=True)

# Target number of events per file (None = keep all)
N_TARGET = None  # e.g. 100_000 if you want to subsample

#%% ---------- loop over all .h5 files ----------
h5_files = sorted([f for f in os.listdir(IN_ROOT) if f.endswith(".h5")])

print("Found .h5 files in IN_ROOT:")
for f in h5_files:
    print("  -", f)

for fname in h5_files:
    in_path = os.path.join(IN_ROOT, fname)
    base = os.path.splitext(fname)[0]
    if base.startswith("events_"):
        seq_name = base[len("events_"):] 
    else    :
        # Fallback if naming convention is different
        seq_name = base
    print("\n======================================")
    print(f"Processing sequence: **{seq_name}**")
    print("Input file:", in_path)

    # ---------- load events from v2e file ----------
    with h5py.File(in_path, "r") as f:
        # here we assume a dataset "events" with shape [N, 4] = [t, x, y, p]
        obj = f["events"]
        arr = np.asarray(obj)

        if arr.shape[-1] != 4:
            raise RuntimeError(
                f"'events' dataset in {in_path} does not have last dim = 4; "
                f"got shape {arr.shape}"
            )

        ts = arr[:, 0]
        xs = arr[:, 1]
        ys = arr[:, 2]
        ps = arr[:, 3]

        # Normalize dtypes & polarity
        ts = ts.astype(np.float64)
        xs = xs.astype(np.int16)
        ys = ys.astype(np.int16)
        ps = (ps.astype(np.int8) > 0).astype(np.bool_)

    # ---------- optional subsampling ----------
    n_keep = N_TARGET
    if n_keep is not None and n_keep < ts.shape[0]:
        ts = ts[:n_keep]
        xs = xs[:n_keep]
        ys = ys[:n_keep]
        ps = ps[:n_keep]
        print(f"  Keeping first {n_keep} events out of {arr.shape[0]}")
    else:
        print(f"  Keeping all {ts.shape[0]} events")

    # ---------- normalize timestamps: start at 0, convert to seconds ----------
    if ts.size > 0:
        raw_min = float(ts.min())
        raw_max = float(ts.max())
    else:
        raw_min = 0.0
        raw_max = 0.0

    ts = ts - raw_min
    rng = raw_max - raw_min

    if rng > 1e12:
        scale = 1e-9   # nanoseconds -> seconds
    elif rng > 1e9:
        scale = 1e-9   # very large values, treat as ns
    elif rng > 1e6:
        scale = 1e-6   # microseconds -> seconds
    elif rng > 1e3:
        scale = 1e-3   # milliseconds -> seconds
    else:
        scale = 1.0    # already in seconds

    ts = ts.astype(np.float64) * scale

    num_events = int(ts.shape[0])
    num_pos = int(ps.sum())
    num_neg = int(num_events - num_pos)

    if num_events > 0:
        t0 = float(ts.min())
        tk = float(ts.max())
    else:
        t0 = 0.0
        tk = 0.0
    duration = tk - t0

    # infer sensor resolution from coords
    if num_events > 0:
        # Note: Assuming coordinates are 0-indexed, max + 1 gives resolution
        H = int(ys.max()) + 1
        W = int(xs.max()) + 1
    else:
        H, W = 128, 128

    sensor_resolution = np.array([H, W], dtype=np.int32)

    # --- 2. LOAD IMAGES ---
    img_dir = os.path.join(IMG_ROOT, seq_name)
    if not os.path.isdir(img_dir):
        print(f"❌ Error: Image folder not found at {img_dir}. Skipping images.")
        images = np.array([], dtype=np.uint8).reshape(0, H, W)
        img_ts = np.array([], dtype=np.float64)
    else:
        # Find all PNG files, sort them numerically by filename (0000, 0001, ...)
        img_files = sorted(glob.glob(os.path.join(img_dir, "*.png")))

        # Load images and stack them
        image_list = []
        for img_path in img_files:
            # Load as grayscale (L mode)
            img = Image.open(img_path).convert('L')
            image_list.append(np.array(img, dtype=np.uint8)) 

        if image_list:
            images = np.stack(image_list, axis=0)
            # Create dummy image timestamps based on frame index / FPS (30 FPS)
            # This is an approximation as v2e uses linear interpolation between frames.
            img_ts = np.arange(images.shape[0]) / 30.0 
            # Normalize image timestamps relative to the event stream's t0
            img_ts = img_ts - raw_min * scale
            
            # The images were saved with a white background (255) and dark shapes. 
            # DVS simulation generally works better with background intensity near 127/128.
            # To preserve the original visual structure for training:
            pass # Keep as is, or you could normalize/scale intensity if your training required it.
        else:
            images = np.array([], dtype=np.uint8).reshape(0, H, W)
            img_ts = np.array([], dtype=np.float64)


    num_imgs = images.shape[0]
    print(f"  Loaded {num_imgs} image frames.")

    # ---------- write output h5 in training format ----------
    out_h5 = os.path.join(OUT_ROOT, f"{base}_training.h5")
    if os.path.exists(out_h5):
        os.remove(out_h5)

    f_out = h5py.File(out_h5, "w")

    # --- Attributes ---
    f_out.attrs["duration"] = duration
    f_out.attrs["num_events"] = np.int64(num_events)
    f_out.attrs["num_imgs"] = np.int64(num_imgs)
    f_out.attrs["num_neg"] = np.int64(num_neg)
    f_out.attrs["num_pos"] = np.int64(num_pos)
    f_out.attrs["sensor_resolution"] = sensor_resolution
    f_out.attrs["t0"] = t0
    f_out.attrs["tk"] = tk

    # /events group
    g_events = f_out.create_group("events")
    g_events.create_dataset(
        "ts",
        data=ts,
        dtype=np.float64,
        compression="gzip",
        compression_opts=4,
        shuffle=True,
        fletcher32=True,
    )
    g_events.create_dataset(
        "xs",
        data=xs,
        dtype=np.int16,
        compression="gzip",
        compression_opts=4,
        shuffle=True,
        fletcher32=True,
    )
    g_events.create_dataset(
        "ys",
        data=ys,
        dtype=np.int16,
        compression="gzip",
        compression_opts=4,
        shuffle=True,
        fletcher32=True,
    )
    g_events.create_dataset(
        "ps",
        data=ps,
        dtype=np.bool_,
        compression="gzip",
        compression_opts=4,
        shuffle=True,
        fletcher32=True,
    )

    # --- /images group (NEW) ---
    g_images = f_out.create_group("images")
    g_images.attrs["num_images"] = np.int64(num_imgs)
    if num_imgs > 0:
        g_images.create_dataset("timestamps", 
                                data=img_ts, 
                                dtype=np.float64, 
                                compression="gzip", compression_opts=4, shuffle=True, fletcher32=True)
        g_images.create_dataset("frames", 
                                data=images, 
                                dtype=np.uint8, 
                                compression="gzip", compression_opts=4, shuffle=True, fletcher32=True)

    f_out.close()

    print(f"  ✅ Wrote: {out_h5}")
    print(f"    events kept: {num_events} (requested {N_TARGET})")
    print(f"    t0..tk: {t0} → {tk} | duration: {duration:.4f} s")
    print(f"    sensor_resolution (H,W): ({H}, {W})")

print("\n🎉 All files converted and saved in:", OUT_ROOT)
# %%
#%%

import h5py
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

def plot_3d_events_from_h5(file_path, max_events_to_plot=1000):
    """
    Reads event data (t, x, y, p) from an HDF5 file and generates a 3D scatter plot,
    plotting only the first N events.

    Args:
        file_path (str): The absolute path to the input HDF5 event file.
        max_events_to_plot (int): The maximum number of initial events to include in the plot.
    """
    if not os.path.exists(file_path):
        print(f"❌ Error: File not found at path: {file_path}")
        return

    print(f"Loading events from: {file_path}")

    try:
        # Load events from the HDF5 file
        with h5py.File(file_path, "r") as f:
            ts = f["events/ts"][:]
            xs = f["events/xs"][:]
            ys = f["events/ys"][:]
            ps = f["events/ps"][:] 

            H, W = f.attrs.get("sensor_resolution", (128, 128))
            duration = f.attrs.get("duration", ts.max() if ts.size > 0 else 0)

    except Exception as e:
        print(f"❌ Error reading HDF5 file: {e}")
        return

    total_events = ts.size
    if total_events == 0:
        print("⚠️ No events found in the file.")
        return

    # --- 💡 KEY MODIFICATION: Limit the event data ---
    num_to_plot = min(total_events, max_events_to_plot)
    
    ts = ts[:num_to_plot]
    xs = xs[:num_to_plot]
    ys = ys[:num_to_plot]
    ps = ps[:num_to_plot]

    print(f"Total events loaded: {total_events}")
    print(f"**Plotting the first {num_to_plot} events.**")

    # --- Separation and Plotting ---

    # Separate events by polarity
    pos_mask = ps == True
    neg_mask = ps == False

    # Extract data for Positive Events (Red)
    t_pos = ts[pos_mask]
    x_pos = xs[pos_mask]
    y_pos = ys[pos_mask]

    # Extract data for Negative Events (Blue)
    t_neg = ts[neg_mask]
    x_neg = xs[neg_mask]
    y_neg = ys[neg_mask]

    # --- Plotting ---
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Scatter plot Positive events (Red)
    ax.scatter(x_pos, y_pos, t_pos, 
               c='red', marker='.', s=1, 
               alpha=0.8, label='Positive (ON)') # Increased alpha for better visibility of fewer points

    # Scatter plot Negative events (Blue)
    ax.scatter(x_neg, y_neg, t_neg, 
               c='blue', marker='.', s=1, 
               alpha=0.8, label='Negative (OFF)')

    # Set labels and title
    ax.set_xlabel('X Coordinate (pixels)')
    ax.set_ylabel('Y Coordinate (pixels)')
    ax.set_zlabel('Time (seconds)')
    ax.set_title(f'3D Event Volume (First {num_to_plot} Events)', fontsize=16)

    # Set limits (Z-limit now reflects the duration of the *plotted* subset)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_zlim(0, ts.max() if ts.size > 0 else 0.01)

    # Add legend
    ax.legend(loc='lower left')

    plt.show()
# ====================================================================
# --- USAGE EXAMPLE ---
# ====================================================================
# 💡 IMPORTANT: Replace this path with the actual path to one of your HDF5 files 
# in the 'training_format' folder, e.g., 'events_square_updown_leftright_training.h5'

# H5_FILE_PATH = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/all_events_128_1pxperframe_training_format/events_circle_updown_leftright_training.h5"
# H5_FILE_PATH =  "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/all_events_128_1pxperframe_bar_training_format/events_bar_updown_leftright_training.h5"
# H5_FILE_PATH = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/all_events_128_4pxperframe_bar_training_format/events_bar_updown_leftright_training.h5"
# H5_FILE_PATH = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/all_events_128_4pxperframe_bar_8directions_faster60fps_training_format/events_bar_8directions_training.h5"
# H5_FILE_PATH = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/all_events_128_4pxperframe_bar_8directions_challenge_training_format/events_bar_8directions_training.h5"
# H5_FILE_PATH = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/all_events_128_4pxperframe_bar_8directions_noise_training_format/events_bar_8directions_training.h5"
# H5_FILE_PATH = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/all_events_128_4pxperframe_bar_8directions_sparse_training_format/events_bar_8directions_training.h5"
# H5_FILE_PATH = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/all_events_128_4pxperframe_bar_8directions_static10_training_format/events_training.h5"
H5_FILE_PATH = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/all_events_128_4pxperframe_bar_8directions_noise2_training_format/events_training.h5"


# Run the plotting function
plot_3d_events_from_h5(H5_FILE_PATH)
# %%

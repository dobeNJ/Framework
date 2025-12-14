# # ==================================================
# import os
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.patches import Rectangle, Circle, RegularPolygon

# # ==================================================
# # CONFIG
# # ==================================================
# output_root = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/data_1pxperframe" # Changed output root name
# # ==================================================
# fps = 30
# # Total frames: 5 (start/stop) + 4 * 50 (movement) = 205 frames
# num_frames = 205 
# speed = 1.0             # Significantly reduced speed (px per frame)
# img_size = 128          # final resolution
# fig_size = (1.28, 1.28) # inches
# dpi = 100

# # Defines the movement segments
# # 50 frames UP, 50 frames DOWN, a 5-frame pause, 50 frames LEFT, 50 frames RIGHT
# MOVEMENT_SEGMENTS = [
#     ("up", 50),
#     ("down", 50),
#     ("stop", 5),
#     ("left", 50),
#     ("right", 50),
# ]

# os.makedirs(output_root, exist_ok=True)

# shapes = ["square", "triangle", "circle", "plus", "polygon"]

# dir_vec = {
#     "up":    np.array([0,  1.0]),
#     "down":  np.array([0, -1.0]),
#     "left":  np.array([-1.0, 0]),
#     "right": np.array([1.0,  0]),
#     "stop":  np.array([0, 0]), # Zero velocity for stopping
# }

# # world coords in pixels
# xlim = (0, img_size)
# ylim = (0, img_size)

# # Reduced shape size constant
# SHAPE_HALF_SIZE = 15 
# SHAPE_RADIUS = 20
# PLUS_WIDTH = 5

# # --------------------------------------------------
# # Helper: create and move shapes
# # --------------------------------------------------
# def make_shape(ax, shape_name, center):
#     cx, cy = center
#     s = SHAPE_HALF_SIZE

#     if shape_name == "square":
#         patch = Rectangle((cx - s, cy - s), 2*s, 2*s,
#                           fc='none', ec='C0', lw=3)

#     elif shape_name == "triangle":
#         patch = RegularPolygon((cx, cy), 3, radius=SHAPE_RADIUS,
#                                orientation=np.pi/2, fc='none', ec='C1', lw=3)

#     elif shape_name == "circle":
#         patch = Circle((cx, cy), radius=SHAPE_RADIUS, fc='none', ec='C2', lw=3)

#     elif shape_name == "plus":
#         w = PLUS_WIDTH
#         plus_h = Rectangle((cx - s, cy - w), 2*s, 2*w, fc='none', ec='C3', lw=3)
#         plus_v = Rectangle((cx - w, cy - s), 2*w, 2*s, fc='none', ec='C3', lw=3)
#         patches = [plus_h, plus_v]
#         for p in patches:
#             ax.add_patch(p)
#         return patches

#     elif shape_name == "polygon":
#         patch = RegularPolygon((cx, cy), 5, radius=SHAPE_RADIUS, fc='none', ec='C4', lw=3)
#     else:
#         raise ValueError(shape_name)

#     ax.add_patch(patch)
#     return [patch]


# def set_shape_center(patches, shape_name, center):
#     cx, cy = center
#     s = SHAPE_HALF_SIZE
#     w = PLUS_WIDTH

#     if shape_name == "square":
#         p = patches[0]
#         p.set_x(cx - s)
#         p.set_y(cy - s)

#     elif shape_name == "triangle":
#         patches[0].xy = (cx, cy)

#     elif shape_name == "circle":
#         patches[0].center = (cx, cy)

#     elif shape_name == "plus":
#         plus_h, plus_v = patches
#         plus_h.set_x(cx - s)
#         plus_h.set_y(cy - w)
#         plus_v.set_x(cx - w)
#         plus_v.set_y(cy - s)

#     elif shape_name == "polygon":
#         patches[0].xy = (cx, cy)


# # ==================================================
# # Generate sequential bouncing sequences
# # ==================================================
# for shape_name in shapes:
#     seq_name = f"{shape_name}_updown_leftright"
#     out_dir = os.path.join(output_root, seq_name)
#     os.makedirs(out_dir, exist_ok=True)
#     print(f"Generating {seq_name}")

#     timestamps = []
#     # Start exactly at the middle
#     center = np.array([img_size / 2, img_size / 2], dtype=float)
    
#     fig, ax = plt.subplots(figsize=fig_size, dpi=dpi)
#     ax.set_xlim(*xlim)
#     ax.set_ylim(*ylim)
#     ax.set_aspect('equal')
#     ax.axis('off')
#     fig.subplots_adjust(0, 0, 1, 1)

#     patches = make_shape(ax, shape_name, center)

#     current_frame = 0
    
#     # Iterate through the defined movement segments
#     for direction, frames in MOVEMENT_SEGMENTS:
#         v = dir_vec[direction] * speed
        
#         for _ in range(frames):
#             frame_idx = current_frame
#             t = frame_idx / fps
#             timestamps.append(t)

#             # Move the center
#             center = center + v

#             # 🛑 NO wrap-around logic is applied here
            
#             # Set shape position
#             set_shape_center(patches, shape_name, center)

#             # Save the frame
#             img_name = f"{seq_name}_{frame_idx:04d}.png"
#             fig.savefig(os.path.join(out_dir, img_name),
#                         facecolor='white', bbox_inches='tight', pad_inches=0)
            
#             current_frame += 1

#     # Final frame (Middle Stop) - the last movement (right) should naturally end near the middle
#     # We save one final frame at the end point to ensure the sequence finishes
#     if current_frame < num_frames:
#         frame_idx = current_frame
#         t = frame_idx / fps
#         timestamps.append(t)
        
#         # Ensure it's centered if the movement segments didn't perfectly balance
#         set_shape_center(patches, shape_name, np.array([img_size / 2, img_size / 2])) 
        
#         img_name = f"{seq_name}_{frame_idx:04d}.png"
#         fig.savefig(os.path.join(out_dir, img_name),
#                     facecolor='white', bbox_inches='tight', pad_inches=0)
#         current_frame += 1


#     # timestamps
#     with open(os.path.join(out_dir, "timestamps.txt"), "w") as f:
#         f.write("frame_index,timestamp_s\n")
#         for i, t in enumerate(timestamps):
#             f.write(f"{i},{t:.6f}\n")

#     plt.close(fig)

# print("✅ All bouncing sequences generated in", output_root)
##############################################################
##############################################################

##############################################################

##############################################################

##############################################################

##############################################################

##############################################################

##############################################################

# # ==================================================
# import os
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.patches import Rectangle # Only need Rectangle

# # ==================================================
# # CONFIG
# # ==================================================
# # Output root directory (Update this path as needed)
# # Changed the output directory name to reflect the bar shape
# output_root = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/data_4pxperframe_bar" 
# # ==================================================
# fps = 30
# # Total frames: 5 (stop) + 4 * 50 (movement) = 205 frames
# num_frames = 205 
# speed = 4.0             # Speed in pixels per frame
# img_size = 128          # Final resolution
# fig_size = (1.28, 1.28) # Figure size in inches (100 DPI * 1.28 inches = 128 pixels)
# dpi = 100

# distance = 50.0    # desired displacement in pixels

# frames_per_seg = int(round(distance / speed))  # ~12 or 13

# MOVEMENT_SEGMENTS = [
#     ("up",   frames_per_seg),
#     ("down", frames_per_seg),
#     ("stop", 5),
#     ("left", frames_per_seg),
#     ("right", frames_per_seg),
# ]

# # Optional: compute num_frames automatically
# num_frames = 5 + 4 * frames_per_seg
# print("num_frames =", num_frames)

# os.makedirs(output_root, exist_ok=True)

# # Define the single shape to be generated
# shapes = ["bar"] 

# dir_vec = {
#     "up":    np.array([0,  1.0]),
#     "down":  np.array([0, -1.0]),
#     "left":  np.array([-1.0, 0]),
#     "right": np.array([1.0,  0]),
#     "stop":  np.array([0, 0]), # Zero velocity for stopping
# }

# # world coords in pixels
# xlim = (0, img_size)
# ylim = (0, img_size)

# # Defines the bar size (Equal height and width requirement)
# # BAR_HALF_SIZE = 15 means a bar of 30x30 pixels
# BAR_HALF_SIZE = 15 

# # --------------------------------------------------
# # Helper: create and move shapes
# # --------------------------------------------------
# def make_bar_shape(ax, center):
#     """Creates a square bar (equal width/height) centered at 'center'."""
#     cx, cy = center
#     s = BAR_HALF_SIZE

#     # Create a Rectangle (the "bar") with equal width and height (2*s x 2*s)
#     # The bottom-left corner is calculated to center the bar at (cx, cy)
#     patch = Rectangle((cx - s, cy - s), 2*s, 2*s,
#                       fc='none', ec='black', lw=3) 

#     ax.add_patch(patch)
#     return [patch]


# def set_bar_center(patches, center):
#     """Updates the position of the centered bar."""
#     cx, cy = center
#     s = BAR_HALF_SIZE

#     # Only one patch (the Rectangle)
#     p = patches[0]
#     # Update the position of the bottom-left corner
#     # This keeps the bar centered around the new (cx, cy)
#     p.set_x(cx - s)
#     p.set_y(cy - s)


# # ==================================================
# # Generate sequential bouncing sequences
# # ==================================================
# for shape_name in shapes: # This loop runs only once for "bar"
#     seq_name = f"{shape_name}_updown_leftright"
#     out_dir = os.path.join(output_root, seq_name)
#     os.makedirs(out_dir, exist_ok=True)
#     print(f"Generating {seq_name}")

#     timestamps = []
#     # Start exactly at the middle (centered requirement)
#     center = np.array([img_size / 2, img_size / 2], dtype=float)
    
#     # --------------------------------------------------
#     # Setup Figure and Axis
#     # --------------------------------------------------
#     fig, ax = plt.subplots(figsize=fig_size, dpi=dpi)
#     ax.set_xlim(*xlim)
#     ax.set_ylim(*ylim)
#     ax.set_aspect('equal')
#     ax.axis('off')
#     fig.subplots_adjust(0, 0, 1, 1)

#     # Create the shape
#     patches = make_bar_shape(ax, center)

#     current_frame = 0
    
#     # Iterate through the defined movement segments
#     for direction, frames in MOVEMENT_SEGMENTS:
#         v = dir_vec[direction] * speed
        
#         for _ in range(frames):
#             frame_idx = current_frame
#             # Check for the total frame count limit
#             if frame_idx >= num_frames:
#                 break
                
#             t = frame_idx / fps
#             timestamps.append(t)

#             # Move the center point
#             center = center + v
            
#             # Set shape position, ensuring it remains centered around the calculated 'center' point
#             set_bar_center(patches, center)

#             # Save the frame
#             img_name = f"{seq_name}_{frame_idx:04d}.png"
#             fig.savefig(os.path.join(out_dir, img_name),
#                         facecolor='white', bbox_inches='tight', pad_inches=0)
            
#             current_frame += 1

#         if current_frame >= num_frames:
#             break

#     # Final cleanup to ensure the expected total number of frames is met (if any frames are left)
#     while current_frame < num_frames:
#         frame_idx = current_frame
#         t = frame_idx / fps
#         timestamps.append(t)
        
#         # Keep the final position
#         set_bar_center(patches, center) 
        
#         img_name = f"{seq_name}_{frame_idx:04d}.png"
#         fig.savefig(os.path.join(out_dir, img_name),
#                     facecolor='white', bbox_inches='tight', pad_inches=0)
#         current_frame += 1


#     # timestamps
#     with open(os.path.join(out_dir, "timestamps.txt"), "w") as f:
#         f.write("frame_index,timestamp_s\n")
#         for i, t in enumerate(timestamps):
#             f.write(f"{i},{t:.6f}\n")

#     plt.close(fig)

# print("✅ All sequences generated in", output_root)

###########################################################"
# #################################################
# #########################################""""""""""
# ################################################
# 
# # ==================================================
# ==================================================
# ==================================================
#%%
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ==================================================
# CONFIG
# ==================================================
# Output root directory (Update this path as needed)
output_root = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/data_4pxperframe_bar_8directions_static10" 
# ==================================================
fps = 30
speed = 4.0             # Speed in pixels per frame
img_size = 128          # Final resolution
fig_size = (1.28, 1.28) # Figure size in inches (100 DPI * 1.28 inches = 128 pixels)
dpi = 100

distance = 50.0    # desired displacement in pixels

frames_per_seg = int(round(distance / speed))  # ~12 or 13

stop = 10

# NEW: Extended movement segments with diagonal directions
# Pattern: up, down, stop, left, right, stop, up-left, down-right, stop, up-right, down-left
MOVEMENT_SEGMENTS = [
    # Cardinal directions
    ("up",         frames_per_seg),
    ("down",       frames_per_seg),
    ("stop",       stop),
    ("left",       frames_per_seg),
    ("right",      frames_per_seg),
    ("stop",       stop),
    # Diagonal directions (45 degrees)
    ("up_left",    frames_per_seg),
    ("down_right", frames_per_seg),
    ("stop",       stop),
    ("up_right",   frames_per_seg),
    ("down_left",  frames_per_seg),
]

# Calculate total frames automatically
num_frames = sum(frames for _, frames in MOVEMENT_SEGMENTS)
print(f"Total frames: {num_frames}")

os.makedirs(output_root, exist_ok=True)

# Define the single shape to be generated
shapes = ["bar"] 

# NEW: Direction vectors for 8 directions (4 cardinal + 4 diagonal)
# For diagonal movements, we normalize to maintain consistent speed
sqrt2_inv = 1.0 / np.sqrt(2)  # ~0.707 to normalize diagonal vectors

dir_vec = {
    # Cardinal directions (4 directions)
    "up":         np.array([0,      1.0]),
    "down":       np.array([0,     -1.0]),
    "left":       np.array([-1.0,   0]),
    "right":      np.array([1.0,    0]),
    "stop":       np.array([0,      0]),
    
    # Diagonal directions (4 directions at 45 degrees)
    # Normalized to maintain consistent speed across all directions
    "up_left":    np.array([-sqrt2_inv,  sqrt2_inv]),
    "up_right":   np.array([sqrt2_inv,   sqrt2_inv]),
    "down_left":  np.array([-sqrt2_inv, -sqrt2_inv]),
    "down_right": np.array([sqrt2_inv,  -sqrt2_inv]),
}

# world coords in pixels
xlim = (0, img_size)
ylim = (0, img_size)

# Defines the bar size (Equal height and width requirement)
BAR_HALF_SIZE = 15 

# --------------------------------------------------
# Helper: create and move shapes
# --------------------------------------------------
def make_bar_shape(ax, center):
    """Creates a square bar (equal width/height) centered at 'center'."""
    cx, cy = center
    s = BAR_HALF_SIZE

    # Create a Rectangle (the "bar") with equal width and height (2*s x 2*s)
    patch = Rectangle((cx - s, cy - s), 2*s, 2*s,
                      fc='none', ec='black', lw=3) 

    ax.add_patch(patch)
    return [patch]


def set_bar_center(patches, center):
    """Updates the position of the centered bar."""
    cx, cy = center
    s = BAR_HALF_SIZE

    # Only one patch (the Rectangle)
    p = patches[0]
    # Update the position of the bottom-left corner
    p.set_x(cx - s)
    p.set_y(cy - s)


# ==================================================
# Generate sequential movement sequences with diagonals
# ==================================================
for shape_name in shapes:
    seq_name = f"{shape_name}_8directions"  # Updated name to reflect 8 directions
    out_dir = os.path.join(output_root, seq_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"Generating {seq_name}")

    timestamps = []
    # Start exactly at the middle
    center = np.array([img_size / 2, img_size / 2], dtype=float)
    
    # --------------------------------------------------
    # Setup Figure and Axis
    # --------------------------------------------------
    fig, ax = plt.subplots(figsize=fig_size, dpi=dpi)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect('equal')
    ax.axis('off')
    fig.subplots_adjust(0, 0, 1, 1)

    # Create the shape
    patches = make_bar_shape(ax, center)

    current_frame = 0
    
    # Iterate through the defined movement segments
    for direction, frames in MOVEMENT_SEGMENTS:
        v = dir_vec[direction] * speed
        
        for _ in range(frames):
            frame_idx = current_frame
            if frame_idx >= num_frames:
                break
                
            t = frame_idx / fps
            timestamps.append(t)

            # Move the center point
            center = center + v
            
            # Set shape position
            set_bar_center(patches, center)

            # Save the frame
            img_name = f"{seq_name}_{frame_idx:04d}.png"
            fig.savefig(os.path.join(out_dir, img_name),
                        facecolor='white', bbox_inches='tight', pad_inches=0)
            
            current_frame += 1

        if current_frame >= num_frames:
            break

    # Save timestamps
    with open(os.path.join(out_dir, "timestamps.txt"), "w") as f:
        f.write("frame_index,timestamp_s\n")
        for i, t in enumerate(timestamps):
            f.write(f"{i},{t:.6f}\n")

    plt.close(fig)

print(f"✅ All sequences generated in {output_root}")
print(f"Total directions: 8 (4 cardinal + 4 diagonal)")
print(f"Movement pattern: up → down → stop → left → right → stop → up-left → down-right → stop → up-right → down-left")
# %%

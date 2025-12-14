#!/bin/bash
# ============================================
# Convert all 128x128 shape sequences to DVS events using v2e
# Author: Doha 
# ============================================

# %pip install numba -q
# %pip 
# %pip install opencv-contrib-python -q
# %pip install argcomplete -q
# %pip install dv-processing -q

# --- CONFIG ---
# 💡 UPDATE THIS: Set the INPUT_ROOT to the directory containing your new sequence folders 
# (e.g., square_updown_leftright, circle_updown_leftright, etc.)
INPUT_ROOT="/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/data_4pxperframe_bar_8directions" 	# where the image sequences are stored
OUTPUT_ROOT="/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/v2e_output_4pxperframe_bar_8directions_noise2" 	# where event files will be saved
FPS=30			 	# frame rate used when generating images
POS_THRESH=0.1		 	# positive contrast threshold
NEG_THRESH=0.2		 	# negative contrast threshold
CUTOFF_HZ=10		 	# cutoff frequency for low-pass filter
# LEAK_HZ=0.1
# SHOT_NOISE_HZ=5
# SIGMA_THRESH=0.03	 	# noise threshold




# # add more noise to make events denser
# SIGMA_THRESH=0.08        # ← More threshold noise (2.5x)
# SHOT_NOISE_HZ=20         # ← More shot noise (4x)

#### Lower contrast thresholds , more sparse event streams
# POS_THRESH=0.35          # ← Higher threshold = fewer events
# NEG_THRESH=0.35          # ← Sparser event stream

#### Fast motion 
# FPS=60 

### temporal incertainty ( increase leak rate and cutoff frequency)
# LEAK_HZ=2.0              # ← 20x more leak (temporal jitter)
# CUTOFF_HZ=50             # ← Allow faster changes

### comnbine all 
# === CHALLENGING PARAMETERS ===
# FPS=60                   # ← Fast motion (2x normal)
# POS_THRESH=0.35          # ← Sparse events (weak signal)
# NEG_THRESH=0.35          # ← Sparse events (weak signal)
# SIGMA_THRESH=0.08        # ← More noise (2.5x normal)
# CUTOFF_HZ=50             # ← Allow rapid changes
# LEAK_HZ=2.0              # ← More temporal jitter
# SHOT_NOISE_HZ=20         # ← More shot noise (4x normal)


##### add more noise 
SIGMA_THRESH=0.1        # ← More threshold noise (3.3x)
SHOT_NOISE_HZ=50         # ← More shot noise (10x)
# add leak 
LEAK_HZ=0.01 			# ← some leak (10x)


# --- CREATE OUTPUT FOLDER ---
mkdir -p "$OUTPUT_ROOT"

# --- LOOP THROUGH ALL IMAGE SEQUENCE FOLDERS ---
for seq_dir in "$INPUT_ROOT"/*; do
	if [ -d "$seq_dir" ]; then
		seq_name=$(basename "$seq_dir")
		out_dir="$OUTPUT_ROOT/$seq_name"
		echo "==============================================="
		echo "Converting $seq_name (Bouncing Sequence) ..."
		echo "Input:	$seq_dir"
		echo "Output: $out_dir"
		echo "==============================================="

		# Use the 'v2e' tool to convert the image sequence to DVS events
		v2e \
			-i "$seq_dir" \
			-o "$out_dir" \
			--overwrite \
			--unique_output_folder false \
			--davis_output \
			--dvs_h5 events.h5 \
			--dvs_aedat2 None \
			--dvs_text None \
			--no_preview \
			--skip_video_output \
			--dvs_exposure duration .033 \
			--input_frame_rate $FPS \
			--disable_slomo \
			--pos_thres $POS_THRESH \
			--neg_thres $NEG_THRESH \
			--sigma_thres $SIGMA_THRESH \
			--cutoff_hz $CUTOFF_HZ \
			--leak_rate_hz $LEAK_HZ \
			--shot_noise_rate_hz $SHOT_NOISE_HZ \
			--dvs128

		echo " Done converting $seq_name"
		echo
	fi
done

echo "All sequences converted successfully!"
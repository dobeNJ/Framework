#%%
"""
Event-Based Optical Flow Estimation: SNN vs Non-SNN Comparison
Comparing pipeline with LIF neurons vs direct filter-based detection
CORRECTED VERSION
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
import cv2
from dataclasses import dataclass
from typing import Tuple, List, Dict, Optional
from enum import Enum
from collections import Counter

#%%
# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class Config:
    """Configuration parameters for the event flow estimator."""
    
    # LIF Neuron Parameters
    R: float = 10.0e6
    C: float = 1.0e-9
    V_REST: float = -70e-3
    V_THRESHOLD: float = -60e-3
    V_RESET: float = -70e-3
    MAX_SPIKE_CURRENT: float = 2.0e-9
    
    # Gabor Filter Parameters
    gabor_ksize: int = 11
    gabor_sigma: float = 4.0
    gabor_lambda: float = 8.0
    gabor_gamma: float = 0.3
    gabor_phi: float = 0.0
    num_gabor_angles: int = 40
    
    # Motion Energy Parameters
    motion_ksize_t: int = 11
    motion_ksize_space: int = 11
    motion_sigma: float = 4.0
    motion_gamma: float = 0.5
    motion_lambda: float = np.pi / 4.0
    
    # Processing Parameters
    num_segments: int = 4
    image_t_size: int = 400
    patch_size: int = 32
    
    # Activity Estimation
    tau_activity: float = 20.0e-3
    
    # Motion Speed
    nominal_speed: float = 1.0
    
    # Encoding threshold
    encoding_threshold: float = 0.1
    
    @property
    def tau_lif(self) -> float:
        return self.R * self.C
    
    def get_gabor_angles(self) -> np.ndarray:
        return np.linspace(0, 180, self.num_gabor_angles, endpoint=False)

#%%
class Direction(Enum):
    """8 directions: 4 cardinal + 4 diagonal"""
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    UP_LEFT = 4
    UP_RIGHT = 5
    DOWN_LEFT = 6
    DOWN_RIGHT = 7
    STATIC = 8
    UNKNOWN = 9

#%%
# ============================================================================
# NOISE INJECTION
# ============================================================================

class NoiseInjector:
    """Add various types of noise to event data."""
    
    @staticmethod
    def add_spatial_noise(ts, xs, ys, ps, resolution, noise_ratio=0.2):
        """
        Add spatial noise: random events at random (x,y) locations.
        
        Args:
            noise_ratio: Fraction of noise events relative to original (e.g., 0.2 = 20% noise)
        """
        n_noise = int(len(ts) * noise_ratio)
        
        # Generate random noise events
        ts_noise = np.random.uniform(ts[0], ts[-1], size=n_noise)
        xs_noise = np.random.randint(0, resolution[1], size=n_noise)
        ys_noise = np.random.randint(0, resolution[0], size=n_noise)
        ps_noise = np.random.choice([-1, 1], size=n_noise)
        
        # Concatenate with original events
        ts_combined = np.concatenate([ts, ts_noise])
        xs_combined = np.concatenate([xs, xs_noise])
        ys_combined = np.concatenate([ys, ys_noise])
        ps_combined = np.concatenate([ps, ps_noise])
        
        # Sort by timestamp
        order = np.argsort(ts_combined)
        
        return (ts_combined[order], xs_combined[order], 
                ys_combined[order], ps_combined[order])
    
    @staticmethod
    def add_temporal_noise(ts, xs, ys, ps, resolution, jitter_std=1e-5):
        """
        Add temporal noise: jitter timestamps and insert events between timesteps.
        
        Args:
            jitter_std: Standard deviation of timestamp jitter (in seconds)
        """
        # Add jitter to existing timestamps
        ts_jittered = ts + np.random.normal(0, jitter_std, size=len(ts))
        ts_jittered = np.clip(ts_jittered, ts[0], ts[-1])
        
        # Insert random events between timesteps
        n_interp = int(len(ts) * 0.1)  # 10% interpolated events
        
        # Find gaps between events
        ts_gaps = np.diff(ts)
        # Sample proportionally to gap size
        gap_probs = ts_gaps / ts_gaps.sum()
        gap_indices = np.random.choice(len(ts_gaps), size=n_interp, p=gap_probs)
        
        ts_interp = []
        xs_interp = []
        ys_interp = []
        ps_interp = []
        
        for idx in gap_indices:
            # Random time within the gap
            t_new = np.random.uniform(ts[idx], ts[idx+1])
            # Random spatial location
            x_new = np.random.randint(0, resolution[1])
            y_new = np.random.randint(0, resolution[0])
            p_new = np.random.choice([-1, 1])
            
            ts_interp.append(t_new)
            xs_interp.append(x_new)
            ys_interp.append(y_new)
            ps_interp.append(p_new)
        
        # Combine all events
        ts_combined = np.concatenate([ts_jittered, ts_interp])
        xs_combined = np.concatenate([xs, xs_interp])
        ys_combined = np.concatenate([ys, ys_interp])
        ps_combined = np.concatenate([ps, ps_interp])
        
        # Sort by timestamp
        order = np.argsort(ts_combined)
        
        return (ts_combined[order], xs_combined[order], 
                ys_combined[order], ps_combined[order])
    
    @staticmethod
    def add_combined_noise(ts, xs, ys, ps, resolution, 
                          spatial_ratio=0.2, jitter_std=1e-5):
        """
        Add both spatial and temporal noise.
        """
        # First add spatial noise
        ts1, xs1, ys1, ps1 = NoiseInjector.add_spatial_noise(
            ts, xs, ys, ps, resolution, spatial_ratio
        )
        
        # Then add temporal noise
        ts2, xs2, ys2, ps2 = NoiseInjector.add_temporal_noise(
            ts1, xs1, ys1, ps1, resolution, jitter_std
        )
        
        return ts2, xs2, ys2, ps2
    
    @staticmethod
    def visualize_noise_impact(ts_clean, xs_clean, ys_clean, 
                              ts_noisy, xs_noisy, ys_noisy, resolution):
        """Visualize the effect of noise on event distribution."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Clean events - spatial
        ax = axes[0, 0]
        frame_clean = np.zeros((resolution[0], resolution[1]))
        np.add.at(frame_clean, (ys_clean.astype(int), xs_clean.astype(int)), 1)
        im = ax.imshow(frame_clean, cmap='hot', aspect='auto')
        ax.set_title(f'Clean Events - Spatial ({len(ts_clean)} events)')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        plt.colorbar(im, ax=ax)
        
        # Noisy events - spatial
        ax = axes[0, 1]
        frame_noisy = np.zeros((resolution[0], resolution[1]))
        np.add.at(frame_noisy, (ys_noisy.astype(int), xs_noisy.astype(int)), 1)
        im = ax.imshow(frame_noisy, cmap='hot', aspect='auto')
        ax.set_title(f'Noisy Events - Spatial ({len(ts_noisy)} events)')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        plt.colorbar(im, ax=ax)
        
        # Clean events - temporal
        ax = axes[1, 0]
        ax.hist((ts_clean - ts_clean[0]) * 1000, bins=50, color='blue', alpha=0.7)
        ax.set_title('Clean Events - Temporal Distribution')
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Event Count')
        ax.grid(True, alpha=0.3)
        
        # Noisy events - temporal
        ax = axes[1, 1]
        ax.hist((ts_noisy - ts_noisy[0]) * 1000, bins=50, color='red', alpha=0.7)
        ax.set_title('Noisy Events - Temporal Distribution')
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Event Count')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        # plt.savefig('/mnt/user-data/outputs/noise_impact_visualization.png', dpi=150)
        plt.show()
        
        print(f"\n📊 Noise Statistics:")
        print(f"  Clean events: {len(ts_clean)}")
        print(f"  Noisy events: {len(ts_noisy)}")
        print(f"  Added events: {len(ts_noisy) - len(ts_clean)} "
              f"({(len(ts_noisy)/len(ts_clean) - 1)*100:.1f}% increase)")

#%%
# ============================================================================
# DATA LOADING
# ============================================================================

class EventDataLoader:
    @staticmethod
    def load_from_h5(file_path: str, duration_fraction: float = 0.25) -> Tuple:
        with h5py.File(file_path, 'r') as f:
            ts = f['events/ts'][:]
            xs = f['events/xs'][:]
            ys = f['events/ys'][:]
            ps = f['events/ps'][:] * 2 - 1
            resolution = tuple(f.attrs['sensor_resolution'])
            total_duration = f.attrs['duration']
            
            ground_truth = None
            if 'ground_truth' in f:
                try:
                    ground_truth = [label.decode('utf-8') if isinstance(label, bytes) else label 
                                   for label in f['ground_truth'][:]]
                    print(f"✓ Loaded ground truth labels: {ground_truth}")
                except:
                    pass
        
        duration = total_duration * duration_fraction
        t_end = ts[0] + duration
        idx_end = np.searchsorted(ts, t_end)
        
        return (ts[:idx_end], xs[:idx_end], ys[:idx_end], 
                ps[:idx_end], resolution, duration, ground_truth)
    
    @staticmethod
    def validate_data(ts, xs, ys, ps, resolution):
        assert len(ts) == len(xs) == len(ys) == len(ps)
        assert np.all(xs >= 0) and np.all(xs < resolution[1])
        assert np.all(ys >= 0) and np.all(ys < resolution[0])
        assert np.all(np.isin(ps, [-1, 1]))
        print(f"✓ Data validation passed: {len(ts)} events")

#%%
# ============================================================================
# EVENT ACCUMULATION
# ============================================================================

class EventAccumulator:
    @staticmethod
    def accumulate_to_2d(ts, xs, ys, width, height):
        frame = np.zeros((height, width), dtype=np.float32)
        np.add.at(frame, (ys.astype(int), xs.astype(int)), 1)
        return frame
    
    @staticmethod
    def accumulate_segments(ts, xs, ys, width, height, num_segments, image_size=400):
        """Accumulate events into segments based on TIME."""
        total_duration = ts[-1] - ts[0]
        segment_duration = total_duration / num_segments
        t_start = ts[0]
        
        Iy_segments = []
        Ix_segments = []
        frames_2d = []
        event_counts = []
        
        for i in range(num_segments):
            t_seg_start = t_start + i * segment_duration
            t_seg_end = t_start + (i + 1) * segment_duration
            
            mask = (ts >= t_seg_start) & (ts < t_seg_end)
            ts_seg = ts[mask]
            xs_seg = xs[mask]
            ys_seg = ys[mask]
            
            event_counts.append(len(ts_seg))
            
            if len(ts_seg) == 0:
                yt_img_resized = np.zeros((image_size, image_size), dtype=np.float32)
                xt_img_resized = np.zeros((image_size, image_size), dtype=np.float32)
                frame_2d = np.zeros((height, width), dtype=np.float32)
            else:
                t_norm = (ts_seg - ts_seg[0]) / (ts_seg[-1] - ts_seg[0] + 1e-9)
                t_indices = (t_norm * (image_size - 1)).astype(int)
                
                yt_img = np.zeros((image_size, height), dtype=np.float32)
                np.add.at(yt_img, (t_indices, ys_seg.astype(int)), 1)
                
                xt_img = np.zeros((image_size, width), dtype=np.float32)
                np.add.at(xt_img, (t_indices, xs_seg.astype(int)), 1)
                
                frame_2d = EventAccumulator.accumulate_to_2d(ts_seg, xs_seg, ys_seg, width, height)
                
                yt_img_resized = cv2.resize(yt_img, (image_size, image_size))
                xt_img_resized = cv2.resize(xt_img, (image_size, image_size))
            
            Iy_segments.append(yt_img_resized)
            Ix_segments.append(xt_img_resized)
            frames_2d.append(frame_2d)
        
        return Iy_segments, Ix_segments, frames_2d, segment_duration, event_counts

#%%
# ============================================================================
# GABOR FILTERING
# ============================================================================

class GaborAnalyzer:
    def __init__(self, config: Config):
        self.config = config
        self.angles = config.get_gabor_angles()
    
    def create_gabor_kernel(self, theta: float, phase: float = 0.0):
        kernel = cv2.getGaborKernel(
            (self.config.gabor_ksize, self.config.gabor_ksize),
            self.config.gabor_sigma, theta,
            self.config.gabor_lambda, self.config.gabor_gamma,
            phase, cv2.CV_32F
        )
        kernel -= kernel.mean()
        k_norm = np.sqrt((kernel**2).sum())
        if k_norm > 0:
            kernel /= k_norm
        return kernel
    
    def apply_gabor_bank(self, image):
        responses_cos, responses_sin, energies = [], [], []
        
        for angle in self.angles:
            theta = np.deg2rad(angle)
            kernel_cos = self.create_gabor_kernel(theta, 0.0)
            response_cos = cv2.filter2D(image, cv2.CV_32F, kernel_cos)
            
            kernel_sin = self.create_gabor_kernel(theta, np.pi/2)
            response_sin = cv2.filter2D(image, cv2.CV_32F, kernel_sin)
            
            energy = np.sqrt(response_cos**2 + response_sin**2).sum()
            
            responses_cos.append(response_cos)
            responses_sin.append(response_sin)
            energies.append(energy)
        
        return np.array(responses_cos), np.array(responses_sin), np.array(energies)
    
    def find_best_orientation(self, energies):
        best_idx = np.argmax(energies)
        return self.angles[best_idx], best_idx
    
    def calculate_flow_direction_from_image(self, image, best_angle):
        """Calculate motion direction from spatiotemporal image using centroid."""
        H, W = image.shape
        mid_t = H // 2
        
        early = image[:mid_t, :]
        late = image[mid_t:, :]
        
        def get_centroid(img):
            total = img.sum()
            if total < 1e-9:
                return None
            positions = np.arange(img.shape[1])
            spatial_sum = img.sum(axis=0)
            centroid = (spatial_sum * positions).sum() / total
            return centroid
        
        centroid_early = get_centroid(early)
        centroid_late = get_centroid(late)
        
        if centroid_early is None or centroid_late is None:
            return 0
        
        delta = centroid_late - centroid_early
        
        if abs(delta) < 2.0:
            return 0
        elif delta > 0:
            return +1
        else:
            return -1
    
    def analyze_segment(self, image):
        responses_cos, responses_sin, energies = self.apply_gabor_bank(image)
        best_angle, best_idx = self.find_best_orientation(energies)
        
        direction = self.calculate_flow_direction_from_image(image, best_angle)
        
        cos_response = responses_cos[best_idx]
        sin_response = responses_sin[best_idx]
        phase = np.arctan2(sin_response, cos_response)
        avg_phase = np.mean(phase)
        
        return {
            'best_angle': best_angle,
            'direction': direction,
            'phase': avg_phase,
            'energies': energies,
            'responses_cos': responses_cos,
            'responses_sin': responses_sin,
            'best_idx': best_idx
        }

#%%
# ============================================================================
# MOTION ENERGY FILTERS
# ============================================================================

class MotionEnergyFilter:
    def __init__(self, config: Config):
        self.config = config
    
    def create_filter_pair(self, theta):
        ksize = (self.config.motion_ksize_t, self.config.motion_ksize_space)
        
        K_even = cv2.getGaborKernel(ksize, self.config.motion_sigma, theta,
                                    self.config.motion_lambda, self.config.motion_gamma,
                                    0.0, cv2.CV_32F)
        K_even -= K_even.mean()
        k_norm = np.sqrt((K_even**2).sum())
        if k_norm > 0: K_even /= k_norm
        
        K_odd = cv2.getGaborKernel(ksize, self.config.motion_sigma, theta,
                                   self.config.motion_lambda, self.config.motion_gamma,
                                   np.pi/2, cv2.CV_32F)
        K_odd -= K_odd.mean()
        k_norm = np.sqrt((K_odd**2).sum())
        if k_norm > 0: K_odd /= k_norm
        
        return K_even, K_odd
    
    def compute_motion_energy(self, image, theta):
        K_even, K_odd = self.create_filter_pair(theta)
        R_even = cv2.filter2D(image, cv2.CV_32F, K_even, borderType=cv2.BORDER_REPLICATE)
        R_odd = cv2.filter2D(image, cv2.CV_32F, K_odd, borderType=cv2.BORDER_REPLICATE)
        energy_temporal = np.sum(R_even**2 + R_odd**2, axis=1)
        return energy_temporal

#%%
# ============================================================================
# LIF NEURON
# ============================================================================

class LIFNeuron:
    def __init__(self, config: Config, num_steps: int, dt: float):
        self.config = config
        self.num_steps = num_steps
        self.dt = dt
    
    def simulate(self, I_input):
        if len(I_input) != self.num_steps:
            raise ValueError(f"Input size mismatch: {self.num_steps} vs {len(I_input)}")
        
        V = np.zeros(self.num_steps)
        V[0] = self.config.V_REST
        spike_times = []
        
        for i in range(1, self.num_steps):
            dV = (-(V[i-1] - self.config.V_REST) + 
                  self.config.R * I_input[i]) / self.config.tau_lif * self.dt
            V[i] = V[i-1] + dV
            
            if V[i] >= self.config.V_THRESHOLD:
                spike_times.append(i * self.dt)
                V[i] = self.config.V_RESET
        
        return V, np.array(spike_times)

#%%
# ============================================================================
# ENCODING & UTILITIES
# ============================================================================

def rate_encode(energy_norm, max_spike_current, threshold=0.1):
    thresholded = np.maximum(0.0, energy_norm - threshold)
    norm_factor = 1.0 - threshold + 1e-9
    if norm_factor <= 1e-9:
        return np.zeros_like(energy_norm)
    thresholded /= norm_factor
    spike_events = (np.random.rand(len(energy_norm)) < thresholded).astype(float)
    return spike_events * max_spike_current

def normalize_energy(energy):
    e_min, e_max = energy.min(), energy.max()
    if e_max - e_min > 1e-12:
        return (energy - e_min) / (e_max - e_min)
    return np.zeros_like(energy)

#%%
# ============================================================================
# ACTIVITY ESTIMATION
# ============================================================================

class ActivityEstimator:
    def __init__(self, config: Config, num_steps: int, dt: float):
        self.config = config
        self.num_steps = num_steps
        self.dt = dt
        self.alpha = dt / config.tau_activity
    
    def estimate_activity(self, spike_times_list):
        n_neurons = len(spike_times_list)
        A_all = np.zeros((self.num_steps, n_neurons))
        
        for n in range(n_neurons):
            A = 0.0
            spike_indices = (spike_times_list[n] / self.dt).astype(int)
            
            for t in range(1, self.num_steps):
                A = A_all[t-1, n] * (1.0 - self.alpha)
                if t in spike_indices:
                    A += 1.0
                A_all[t, n] = A
        
        A_max = A_all.max()
        if A_max > 0:
            A_all /= A_max
        return A_all

#%%
# ============================================================================
# FLOW ESTIMATION (8 DIRECTIONS)
# ============================================================================

class FlowEstimator:
    """Flow estimator supporting 8 directions."""
    
    sqrt2_inv = 1.0 / np.sqrt(2)
    DIRECTION_VECTORS = np.array([
        [0.0, -1.0],              # UP
        [0.0,  1.0],              # DOWN
        [-1.0, 0.0],              # LEFT
        [1.0,  0.0],              # RIGHT
        [-sqrt2_inv, -sqrt2_inv], # UP_LEFT
        [sqrt2_inv, -sqrt2_inv],  # UP_RIGHT
        [-sqrt2_inv,  sqrt2_inv], # DOWN_LEFT
        [sqrt2_inv,  sqrt2_inv],  # DOWN_RIGHT
    ])
    
    DIRECTION_NAMES = ['UP', 'DOWN', 'LEFT', 'RIGHT', 
                       'UP_LEFT', 'UP_RIGHT', 'DOWN_LEFT', 'DOWN_RIGHT']
    
    def __init__(self, config: Config):
        self.config = config
    
    def estimate_flow(self, activity_rates):
        num_steps = activity_rates.shape[0]
        flow_est = np.zeros((num_steps, 2))
        
        for t in range(num_steps):
            a_t = activity_rates[t]
            s = a_t.sum()
            if s > 1e-9:
                weights = a_t / s
                v_dir = weights @ self.DIRECTION_VECTORS
                flow_est[t] = self.config.nominal_speed * v_dir
        
        return flow_est
    
    def compute_decision_signal(self, activity_rates):
        return np.argmax(activity_rates, axis=1)

#%%
# ============================================================================
# DIRECTION INTERPRETATION (8 DIRECTIONS)
# ============================================================================

class MotionDirectionInterpreter:
    """Interpret motion direction including diagonals."""
    
    @staticmethod
    def angle_to_motion_type(angle: float, direction_sign: int, 
                            energy: float, domain: str, event_count: int = 0) -> tuple:
        """Convert Gabor angle and direction to motion type (8 directions)."""
        
        if event_count < 100:
            return 'STATIC', 0.0
            
        if direction_sign == 0 or energy < 1e-6:
            return 'STATIC', 0.0
        
        angle = angle % 180
        
        if domain == 'Y-T':
            if 30 <= angle <= 150:
                motion = 'DOWN' if direction_sign > 0 else 'UP'
                confidence = energy
                if angle < 40 or angle > 140:
                    confidence *= 0.3
            else:
                motion = 'STATIC'
                confidence = 0.0
                
        elif domain == 'X-T':
            if 30 <= angle <= 150:
                motion = 'RIGHT' if direction_sign > 0 else 'LEFT'
                confidence = energy
                if angle < 40 or angle > 140:
                    confidence *= 0.3
            else:
                motion = 'STATIC'
                confidence = 0.0
        else:
            return 'UNKNOWN', 0.0
        
        return motion, confidence
    
    @staticmethod
    def combine_to_diagonal(motion_y: str, motion_x: str, 
                           conf_y: float, conf_x: float) -> tuple:
        """Combine Y and X motion to detect diagonal directions."""
        MIN_CONF = 1e-4
        DIAGONAL_RATIO = 0.25
        
        if conf_y < MIN_CONF and conf_x < MIN_CONF:
            return 'STATIC', 0.0
        
        total_conf = conf_y + conf_x
        ratio_y = conf_y / (total_conf + 1e-9)
        ratio_x = conf_x / (total_conf + 1e-9)
        
        is_diagonal = (ratio_y >= DIAGONAL_RATIO and ratio_x >= DIAGONAL_RATIO)
        
        if is_diagonal and motion_y in ['UP', 'DOWN'] and motion_x in ['LEFT', 'RIGHT']:
            if motion_y == 'UP' and motion_x == 'LEFT':
                return 'UP_LEFT', total_conf
            elif motion_y == 'UP' and motion_x == 'RIGHT':
                return 'UP_RIGHT', total_conf
            elif motion_y == 'DOWN' and motion_x == 'LEFT':
                return 'DOWN_LEFT', total_conf
            elif motion_y == 'DOWN' and motion_x == 'RIGHT':
                return 'DOWN_RIGHT', total_conf
        
        if conf_y > conf_x * 2.0 and motion_y in ['UP', 'DOWN']:
            return motion_y, conf_y
        elif conf_x > conf_y * 2.0 and motion_x in ['LEFT', 'RIGHT']:
            return motion_x, conf_x
        elif conf_y >= conf_x and motion_y in ['UP', 'DOWN']:
            return motion_y, conf_y
        elif motion_x in ['LEFT', 'RIGHT']:
            return motion_x, conf_x
        
        return 'STATIC', 0.0
    
    @staticmethod
    def interpret_segment_results(gabor_results_y: List[Dict], 
                                  gabor_results_x: List[Dict],
                                  verbose: bool = True) -> List[str]:
        """Interpret motion with 8-direction support."""
        detected_directions = []
        
        if verbose:
            print("\n" + "="*70)
            print("SEGMENT ANALYSIS (8-Direction Detection)")
            print("="*70)
        
        for i, (res_y, res_x) in enumerate(zip(gabor_results_y, gabor_results_x)):
            if verbose:
                print(f"\n📍 SEGMENT {i+1}:")
            
            event_count = res_y.get('event_count', 0)
            if verbose:
                print(f"  Events: {event_count}")
            
            energy_y = np.sum(res_y['energies'])
            energy_x = np.sum(res_x['energies'])
            
            motion_y, conf_y = MotionDirectionInterpreter.angle_to_motion_type(
                res_y['best_angle'], res_y['direction'], energy_y, 'Y-T', event_count
            )
            
            motion_x, conf_x = MotionDirectionInterpreter.angle_to_motion_type(
                res_x['best_angle'], res_x['direction'], energy_x, 'X-T', event_count
            )
            
            if verbose:
                print(f"  Y-T: angle={res_y['best_angle']:5.1f}°, dir={res_y['direction']:+2d} "
                      f"→ {motion_y:6s} (conf={conf_y:.2e})")
                print(f"  X-T: angle={res_x['best_angle']:5.1f}°, dir={res_x['direction']:+2d} "
                      f"→ {motion_x:6s} (conf={conf_x:.2e})")
            
            direction, confidence = MotionDirectionInterpreter.combine_to_diagonal(
                motion_y, motion_x, conf_y, conf_x
            )
            
            if verbose:
                print(f"  ✓ DECISION: {direction} (conf={confidence:.2e})")
            detected_directions.append(direction)
        
        if verbose:
            print("\n" + "="*70 + "\n")
        return detected_directions

#%%
# ============================================================================
# NON-SNN PIPELINE (DIRECT FILTER-BASED DETECTION)
# ============================================================================

class NonSNNFlowEstimator:
    """Direct motion detection from filters without SNN."""
    
    def __init__(self, config: Config):
        self.config = config
        self.gabor_analyzer = GaborAnalyzer(config)
        self.motion_filter = MotionEnergyFilter(config)
        self.results = {}
    
    def process(self, ts, xs, ys, ps, resolution):
        print("\n" + "="*70)
        print("NON-SNN PIPELINE: DIRECT FILTER-BASED DETECTION")
        print("="*70)
        
        W, H = resolution[1], resolution[0]
        
        # Step 1: Accumulate
        print("\n[1/3] Accumulating events...")
        Iy_segments, Ix_segments, frames_2d, seg_duration, event_counts = \
            EventAccumulator.accumulate_segments(
                ts, xs, ys, W, H, self.config.num_segments, self.config.image_t_size
            )
        print(f"  ✓ Created {len(Iy_segments)} segments ({seg_duration:.3f}s each)")
        
        # Step 2: Gabor analysis
        print("\n[2/3] Gabor analysis...")
        gabor_results_y = []
        gabor_results_x = []
        
        for i, (img_y, img_x) in enumerate(zip(Iy_segments, Ix_segments)):
            result_y = self.gabor_analyzer.analyze_segment(img_y)
            result_x = self.gabor_analyzer.analyze_segment(img_x)
            
            result_y['event_count'] = event_counts[i]
            result_x['event_count'] = event_counts[i]
            
            gabor_results_y.append(result_y)
            gabor_results_x.append(result_x)

        # Step 3: Direct direction detection (no SNN)
        print("\n[3/3] Direct direction detection from filter energies...")
        detected_directions = MotionDirectionInterpreter.interpret_segment_results(
            gabor_results_y, gabor_results_x, verbose=True
        )
        
        # Compute direction confidences directly from energies
        direction_list = ['UP', 'DOWN', 'LEFT', 'RIGHT', 
                         'UP_LEFT', 'UP_RIGHT', 'DOWN_LEFT', 'DOWN_RIGHT']
        
        direction_energies = {d: 0.0 for d in direction_list}
        
        for i, direction in enumerate(detected_directions):
            if direction in direction_list:
                energy_y = np.sum(gabor_results_y[i]['energies'])
                energy_x = np.sum(gabor_results_x[i]['energies'])
                direction_energies[direction] += (energy_y + energy_x)
        
        # Find dominant direction
        best_direction = max(direction_energies.items(), key=lambda x: x[1])[0]
        
        print(f"\n  ✓ Direction Energies: {direction_energies}")
        print(f"  ✓ Detected Direction: {best_direction}")
        
        self.results = {
            'Iy_segments': Iy_segments,
            'Ix_segments': Ix_segments,
            'frames_2d': frames_2d,
            'gabor_results_y': gabor_results_y,
            'gabor_results_x': gabor_results_x,
            'detected_directions': detected_directions,
            'direction_energies': direction_energies,
            'detected_direction': best_direction,
            'direction_list': direction_list,
            'event_counts': event_counts
        }
        
        print("\n" + "="*70)
        print("NON-SNN PROCESSING COMPLETE")
        print("="*70 + "\n")
        
        return self.results

#%%
# ============================================================================
# SNN PIPELINE (WITH LIF NEURONS)
# ============================================================================

class SNNFlowEstimator:
    """Motion detection using SNN with LIF neurons."""
    
    def __init__(self, config: Config):
        self.config = config
        self.gabor_analyzer = GaborAnalyzer(config)
        self.motion_filter = MotionEnergyFilter(config)
        self.flow_estimator = FlowEstimator(config)
        self.results = {}
    
    def process(self, ts, xs, ys, ps, resolution):
        print("\n" + "="*70)
        print("SNN PIPELINE: LIF NEURON-BASED DETECTION")
        print("="*70)
        
        W, H = resolution[1], resolution[0]
        
        # Step 1: Accumulate
        print("\n[1/5] Accumulating events...")
        Iy_segments, Ix_segments, frames_2d, seg_duration, event_counts = \
            EventAccumulator.accumulate_segments(
                ts, xs, ys, W, H, self.config.num_segments, self.config.image_t_size
            )
        print(f"  ✓ Created {len(Iy_segments)} segments ({seg_duration:.3f}s each)")
        
        # Step 2: Gabor analysis
        print("\n[2/5] Gabor analysis...")
        gabor_results_y = []
        gabor_results_x = []
        
        for i, (img_y, img_x) in enumerate(zip(Iy_segments, Ix_segments)):
            result_y = self.gabor_analyzer.analyze_segment(img_y)
            result_x = self.gabor_analyzer.analyze_segment(img_x)
            
            result_y['event_count'] = event_counts[i]
            result_x['event_count'] = event_counts[i]
            
            gabor_results_y.append(result_y)
            gabor_results_x.append(result_x)

        detected_directions = MotionDirectionInterpreter.interpret_segment_results(
            gabor_results_y, gabor_results_x, verbose=False
        )
        
        # Step 3: Set up 8 neurons
        print("\n[3/5] Setting up 8 direction-selective LIF neurons...")
        
        direction_list = ['UP', 'DOWN', 'LEFT', 'RIGHT', 
                         'UP_LEFT', 'UP_RIGHT', 'DOWN_LEFT', 'DOWN_RIGHT']
        
        default_angles = {d: 90.0 for d in direction_list}
        
        neuron_angles = {}
        for direction in direction_list:
            found = False
            for i, det_dir in enumerate(detected_directions):
                if det_dir == direction:
                    if direction in ['UP', 'DOWN']:
                        neuron_angles[direction] = gabor_results_y[i]['best_angle']
                    elif direction in ['LEFT', 'RIGHT']:
                        neuron_angles[direction] = gabor_results_x[i]['best_angle']
                    else:
                        energy_y = np.sum(gabor_results_y[i]['energies'])
                        energy_x = np.sum(gabor_results_x[i]['energies'])
                        neuron_angles[direction] = (gabor_results_y[i]['best_angle'] 
                                                   if energy_y > energy_x 
                                                   else gabor_results_x[i]['best_angle'])
                    found = True
                    break
            
            if not found:
                neuron_angles[direction] = default_angles[direction]

        best_angles = [neuron_angles[d] for d in direction_list]
        
        T_MAX = seg_duration * self.config.num_segments
        DT = T_MAX / self.config.image_t_size
        NUM_STEPS = self.config.image_t_size
        seg_steps = NUM_STEPS // self.config.num_segments
        
        # Step 4: Run LIF for 8 neurons
        print("\n[4/5] Running LIF simulations for 8 neurons...")

        V_all = np.zeros((NUM_STEPS, 8))
        spike_times_all = []
        energy_inputs = np.zeros((NUM_STEPS, 8))

        lif = LIFNeuron(self.config, NUM_STEPS, DT)

        for n, direction in enumerate(direction_list):
            theta = np.deg2rad(best_angles[n])
            energy_full = np.zeros(NUM_STEPS)

            for seg_idx in range(self.config.num_segments):
                if detected_directions[seg_idx] == direction:
                    if direction in ['UP', 'DOWN']:
                        src_image = Iy_segments[seg_idx].astype(np.float32)
                        energy_temporal = self.motion_filter.compute_motion_energy(src_image, theta)
                    elif direction in ['LEFT', 'RIGHT']:
                        src_image = Ix_segments[seg_idx].astype(np.float32)
                        energy_temporal = self.motion_filter.compute_motion_energy(src_image, theta)
                    else:
                        img_y = Iy_segments[seg_idx].astype(np.float32)
                        img_x = Ix_segments[seg_idx].astype(np.float32)
                        energy_y = self.motion_filter.compute_motion_energy(img_y, theta)
                        energy_x = self.motion_filter.compute_motion_energy(img_x, theta)
                        energy_temporal = np.sqrt(energy_y * energy_x)

                    if len(energy_temporal) != seg_steps:
                        indices = np.linspace(0, len(energy_temporal)-1, seg_steps)
                        energy_resampled = np.interp(indices, np.arange(len(energy_temporal)),
                                                    energy_temporal)
                    else:
                        energy_resampled = energy_temporal[:seg_steps]

                    energy_norm = normalize_energy(energy_resampled)

                    start_idx = seg_idx * seg_steps
                    end_idx = start_idx + seg_steps
                    energy_full[start_idx:end_idx] = energy_norm

            I_input = rate_encode(energy_full, self.config.MAX_SPIKE_CURRENT,
                                 self.config.encoding_threshold)

            V, spikes = lif.simulate(I_input)

            V_all[:, n] = V
            spike_times_all.append(spikes)
            energy_inputs[:, n] = energy_full

            print(f"  Neuron {n+1} ({direction:10s}): {len(spikes)} spikes")
        
        # Step 5: Estimate flow
        print("\n[5/5] Estimating flow from SNN activity...")
        activity_estimator = ActivityEstimator(self.config, NUM_STEPS, DT)
        activity_rates = activity_estimator.estimate_activity(spike_times_all)
        
        flow = self.flow_estimator.estimate_flow(activity_rates)
        decision = self.flow_estimator.compute_decision_signal(activity_rates)
        
        spike_counts = [len(s) for s in spike_times_all]
        best_idx = np.argmax(spike_counts)
        detected_direction = direction_list[best_idx]
        
        print(f"  ✓ Detected: {detected_direction}")
        
        self.results = {
            'Iy_segments': Iy_segments, 
            'Ix_segments': Ix_segments,
            'frames_2d': frames_2d, 
            'gabor_results_y': gabor_results_y,
            'gabor_results_x': gabor_results_x, 
            'best_angles': best_angles,
            'detected_directions': detected_directions,
            'V_all': V_all, 
            'spike_times': spike_times_all,
            'spike_counts': spike_counts, 
            'energy_inputs': energy_inputs,
            'activity_rates': activity_rates, 
            'flow': flow,
            'decision': decision, 
            'detected_direction': detected_direction,
            'direction_list': direction_list,
            'time_params': {'T_MAX': T_MAX, 'DT': DT, 'NUM_STEPS': NUM_STEPS,
                          'seg_steps': seg_steps, 'seg_duration': seg_duration}
        }       
        
        print("\n" + "="*70)
        print("SNN PROCESSING COMPLETE")
        print("="*70 + "\n")
        
        return self.results

#%%
# ============================================================================
# COMPARATIVE VISUALIZATION (SNN vs NON-SNN)
# ============================================================================

class PipelineComparator:
    """Compare SNN and Non-SNN pipeline outputs with and without noise."""
    
    @staticmethod
    def plot_comprehensive_comparison(results_snn_clean, results_snn_noisy,
                                     results_nonsnn_clean, results_nonsnn_noisy, 
                                     ground_truth):
        """Compare all four conditions: SNN/NonSNN × Clean/Noisy."""
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        
        direction_list = results_snn_clean['direction_list']
        
        # 1. Accuracy comparison (if ground truth available)
        if ground_truth is not None and len(ground_truth) > 0:
            ax = fig.add_subplot(gs[0, :])
            
            def compute_accuracy(detected, gt):
                matches = [1 if d == g else 0 for d, g in zip(detected, gt)]
                return sum(matches) / len(gt) * 100
            
            acc_snn_clean = compute_accuracy(results_snn_clean['detected_directions'], ground_truth)
            acc_snn_noisy = compute_accuracy(results_snn_noisy['detected_directions'], ground_truth)
            acc_nonsnn_clean = compute_accuracy(results_nonsnn_clean['detected_directions'], ground_truth)
            acc_nonsnn_noisy = compute_accuracy(results_nonsnn_noisy['detected_directions'], ground_truth)
            
            categories = ['SNN\nClean', 'SNN\nNoisy', 'Non-SNN\nClean', 'Non-SNN\nNoisy']
            accuracies = [acc_snn_clean, acc_snn_noisy, acc_nonsnn_clean, acc_nonsnn_noisy]
            colors = ['skyblue', 'lightblue', 'lightcoral', 'lightsalmon']
            
            bars = ax.bar(categories, accuracies, color=colors, 
                         edgecolor='black', linewidth=2, alpha=0.8, width=0.6)
            ax.set_title('Overall Accuracy Comparison: SNN vs Non-SNN × Clean vs Noisy', 
                        fontweight='bold', fontsize=14)
            ax.set_ylabel('Accuracy (%)', fontsize=12)
            ax.set_ylim(0, 100)
            ax.grid(True, axis='y', alpha=0.3)
            
            for bar, acc in zip(bars, accuracies):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 2,
                       f'{acc:.1f}%', ha='center', va='bottom', 
                       fontweight='bold', fontsize=11)
            
            # Add comparison annotations
            ax.axhline(y=acc_snn_clean, xmin=0.1, xmax=0.35, 
                      color='skyblue', linestyle='--', alpha=0.5)
            ax.axhline(y=acc_nonsnn_clean, xmin=0.6, xmax=0.85, 
                      color='lightcoral', linestyle='--', alpha=0.5)
            
            print(f"\n📊 COMPREHENSIVE ACCURACY COMPARISON:")
            print(f"  SNN Clean:     {acc_snn_clean:.1f}%")
            print(f"  SNN Noisy:     {acc_snn_noisy:.1f}%  (degradation: {acc_snn_clean - acc_snn_noisy:.1f}%)")
            print(f"  Non-SNN Clean: {acc_nonsnn_clean:.1f}%")
            print(f"  Non-SNN Noisy: {acc_nonsnn_noisy:.1f}%  (degradation: {acc_nonsnn_clean - acc_nonsnn_noisy:.1f}%)")
            
            # Determine which is more robust
            snn_degradation = acc_snn_clean - acc_snn_noisy
            nonsnn_degradation = acc_nonsnn_clean - acc_nonsnn_noisy
            
            if snn_degradation < nonsnn_degradation:
                print(f"\n  🛡️  SNN pipeline is MORE ROBUST to noise!")
                print(f"     (degradation: {snn_degradation:.1f}% vs {nonsnn_degradation:.1f}%)")
            elif nonsnn_degradation < snn_degradation:
                print(f"\n  🛡️  Non-SNN pipeline is MORE ROBUST to noise!")
                print(f"     (degradation: {nonsnn_degradation:.1f}% vs {snn_degradation:.1f}%)")
            else:
                print(f"\n  ⚖️  Both pipelines equally affected by noise")
        else:
            ax = fig.add_subplot(gs[0, :])
            ax.text(0.5, 0.5, 'No Ground Truth Available',
                   ha='center', va='center', fontsize=14)
            ax.axis('off')
        
        # 2. SNN comparison (Clean vs Noisy)
        ax = fig.add_subplot(gs[1, 0])
        x = np.arange(8)
        width = 0.35
        
        bars1 = ax.bar(x - width/2, results_snn_clean['spike_counts'], width,
                      label='Clean', color='skyblue', edgecolor='black')
        bars2 = ax.bar(x + width/2, results_snn_noisy['spike_counts'], width,
                      label='Noisy', color='lightblue', edgecolor='black')
        
        ax.set_title('SNN Pipeline: Spike Counts (Clean vs Noisy)', 
                    fontweight='bold', fontsize=12)
        ax.set_ylabel('Spike Count')
        ax.set_xticks(x)
        ax.set_xticklabels(direction_list, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, axis='y', alpha=0.3)
        
        # 3. Non-SNN comparison (Clean vs Noisy)
        ax = fig.add_subplot(gs[1, 1])
        
        dirs_clean = list(results_nonsnn_clean['direction_energies'].keys())
        energies_clean = [results_nonsnn_clean['direction_energies'][d] for d in dirs_clean]
        energies_noisy = [results_nonsnn_noisy['direction_energies'][d] for d in dirs_clean]
        
        x = np.arange(len(dirs_clean))
        bars1 = ax.bar(x - width/2, energies_clean, width,
                      label='Clean', color='lightcoral', edgecolor='black')
        bars2 = ax.bar(x + width/2, energies_noisy, width,
                      label='Noisy', color='lightsalmon', edgecolor='black')
        
        ax.set_title('Non-SNN Pipeline: Direction Energies (Clean vs Noisy)', 
                    fontweight='bold', fontsize=12)
        ax.set_ylabel('Total Energy')
        ax.set_xticks(x)
        ax.set_xticklabels(dirs_clean, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, axis='y', alpha=0.3)
        
        # 4. Per-segment detection matrix - SNN
        ax = fig.add_subplot(gs[2, 0])
        
        num_segments = len(results_snn_clean['detected_directions'])
        detection_matrix_snn = np.zeros((2, num_segments))
        
        dir_to_num = {d: i for i, d in enumerate(direction_list + ['STATIC'])}
        
        for i, d in enumerate(results_snn_clean['detected_directions']):
            detection_matrix_snn[0, i] = dir_to_num.get(d, 8)
        for i, d in enumerate(results_snn_noisy['detected_directions']):
            detection_matrix_snn[1, i] = dir_to_num.get(d, 8)
        
        im = ax.imshow(detection_matrix_snn, aspect='auto', cmap='tab10', vmin=0, vmax=8)
        ax.set_title('SNN: Per-Segment Detections', fontweight='bold', fontsize=12)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['Clean', 'Noisy'])
        ax.set_xlabel('Segment')
        ax.set_xticks(range(num_segments))
        ax.set_xticklabels([f'S{i+1}' for i in range(num_segments)])
        
        cbar = plt.colorbar(im, ax=ax, ticks=range(9))
        cbar.set_ticklabels(direction_list + ['STATIC'])
        
        # 5. Per-segment detection matrix - Non-SNN
        ax = fig.add_subplot(gs[2, 1])
        
        detection_matrix_nonsnn = np.zeros((2, num_segments))
        
        for i, d in enumerate(results_nonsnn_clean['detected_directions']):
            detection_matrix_nonsnn[0, i] = dir_to_num.get(d, 8)
        for i, d in enumerate(results_nonsnn_noisy['detected_directions']):
            detection_matrix_nonsnn[1, i] = dir_to_num.get(d, 8)
        
        im = ax.imshow(detection_matrix_nonsnn, aspect='auto', cmap='tab10', vmin=0, vmax=8)
        ax.set_title('Non-SNN: Per-Segment Detections', fontweight='bold', fontsize=12)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['Clean', 'Noisy'])
        ax.set_xlabel('Segment')
        ax.set_xticks(range(num_segments))
        ax.set_xticklabels([f'S{i+1}' for i in range(num_segments)])
        
        cbar = plt.colorbar(im, ax=ax, ticks=range(9))
        cbar.set_ticklabels(direction_list + ['STATIC'])
        
        # plt.savefig('/mnt/user-data/outputs/comprehensive_comparison.png', dpi=150, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def plot_robustness_analysis(results_snn_clean, results_snn_noisy,
                                 results_nonsnn_clean, results_nonsnn_noisy):
        """Analyze noise robustness of both pipelines."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        
        direction_list = results_snn_clean['direction_list']
        
        # 1. SNN: Energy inputs comparison
        ax = axes[0, 0]
        time_params = results_snn_clean['time_params']
        time_ms = np.arange(time_params['NUM_STEPS']) * time_params['DT'] * 1000
        
        # Plot mean energy across all neurons
        mean_energy_clean = results_snn_clean['energy_inputs'].mean(axis=1)
        mean_energy_noisy = results_snn_noisy['energy_inputs'].mean(axis=1)
        
        ax.plot(time_ms, mean_energy_clean, label='Clean', color='blue', linewidth=2, alpha=0.7)
        ax.plot(time_ms, mean_energy_noisy, label='Noisy', color='red', linewidth=2, alpha=0.7)
        ax.set_title('SNN: Mean Energy Input (Clean vs Noisy)', fontweight='bold')
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Mean Normalized Energy')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. SNN: Spike count changes
        ax = axes[0, 1]
        spike_clean = np.array(results_snn_clean['spike_counts'])
        spike_noisy = np.array(results_snn_noisy['spike_counts'])
        spike_diff = spike_noisy - spike_clean
        
        bars = ax.bar(direction_list, spike_diff, 
                     color=['green' if d > 0 else 'red' for d in spike_diff],
                     edgecolor='black', alpha=0.7)
        ax.axhline(0, color='black', linewidth=1)
        ax.set_title('SNN: Spike Count Change due to Noise', fontweight='bold')
        ax.set_ylabel('Spike Count Difference (Noisy - Clean)')
        ax.set_xticklabels(direction_list, rotation=45, ha='right')
        ax.grid(True, axis='y', alpha=0.3)
        
        for bar, diff in zip(bars, spike_diff):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{diff:+d}', ha='center', 
                   va='bottom' if diff > 0 else 'top', fontsize=9)
        
        # 3. Non-SNN: Energy changes
        ax = axes[1, 0]
        dirs = list(results_nonsnn_clean['direction_energies'].keys())
        energy_clean = np.array([results_nonsnn_clean['direction_energies'][d] for d in dirs])
        energy_noisy = np.array([results_nonsnn_noisy['direction_energies'][d] for d in dirs])
        
        # Relative change
        with np.errstate(divide='ignore', invalid='ignore'):
            relative_change = (energy_noisy - energy_clean) / (energy_clean + 1e-10) * 100
            relative_change = np.nan_to_num(relative_change, nan=0.0)
        
        bars = ax.bar(dirs, relative_change,
                     color=['green' if r > 0 else 'red' for r in relative_change],
                     edgecolor='black', alpha=0.7)
        ax.axhline(0, color='black', linewidth=1)
        ax.set_title('Non-SNN: Energy Relative Change due to Noise', fontweight='bold')
        ax.set_ylabel('Relative Change (%)')
        ax.set_xticklabels(dirs, rotation=45, ha='right')
        ax.grid(True, axis='y', alpha=0.3)
        
        for bar, change in zip(bars, relative_change):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{change:+.1f}%', ha='center', 
                   va='bottom' if change > 0 else 'top', fontsize=8)
        
        # 4. Consistency score
        ax = axes[1, 1]
        
        # Calculate agreement between clean and noisy for each pipeline
        def calc_agreement(clean_dirs, noisy_dirs):
            return sum(c == n for c, n in zip(clean_dirs, noisy_dirs)) / len(clean_dirs) * 100
        
        snn_agreement = calc_agreement(results_snn_clean['detected_directions'],
                                      results_snn_noisy['detected_directions'])
        nonsnn_agreement = calc_agreement(results_nonsnn_clean['detected_directions'],
                                         results_nonsnn_noisy['detected_directions'])
        
        categories = ['SNN Pipeline', 'Non-SNN Pipeline']
        agreements = [snn_agreement, nonsnn_agreement]
        colors_bar = ['skyblue', 'lightcoral']
        
        bars = ax.bar(categories, agreements, color=colors_bar, 
                     edgecolor='black', linewidth=2, alpha=0.8)
        ax.set_title('Pipeline Consistency: Clean vs Noisy', fontweight='bold', fontsize=12)
        ax.set_ylabel('Agreement (%)')
        ax.set_ylim(0, 100)
        ax.grid(True, axis='y', alpha=0.3)
        
        for bar, agree in zip(bars, agreements):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 2,
                   f'{agree:.1f}%', ha='center', va='bottom', 
                   fontweight='bold', fontsize=12)
        
        # Add interpretation text
        if snn_agreement > nonsnn_agreement:
            winner = "SNN"
            diff = snn_agreement - nonsnn_agreement
        else:
            winner = "Non-SNN"
            diff = nonsnn_agreement - snn_agreement
        
        ax.text(0.5, -0.15, f'{winner} pipeline is {diff:.1f}% more consistent with noise',
               ha='center', va='top', transform=ax.transAxes,
               fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        # plt.savefig('/mnt/user-data/outputs/robustness_analysis.png', dpi=150)
        plt.show()
        
        print(f"\n🔍 ROBUSTNESS ANALYSIS:")
        print(f"  SNN Pipeline Consistency:     {snn_agreement:.1f}%")
        print(f"  Non-SNN Pipeline Consistency: {nonsnn_agreement:.1f}%")
        
    @staticmethod
    def print_comprehensive_summary(results_snn_clean, results_snn_noisy,
                                   results_nonsnn_clean, results_nonsnn_noisy, 
                                   ground_truth):
        """Print comprehensive comparison summary."""
        print("\n" + "="*80)
        print("COMPREHENSIVE PIPELINE COMPARISON SUMMARY")
        print("="*80)
        
        print("\n🔷 SNN PIPELINE:")
        print("  Clean Data:")
        print(f"    Detected: {results_snn_clean['detected_direction']}")
        print(f"    Segments: {results_snn_clean['detected_directions']}")
        print(f"    Spikes:   {results_snn_clean['spike_counts']}")
        
        print("\n  Noisy Data:")
        print(f"    Detected: {results_snn_noisy['detected_direction']}")
        print(f"    Segments: {results_snn_noisy['detected_directions']}")
        print(f"    Spikes:   {results_snn_noisy['spike_counts']}")
        
        print("\n🔷 NON-SNN PIPELINE:")
        print("  Clean Data:")
        print(f"    Detected: {results_nonsnn_clean['detected_direction']}")
        print(f"    Segments: {results_nonsnn_clean['detected_directions']}")
        
        print("\n  Noisy Data:")
        print(f"    Detected: {results_nonsnn_noisy['detected_direction']}")
        print(f"    Segments: {results_nonsnn_noisy['detected_directions']}")
        
        if ground_truth is not None and len(ground_truth) > 0:
            print("\n📊 GROUND TRUTH:")
            print(f"  {ground_truth}")
        
        print("\n" + "="*80 + "\n")

#%%
# ============================================================================
# MAIN COMPARISON
# ============================================================================

def main():
    """Main execution with SNN vs Non-SNN comparison including noise."""
    np.random.seed(42)
    
    config = Config(
        num_segments=11,
        image_t_size=400,
        nominal_speed=1.0,
        encoding_threshold=0.05
    )

    FILE_PATH = "/media/doha/Extreme SSD/Doha/Phd/Project/Event-flow/code/event_flow-main-main/Creat_synthetic_data/all_events_128_4pxperframe_bar_8directions_training_format/events_bar_8directions_training.h5"
    
    print("="*80)
    print("COMPREHENSIVE COMPARISON: SNN vs NON-SNN × CLEAN vs NOISY")
    print("="*80)
    
    # Load clean data
    print("\n[1/6] Loading clean event data...")
    result = EventDataLoader.load_from_h5(FILE_PATH, duration_fraction=1.0)
    
    if len(result) == 7:
        ts, xs, ys, ps, resolution, duration, ground_truth = result
    else:
        ts, xs, ys, ps, resolution, duration = result
        ground_truth = None
    
    if ground_truth is None:
        ground_truth = ['UP', 'DOWN', 'STATIC', 'LEFT', 'RIGHT', 'STATIC', 
                       'UP_LEFT', 'DOWN_RIGHT', 'STATIC', 'UP_RIGHT', 'DOWN_LEFT']
        print(f"ℹ️  Using default ground truth: {ground_truth}")
    
    print(f"Loaded {len(ts)} events from {resolution} over {duration:.3f}s")
    EventDataLoader.validate_data(ts, xs, ys, ps, resolution)
    
    # Add noise
    print("\n[2/6] Adding noise to event data...")
    ts_noisy, xs_noisy, ys_noisy, ps_noisy = NoiseInjector.add_combined_noise(
        ts, xs, ys, ps, resolution, 
        spatial_ratio=0.2,  # 20% spatial noise
        jitter_std=1e-5     # temporal jitter
    )
    
    EventDataLoader.validate_data(ts_noisy, xs_noisy, ys_noisy, ps_noisy, resolution)
    
    # Visualize noise impact
    NoiseInjector.visualize_noise_impact(ts, xs, ys, ts_noisy, xs_noisy, ys_noisy, resolution)
    
    # Process with Non-SNN pipeline - CLEAN
    print("\n[3/6] Processing with NON-SNN Pipeline (CLEAN)...")
    print("="*80)
    estimator_nonsnn_clean = NonSNNFlowEstimator(config)
    results_nonsnn_clean = estimator_nonsnn_clean.process(ts, xs, ys, ps, resolution)
    
    # Process with Non-SNN pipeline - NOISY
    print("\n[4/6] Processing with NON-SNN Pipeline (NOISY)...")
    print("="*80)
    estimator_nonsnn_noisy = NonSNNFlowEstimator(config)
    results_nonsnn_noisy = estimator_nonsnn_noisy.process(ts_noisy, xs_noisy, ys_noisy, ps_noisy, resolution)
    
    # Process with SNN pipeline - CLEAN
    print("\n[5/6] Processing with SNN Pipeline (CLEAN)...")
    print("="*80)
    estimator_snn_clean = SNNFlowEstimator(config)
    results_snn_clean = estimator_snn_clean.process(ts, xs, ys, ps, resolution)
    
    # Process with SNN pipeline - NOISY
    print("\n[6/6] Processing with SNN Pipeline (NOISY)...")
    print("="*80)
    estimator_snn_noisy = SNNFlowEstimator(config)
    results_snn_noisy = estimator_snn_noisy.process(ts_noisy, xs_noisy, ys_noisy, ps_noisy, resolution)
    
    # Add threshold to SNN results for visualization
    results_snn_clean['V_threshold'] = config.V_THRESHOLD * 1000  # Convert to mV
    results_snn_noisy['V_threshold'] = config.V_THRESHOLD * 1000
    
    # Generate comprehensive visualizations
    print("\n" + "="*80)
    print("GENERATING COMPREHENSIVE VISUALIZATIONS")
    print("="*80 + "\n")
    
    PipelineComparator.plot_comprehensive_comparison(
        results_snn_clean, results_snn_noisy,
        results_nonsnn_clean, results_nonsnn_noisy,
        ground_truth
    )
    
    PipelineComparator.plot_robustness_analysis(
        results_snn_clean, results_snn_noisy,
        results_nonsnn_clean, results_nonsnn_noisy
    )
    
    PipelineComparator.print_comprehensive_summary(
        results_snn_clean, results_snn_noisy,
        results_nonsnn_clean, results_nonsnn_noisy,
        ground_truth
    )
    
    print("\n" + "="*80)
    print("All visualizations saved to /mnt/user-data/outputs/")
    print("Files generated:")
    print("  - noise_impact_visualization.png")
    print("  - comprehensive_comparison.png")
    print("  - robustness_analysis.png")
    print("="*80 + "\n")
    
    return {
        'snn_clean': results_snn_clean,
        'snn_noisy': results_snn_noisy,
        'nonsnn_clean': results_nonsnn_clean,
        'nonsnn_noisy': results_nonsnn_noisy
    }


if __name__ == "__main__":
    results = main()
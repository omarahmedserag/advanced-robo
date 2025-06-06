import numpy as np
import matplotlib.pyplot as plt
import os
from pydmps.dmp import DMPs
from sklearn.decomposition import PCA
from scipy.interpolate import interp1d

class DMPs_discrete(DMPs):
    """An implementation of discrete DMPs"""
    def __init__(self, **kwargs):
        # Convert scalar ay and by to arrays if necessary
        if 'ay' in kwargs and not isinstance(kwargs['ay'], (list, np.ndarray)):
            kwargs['ay'] = np.full(kwargs.get('n_dmps', 1), kwargs['ay'])
        if 'by' in kwargs and not isinstance(kwargs['by'], (list, np.ndarray)):
            kwargs['by'] = np.full(kwargs.get('n_dmps', 1), kwargs['by'])
        super(DMPs_discrete, self).__init__(pattern="discrete", **kwargs)
        self.gen_centers()
        self.h = np.ones(self.n_bfs) * self.n_bfs ** 1.5 / self.c / self.cs.ax
        self.check_offset()

    def gen_centers(self):
        des_c = np.linspace(0, self.cs.run_time, self.n_bfs)
        self.c = np.ones(len(des_c))
        for n in range(len(des_c)):
            self.c[n] = np.exp(-self.cs.ax * des_c[n])

    def gen_front_term(self, x, dmp_num):
        return x * (self.goal[dmp_num] - self.y0[dmp_num])

    def gen_goal(self, y_des):
        return np.copy(y_des[:, -1])

    def gen_psi(self, x):
        if isinstance(x, np.ndarray):
            x = x[:, None]
        return np.exp(-self.h * (x - self.c) ** 2)

    def gen_weights(self, f_target):
        x_track = self.cs.rollout()
        psi_track = self.gen_psi(x_track)
        self.w = np.zeros((self.n_dmps, self.n_bfs))
        for d in range(self.n_dmps):
            k = self.goal[d] - self.y0[d]
            for b in range(self.n_bfs):
                numer = np.sum(x_track * psi_track[:, b] * f_target[:, d])
                denom = np.sum(x_track ** 2 * psi_track[:, b])
                self.w[d, b] = numer / denom
                if abs(k) > 1e-5:
                    self.w[d, b] /= k
        self.w = np.nan_to_num(self.w)

# Define paths
script_dir = r"/workspaces/CMP9764-Advanced-Robotics/CMP9764 Advanced Robotics"

csv_file = r"/workspaces/CMP9764-Advanced-Robotics/CMP9764 Advanced Robotics/WShape.csv"

# Verify file existence
if not os.path.isfile(csv_file):
    print(f"Error: '{csv_file}' not found.")
    exit(1)

# Load and inspect data
try:
    data_raw = np.loadtxt(csv_file, delimiter=',')
    print("Raw data shape:", data_raw.shape)
except Exception as e:
    print(f"Error loading '{csv_file}': {e}")
    exit(1)

# Validate data
if data_raw.ndim != 2 or data_raw.shape[0] < 2:
    print("Error: CSV data must be 2D with at least 2 time steps.")
    exit(1)

# Plot raw data for inspection (plot as x vs y if 2D)
if data_raw.shape[0] == 2:  # If rows are x, y (features, timesteps)
    plt.figure(figsize=(8, 8))
    plt.plot(data_raw[0], data_raw[1], 'r-', label='Raw Data (x vs y)')
    plt.title("Raw Demonstration Data (C-Shape)")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.axis('equal')
else:
    plt.figure(figsize=(10, 4))
    for i in range(min(5, data_raw.shape[1])):
        plt.plot(data_raw[:, i], label=f'Feature {i+1}')
    plt.title("Raw Demonstration Data")
    plt.legend()
plt.savefig(os.path.join(script_dir, "raw_data_plot.png"))
plt.close()

# Adjust data based on shape
if data_raw.shape[0] == 2:  # If shape is (features, timesteps), e.g., (2, 150)
    data = data_raw  # Already in correct format: (2, timesteps)
else:
    # If shape is (timesteps, features), e.g., (150, 2)
    data = data_raw.T
print("Data shape after adjustment:", data.shape)

# Normalize data
data_normalized = np.zeros_like(data)
for i in range(data.shape[0]):
    min_val, max_val = data[i].min(), data[i].max()
    if max_val > min_val:
        data_normalized[i] = (data[i] - min_val) / (max_val - min_val)
    else:
        data_normalized[i] = data[i]
data = data_normalized

# Optional: Reduce dimensionality with PCA
n_dmps_desired = 2  # Set to expected DOFs (e.g., 2 for x-y)
if data.shape[0] != n_dmps_desired:
    print(f"Warning: Expected {n_dmps_desired} dimensions, got {data.shape[0]}. Applying PCA.")
    pca = PCA(n_components=n_dmps_desired)
    data = pca.fit_transform(data.T).T
    print("PCA-reduced data shape:", data.shape)

# Resample data to fixed time steps
time_steps_desired = 100
t_old = np.linspace(0, 1, data.shape[1])
t_new = np.linspace(0, 1, time_steps_desired)
data_resampled = np.zeros((data.shape[0], time_steps_desired))
for i in range(data.shape[0]):
    interp_kind = 'cubic' if data.shape[1] >= 4 else 'linear'
    interpolator = interp1d(t_old, data[i], kind=interp_kind)
    data_resampled[i] = interpolator(t_new)
data = data_resampled
time_steps = time_steps_desired
dt = 1.0 / time_steps

# Set DMP parameters
n_dmps = data.shape[0]
print("Number of DMPs:", n_dmps)

# Test a single DMP for debugging
dmp = DMPs_discrete(n_dmps=n_dmps, n_bfs=10, dt=dt)
dmp.imitate_path(y_des=data)
y_track, _, _ = dmp.rollout()
plt.figure(figsize=(8, 8))
plt.plot(data[0], data[1], 'r--', label='Demonstration')
plt.plot(y_track[:, 0], y_track[:, 1], 'b', label='DMP')
plt.title("Test DMP Trajectory")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.axis('equal')
plt.savefig(os.path.join(script_dir, "test_dmp.png"))
plt.close()

# Evaluate DMPs for varying n_bfs
n_bfs_min = 5
n_bfs_max = 100
n_bfs_step = 5
n_bfs_range = range(n_bfs_min, n_bfs_max + 1, n_bfs_step)
n_bfs_count = len(n_bfs_range)
mse_list = np.zeros(n_bfs_count)
aic_list = np.zeros(n_bfs_count)
bic_list = np.zeros(n_bfs_count)
n_bfs_values = np.array(list(n_bfs_range))

for i, n_bfs in enumerate(n_bfs_range):
    dmp = DMPs_discrete(n_dmps=n_dmps, n_bfs=n_bfs, dt=dt)
    dmp.imitate_path(y_des=data)
    y_track, _, _ = dmp.rollout()
    mse = np.mean((data.T - y_track) ** 2)
    mse_list[i] = mse
    k = n_bfs * n_dmps
    n = data.size
    log_likelihood = -0.5 * n * np.log(2 * np.pi * mse)
    aic_list[i] = 2 * k - 2 * log_likelihood
    bic_list[i] = np.log(n) * k - 2 * log_likelihood

# Best number of RBFs by AIC and BIC
best_idx_aic = np.argmin(aic_list)
best_idx_bic = np.argmin(bic_list)
best_n_bfs_aic = n_bfs_values[best_idx_aic]
best_n_bfs_bic = n_bfs_values[best_idx_bic]

print(f"\nBest number of RBFs based on AIC: {best_n_bfs_aic}")
print(f"Best number of RBFs based on BIC: {best_n_bfs_bic}")
print(f"MSE at AIC-optimal RBFs: {mse_list[best_idx_aic]:.6f}")
print(f"MSE at BIC-optimal RBFs: {mse_list[best_idx_bic]:.6f}")

# Sweep ay and by from 1 to 50, compute MSE, distance to target, and distance to trajectory
print("\nSweeping ay and by values from 1 to 50...")
ay_range = np.arange(1, 51)
by_range = np.arange(1, 51)
mse_grid = np.full((len(ay_range), len(by_range)), np.nan)
dist_grid = np.full((len(ay_range), len(by_range)), np.nan)  # Distance to target
traj_dist_grid = np.full((len(ay_range), len(by_range)), np.nan)  # Distance to trajectory

for i, ay in enumerate(ay_range):
    for j, by in enumerate(by_range):
        try:
            dmp = DMPs_discrete(n_dmps=n_dmps, n_bfs=best_n_bfs_aic, dt=dt, ay=ay, by=by)
            dmp.imitate_path(y_des=data)
            y_track, _, _ = dmp.rollout()
            if np.any(np.isnan(y_track)) or np.any(np.isinf(y_track)):
                raise ValueError("Invalid DMP output (NaN or Inf)")
            # Compute MSE
            mse = np.mean((data.T - y_track) ** 2)
            if np.isnan(mse) or np.isinf(mse):
                raise ValueError("Invalid MSE")
            mse_grid[i, j] = mse
            # Compute distance to target (Euclidean distance between final position and goal)
            final_position = y_track[-1, :]
            target = dmp.goal
            distance_to_target = np.sqrt(np.sum((final_position - target) ** 2))
            dist_grid[i, j] = distance_to_target
            # Compute distance to trajectory (average point-wise Euclidean distance)
            pointwise_distances = np.sqrt(np.sum((y_track - data.T) ** 2, axis=1))
            distance_to_trajectory = np.mean(pointwise_distances)
            traj_dist_grid[i, j] = distance_to_trajectory
        except Exception as e:
            print(f"Error for ay={ay}, by={by}: {e}")
            mse_grid[i, j] = np.nan
            dist_grid[i, j] = np.nan
            traj_dist_grid[i, j] = np.nan

# Check if grids contain valid values
if np.all(np.isnan(mse_grid)):
    print("Warning: All MSE values are NaN. Using default ay=25, by=25.")
    best_ay_mse = 25
    best_by_mse = 25
    best_mse = float('inf')
else:
    # Identify best combination by MSE
    best_idx_mse = np.unravel_index(np.nanargmin(mse_grid), mse_grid.shape)
    best_ay_mse = ay_range[best_idx_mse[0]]
    best_by_mse = by_range[best_idx_mse[1]]
    best_mse = mse_grid[best_idx_mse]
    print(f"Best (ay, by) by MSE: ({best_ay_mse}, {best_by_mse}) with MSE: {best_mse:.6f}")

if np.all(np.isnan(dist_grid)):
    print("Warning: All distance to target values are NaN. Using default ay=25, by=25.")
    best_ay_dist = 25
    best_by_dist = 25
    best_dist = float('inf')
else:
    # Identify best combination by distance to target
    best_idx_dist = np.unravel_index(np.nanargmin(dist_grid), dist_grid.shape)
    best_ay_dist = ay_range[best_idx_dist[0]]
    best_by_dist = by_range[best_idx_dist[1]]
    best_dist = dist_grid[best_idx_dist]
    print(f"Best (ay, by) by Distance to Target: ({best_ay_dist}, {best_by_dist}) with Distance: {best_dist:.6f}")

if np.all(np.isnan(traj_dist_grid)):
    print("Warning: All distance to trajectory values are NaN. Using default ay=25, by=25.")
    best_ay_traj_dist = 25
    best_by_traj_dist = 25
    best_traj_dist = float('inf')
else:
    # Identify best combination by distance to trajectory
    best_idx_traj_dist = np.unravel_index(np.nanargmin(traj_dist_grid), traj_dist_grid.shape)
    best_ay_traj_dist = ay_range[best_idx_traj_dist[0]]
    best_by_traj_dist = by_range[best_idx_traj_dist[1]]
    best_traj_dist = traj_dist_grid[best_idx_traj_dist]
    print(f"Best (ay, by) by Distance to Trajectory: ({best_ay_traj_dist}, {best_by_traj_dist}) with Distance: {best_traj_dist:.6f}")

# Print MSE, Distance to Target, and Distance to Trajectory for key points
print("\nMetrics around the best points:")
points_to_check = [
    (best_ay_mse, best_by_mse),  # Best by MSE
    (best_ay_mse-1, best_by_mse), (best_ay_mse+1, best_by_mse),
    (best_ay_mse, best_by_mse-1), (best_ay_mse, best_by_mse+1),
    (best_ay_dist, best_by_dist),  # Best by Distance to Target
    (best_ay_dist-1, best_by_dist), (best_ay_dist+1, best_by_dist),
    (best_ay_dist, best_by_dist-1), (best_ay_dist, best_by_dist+1),
    (best_ay_traj_dist, best_by_traj_dist),  # Best by Distance to Trajectory
    (best_ay_traj_dist-1, best_by_traj_dist), (best_ay_traj_dist+1, best_by_traj_dist),
    (best_ay_traj_dist, best_by_traj_dist-1), (best_ay_traj_dist, best_by_traj_dist+1),
    (15, 1)  # Check the previously optimal point (15, 1)
]
for ay_val, by_val in points_to_check:
    if 1 <= ay_val <= 50 and 1 <= by_val <= 50:
        ay_idx = int(ay_val - 1)
        by_idx = int(by_val - 1)
        mse_val = mse_grid[ay_idx, by_idx]
        dist_val = dist_grid[ay_idx, by_idx]
        traj_dist_val = traj_dist_grid[ay_idx, by_idx]
        print(f"ay={ay_val}, by={by_val}: MSE={mse_val:.6f}, Distance to Target={dist_val:.6f}, Distance to Trajectory={traj_dist_val:.6f}")

# Plot MSE as a contour plot
plt.figure(figsize=(8, 6))
contours = plt.contourf(by_range, ay_range, mse_grid, levels=20, cmap='viridis')
plt.colorbar(contours, label='MSE')
plt.title("MSE Contour Plot across ay and by")
plt.xlabel("by")
plt.ylabel("ay")
plt.tight_layout()
plt.savefig(os.path.join(script_dir, "ay_by_mse_contour.png"))
plt.close()

# Plot Distance to Target as a contour plot
plt.figure(figsize=(8, 6))
contours = plt.contourf(by_range, ay_range, dist_grid, levels=20, cmap='viridis')
plt.colorbar(contours, label='Distance to Target')
plt.title("Distance to Target Contour Plot across ay and by")
plt.xlabel("by")
plt.ylabel("ay")
plt.tight_layout()
plt.savefig(os.path.join(script_dir, "ay_by_dist_contour.png"))
plt.close()

# Plot Distance to Trajectory as a contour plot
plt.figure(figsize=(8, 6))
contours = plt.contourf(by_range, ay_range, traj_dist_grid, levels=20, cmap='viridis')
plt.colorbar(contours, label='Distance to Trajectory')
plt.title("Distance to Trajectory Contour Plot across ay and by")
plt.xlabel("by")
plt.ylabel("ay")
plt.tight_layout()
plt.savefig(os.path.join(script_dir, "ay_by_traj_dist_contour.png"))
plt.close()

# Final model with best ay and by based on MSE (for AIC plot)
dmp_aic = DMPs_discrete(n_dmps=n_dmps, n_bfs=best_n_bfs_aic, dt=dt, ay=best_ay_mse, by=best_by_mse)
dmp_aic.imitate_path(y_des=data)
y_track_aic, _, _ = dmp_aic.rollout()

# Final model with best ay and by based on MSE (for BIC plot)
dmp_bic = DMPs_discrete(n_dmps=n_dmps, n_bfs=best_n_bfs_bic, dt=dt, ay=best_ay_mse, by=best_by_mse)
dmp_bic.imitate_path(y_des=data)
y_track_bic, _, _ = dmp_bic.rollout()

# Plot trajectory comparison (AIC) in 2D
plt.figure(figsize=(8, 8))
plt.plot(data[0], data[1], 'r--', label='Demonstration')
plt.plot(y_track_aic[:, 0], y_track_aic[:, 1], 'b', label='DMP (AIC-optimal)')
plt.title("C-Shape Trajectory (AIC-optimal)")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.axis('equal')
plt.savefig(os.path.join(script_dir, "trajectory_comparison_aic.png"))
plt.close()

# Plot trajectory comparison (BIC) in 2D
plt.figure(figsize=(8, 8))
plt.plot(data[0], data[1], 'r--', label='Demonstration')
plt.plot(y_track_bic[:, 0], y_track_bic[:, 1], 'g', label='DMP (BIC-optimal)')
plt.title("C-Shape Trajectory (BIC-optimal)")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.axis('equal')
plt.savefig(os.path.join(script_dir, "trajectory_comparison_bic.png"))
plt.close()

# Plot Distance to Trajectory and Point-wise Squared Error over time for AIC and BIC
fig, ax1 = plt.subplots(figsize=(10, 6))
timesteps = np.arange(time_steps)

# Primary axis: Distance to Trajectory
# Compute point-wise distances for AIC and BIC
distances_aic = np.sqrt(np.sum((y_track_aic - data.T) ** 2, axis=1))
distances_bic = np.sqrt(np.sum((y_track_bic - data.T) ** 2, axis=1))
# Plot Distance to Trajectory
ax1.plot(timesteps, distances_aic, 'b-', label='Distance to Trajectory (AIC)')
ax1.plot(timesteps, distances_bic, 'g-', label='Distance to Trajectory (BIC)')
# Add demonstration baseline (distance = 0)
ax1.plot(timesteps, np.zeros_like(timesteps), 'r--', label='Demonstration (Ideal)')
ax1.set_xlabel("Timestep")
ax1.set_ylabel("Distance to Trajectory", color='b')
ax1.tick_params(axis='y', labelcolor='b')
ax1.grid(True)

# Secondary axis: Point-wise Squared Error (contributes to MSE)
ax2 = ax1.twinx()
# Compute point-wise squared errors for AIC and BIC
squared_errors_aic = np.sum((y_track_aic - data.T) ** 2, axis=1)
squared_errors_bic = np.sum((y_track_bic - data.T) ** 2, axis=1)
# Plot Point-wise Squared Errors
ax2.plot(timesteps, squared_errors_aic, 'b--', label='Point-wise Squared Error (AIC)')
ax2.plot(timesteps, squared_errors_bic, 'g--', label='Point-wise Squared Error (BIC)')
ax2.set_ylabel("Point-wise Squared Error", color='g')
ax2.tick_params(axis='y', labelcolor='g')

# Combine legends from both axes
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

plt.title("Distance to Trajectory and Point-wise Squared Error (AIC vs BIC)")
plt.tight_layout()
plt.savefig(os.path.join(script_dir, "distance_to_trajectory_aic_bic.png"))
plt.close()

# Print average Distance to Trajectory and MSE for AIC and BIC
avg_dist_aic = np.mean(distances_aic)
avg_dist_bic = np.mean(distances_bic)
mse_aic = np.mean(squared_errors_aic)
mse_bic = np.mean(squared_errors_bic)
print(f"\nAverage Distance to Trajectory for AIC-optimal: {avg_dist_aic:.6f}")
print(f"Average Distance to Trajectory for BIC-optimal: {avg_dist_bic:.6f}")
print(f"MSE for AIC-optimal: {mse_aic:.6f}")
print(f"MSE for BIC-optimal: {mse_bic:.6f}")

# Plot MSE, AIC, and BIC for n_bfs
plt.figure(figsize=(15, 4))
plt.subplot(1, 3, 1)
plt.plot(n_bfs_values, mse_list, 'bo-', markersize=4)
plt.title("MSE vs Number of RBFs")
plt.xlabel("n_bfs")
plt.ylabel("Mean Squared Error")
plt.subplot(1, 3, 2)
plt.plot(n_bfs_values, aic_list, 'ro-', markersize=4)
plt.title("AIC vs Number of RBFs")
plt.xlabel("n_bfs")
plt.ylabel("Akaike Information Criterion")
plt.subplot(1, 3, 3)
plt.plot(n_bfs_values, bic_list, 'go-', markersize=4)
plt.title("BIC vs Number of RBFs")
plt.xlabel("n_bfs")
plt.ylabel("Bayesian Information Criterion")
plt.tight_layout()
plt.savefig(os.path.join(script_dir, "rbf_metrics.png"))
plt.close()
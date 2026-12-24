import random
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import time
from collections import deque
import warnings

# Suppress warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

# ==================== ENVIRONMENT SETUP ====================
env = gym.make('Taxi-v3', render_mode='ansi')

# Hyperparameters
GAMMA = 0.99
EPSILON_MIN = 0.01
TEMPERATURE_MIN = 0.1
NUM_EPISODES = 80000
MAX_STEPS = 200
MAX_STEPS_TEST = 50
REPLAY_BUFFER_SIZE = 1000  # For prioritized experience replay
ACTION_NOISE_PROB = 0.05  # For robustness testing

# Agent-specific hyperparameters
AGENT_HYPERPARAMS = {
    "Standard": {"ALPHA_INITIAL": 0.5, "EPSILON_INITIAL": 0.3, "ALPHA_DECAY": 0.7},
    "IRL": {"ALPHA_INITIAL": 0.4, "EPSILON_INITIAL": 0.25, "ALPHA_DECAY": 0.5},  # Slower alpha decay for noisier rewards
    "SPARC": {"ALPHA_INITIAL": 0.5, "EPSILON_INITIAL": 0.4, "ALPHA_DECAY": 0.7}  # Higher exploration
}

# ==================== UTILITY FUNCTIONS ====================
def decode_state(state):
    taxi_row, taxi_col, passenger_loc, dest_loc = env.unwrapped.decode(state)
    passenger_locations = ['R', 'G', 'Y', 'B', 'In taxi']
    dest_locations = ['R', 'G', 'Y', 'B']
    return {
        'taxi_row': taxi_row,
        'taxi_col': taxi_col,
        'passenger': passenger_locations[passenger_loc],
        'destination': dest_locations[dest_loc],
        'passenger_idx': passenger_loc,
        'dest_idx': dest_loc
    }

def manhattan_distance(start_row, start_col, target_row, target_col):
    return abs(start_row - target_row) + abs(start_col - target_col)

def shortest_path_distance(start_row, start_col, target_row, target_col):
    walls = [(0,1,0,2), (0,2,0,3), (3,1,3,2), (3,2,3,3), (4,1,4,2), (4,2,4,3)]
    queue = deque([(start_row, start_col, 0)])
    visited = set([(start_row, start_col)])
    
    while queue:
        row, col, dist = queue.popleft()
        if row == target_row and col == target_col:
            return dist
        
        for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
            nr, nc = row + dr, col + dc
            if 0 <= nr < 5 and 0 <= nc < 5 and (nr, nc) not in visited:
                wall_exists = False
                for w1, w2, w3, w4 in walls:
                    if (min(row, nr), min(col, nc), max(row, nr), max(col, nc)) == (w1, w2, w3, w4):
                        wall_exists = True
                        break
                if not wall_exists:
                    queue.append((nr, nc, dist + 1))
                    visited.add((nr, nc))
    
    return 10


def evaluate_action(state, action, prev_states):
    state_info = decode_state(state)
    taxi_row, taxi_col = state_info['taxi_row'], state_info['taxi_col']
    
    # Detect looping behavior (state revisited in last 5 steps)
    # Handle case when prev_states is empty
    is_looping = len(prev_states) > 0 and (taxi_row, taxi_col) in list(prev_states)[-5:]
    looping_penalty = -0.5 if is_looping else 0.0
    
    if state_info['passenger'] != 'In taxi':
        passenger_loc = ['R', 'G', 'Y', 'B'].index(state_info['passenger'])
        pass_row, pass_col = env.unwrapped.locs[passenger_loc]
        curr_dist = shortest_path_distance(taxi_row, taxi_col, pass_row, pass_col)
        
        if action == 0 and taxi_row > 0:  # North
            next_dist = shortest_path_distance(taxi_row-1, taxi_col, pass_row, pass_col)
            if next_dist > curr_dist:  # Moving away from passenger
                return 'poor', looping_penalty - 0.3
            return 'excellent' if next_dist < curr_dist else 'neutral', looping_penalty
        elif action == 1 and taxi_row < 4:  # South
            next_dist = shortest_path_distance(taxi_row+1, taxi_col, pass_row, pass_col)
            if next_dist > curr_dist:
                return 'poor', looping_penalty - 0.3
            return 'excellent' if next_dist < curr_dist else 'neutral', looping_penalty
        elif action == 2 and taxi_col > 0:  # East
            next_dist = shortest_path_distance(taxi_row, taxi_col-1, pass_row, pass_col)
            if next_dist > curr_dist:
                return 'poor', looping_penalty - 0.3
            return 'excellent' if next_dist < curr_dist else 'neutral', looping_penalty
        elif action == 3 and taxi_col < 4:  # West
            next_dist = shortest_path_distance(taxi_row, taxi_col+1, pass_row, pass_col)
            if next_dist > curr_dist:
                return 'poor', looping_penalty - 0.3
            return 'excellent' if next_dist < curr_dist else 'neutral', looping_penalty
        elif action == 4:  # Pickup
            return ('excellent' if taxi_row == pass_row and taxi_col == pass_col else 'poor'), looping_penalty
        elif action == 5:  # Dropoff
            return 'poor', looping_penalty
    else:
        dest_loc = ['R', 'G', 'Y', 'B'].index(state_info['destination'])
        dest_row, dest_col = env.unwrapped.locs[dest_loc]
        curr_dist = shortest_path_distance(taxi_row, taxi_col, dest_row, dest_col)
        
        if action == 0 and taxi_row > 0:  # North
            next_dist = shortest_path_distance(taxi_row-1, taxi_col, dest_row, dest_col)
            if next_dist > curr_dist:
                return 'poor', looping_penalty - 0.3
            return 'excellent' if next_dist < curr_dist else 'neutral', looping_penalty
        elif action == 1 and taxi_row < 4:  # South
            next_dist = shortest_path_distance(taxi_row+1, taxi_col, dest_row, dest_col)
            if next_dist > curr_dist:
                return 'poor', looping_penalty - 0.3
            return 'excellent' if next_dist < curr_dist else 'neutral', looping_penalty
        elif action == 2 and taxi_col > 0:  # East
            next_dist = shortest_path_distance(taxi_row, taxi_col-1, dest_row, dest_col)
            if next_dist > curr_dist:
                return 'poor', looping_penalty - 0.3
            return 'excellent' if next_dist < curr_dist else 'neutral', looping_penalty
        elif action == 3 and taxi_col < 4:  # West
            next_dist = shortest_path_distance(taxi_row, taxi_col+1, dest_row, dest_col)
            if next_dist > curr_dist:
                return 'poor', looping_penalty - 0.3
            return 'excellent' if next_dist < curr_dist else 'neutral', looping_penalty
        elif action == 4:  # Pickup
            return 'poor', looping_penalty
        elif action == 5:  # Dropoff
            return ('excellent' if taxi_row == dest_row and taxi_col == dest_col else 'poor'), looping_penalty
    
    return 'poor', looping_penalty

# ==================== PRIORITIZED EXPERIENCE REPLAY ====================
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done, shaped_reward):
        self.buffer.append((state, action, reward, next_state, done, shaped_reward))
    
    def sample(self, batch_size):
        # Prioritize based on absolute shaped reward
        if len(self.buffer) == 0:
            return []
        rewards = np.array([abs(t[5]) for t in self.buffer])
        probs = rewards / np.sum(rewards)
        indices = np.random.choice(len(self.buffer), min(len(self.buffer), batch_size), p=probs)
        samples = [self.buffer[i] for i in indices]
        return samples
    
    def __len__(self):
        return len(self.buffer)

# ==================== REWARD SHAPING ====================
def potential_function(state):
    state_info = decode_state(state)
    taxi_row, taxi_col = state_info['taxi_row'], state_info['taxi_col']
    
    if state_info['passenger'] != 'In taxi':
        passenger_loc = ['R', 'G', 'Y', 'B'].index(state_info['passenger'])
        pass_row, pass_col = env.unwrapped.locs[passenger_loc]
        return -shortest_path_distance(taxi_row, taxi_col, pass_row, pass_col)
    else:
        dest_loc = ['R', 'G', 'Y', 'B'].index(state_info['destination'])
        dest_row, dest_col = env.unwrapped.locs[dest_loc]
        return -shortest_path_distance(taxi_row, taxi_col, dest_row, dest_col)

def calculate_shaped_reward(state, action, next_state, env_reward, episode_progress, prev_states):
    state_info = decode_state(state)
    next_state_info = decode_state(next_state)
    
    # Potential-based shaping
    shaped_reward = GAMMA * potential_function(next_state) - potential_function(state)
    
    # Action quality assessment with human-inspired feedback
    action_quality, looping_penalty = evaluate_action(state, action, prev_states)
    if action_quality == 'excellent':
        shaped_reward += 0.5 * (1 - episode_progress)  # Adaptive bonus
    elif action_quality == 'poor':
        shaped_reward += -0.3 * (1 - episode_progress)  # Adaptive penalty
    
    # Penalize illegal actions
    if env_reward == -10:
        shaped_reward += -1.0
    
    # Enhanced task completion rewards
    if action == 4 and state_info['passenger'] != 'In taxi' and next_state_info['passenger'] == 'In taxi':
        shaped_reward += 8.0
    if action == 5 and state_info['passenger'] == 'In taxi' and next_state_info['passenger'] != 'In taxi':
        dest_row, dest_col = env.unwrapped.locs[state_info['dest_idx']]
        if state_info['taxi_row'] == dest_row and state_info['taxi_col'] == dest_col:
            shaped_reward += 15.0
        else:
            shaped_reward += -3.0
    
    return env_reward + shaped_reward + looping_penalty

# ==================== TRACKING CLASS ====================
class QLearningTracker:
    def __init__(self):
        self.episode_rewards = []
        self.shaped_rewards = []
        self.episode_steps = []
        self.success_rates = []
        self.q_value_changes = []
        self.episode_times = []
        self.illegal_actions = []
        self.avg_q_values = []
        self.last_q_table = None
    
    def record_episode(self, reward, shaped_reward, steps, q_table, episode_time, illegal_count):
        self.episode_rewards.append(reward)
        self.shaped_rewards.append(shaped_reward)
        self.episode_steps.append(steps)
        self.episode_times.append(episode_time)
        self.illegal_actions.append(illegal_count)
        
        # Q-value metrics
        self.avg_q_values.append(np.mean(q_table))
        if self.last_q_table is not None:
            change = np.mean(np.abs(q_table - self.last_q_table))
            self.q_value_changes.append(change)
        else:
            self.q_value_changes.append(0)
        self.last_q_table = q_table.copy()
        
        # Update success rate
        success_count = np.sum(np.array(self.episode_rewards) >= 0)
        self.success_rates.append(success_count / len(self.episode_rewards))

# ==================== Q-LEARNING ALGORITHMS ====================
def initialize_q_table():
    return np.ones((env.observation_space.n, env.action_space.n)) * 0.1

def shaped_q_learning(num_episodes, method="Standard", render_test=False):
    q_table = initialize_q_table()
    visit_counts = np.zeros((env.observation_space.n, env.action_space.n))
    tracker = QLearningTracker()
    replay_buffer = ReplayBuffer(REPLAY_BUFFER_SIZE)
    hyperparams = AGENT_HYPERPARAMS[method]
    
    for episode in range(num_episodes):
        start_time = time.time()
        state, _ = env.reset()
        state = int(state)
        env_reward_total = 0
        shaped_reward_total = 0
        illegal_action_count = 0
        done = False
        prev_states = deque(maxlen=5)  # Track last 5 positions for looping detection
        
        # Exploration parameters
        epsilon = max(EPSILON_MIN, hyperparams["EPSILON_INITIAL"] * (1 - episode/num_episodes)**0.8)
        alpha = max(0.1, hyperparams["ALPHA_INITIAL"] * (1 - hyperparams["ALPHA_DECAY"] * episode/num_episodes))
        episode_progress = episode / num_episodes
        
        for step in range(MAX_STEPS):
            state_info = decode_state(state)
            prev_states.append((state_info['taxi_row'], state_info['taxi_col']))
            
            # Action selection with enhanced exploration
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                if method == "SPARC":
                    exploration_bonus = np.sqrt(1 / (1 + visit_counts[state]))
                    noisy_q = q_table[state] + exploration_bonus
                    action = np.argmax(noisy_q)
                else:
                    action = np.argmax(q_table[state] + np.random.normal(0, 0.05, size=6))
            
            # Environment step
            next_state, env_reward, terminated, truncated, _ = env.step(action)
            next_state = int(next_state)
            done = terminated or truncated
            
            # Track illegal actions
            if env_reward == -10:
                illegal_action_count += 1
            
            # Calculate shaped reward
            if method == "Standard":
                shaped_reward = env_reward
            else:
                shaped_reward = calculate_shaped_reward(state, action, next_state, env_reward, episode_progress, prev_states)
                if method == "SPARC":
                    shaped_reward += 0.5 * np.sqrt(1 / (1 + visit_counts[state, action]))
            
            # Update totals
            env_reward_total += env_reward
            shaped_reward_total += shaped_reward
            visit_counts[state, action] += 1
            
            # Store in replay buffer
            replay_buffer.push(state, action, env_reward, next_state, done, shaped_reward)
            
            # Q-learning update
            old_value = q_table[state, action]
            next_max = np.max(q_table[next_state])
            new_value = (1 - alpha) * old_value + alpha * (shaped_reward + GAMMA * next_max)
            q_table[state, action] = new_value
            
            # Replay buffer updates
            batch_size = min(32, len(replay_buffer))
            samples = replay_buffer.sample(batch_size)
            for s, a, r, ns, d, sr in samples:
                target = r if d else r + GAMMA * np.max(q_table[ns])
                q_table[s, a] = (1 - alpha) * q_table[s, a] + alpha * target
            
            state = next_state
            if done:
                break
             # Record episode metrics
        episode_time = max(0.0, time.time() - start_time)  # Ensure no negative time
        tracker.record_episode(
            env_reward_total, shaped_reward_total, step + 1, q_table,
            episode_time, illegal_action_count
        )

        
        
        # Progress reporting
        if episode % 1000 == 0:
            print(f"{method} episode {episode}/{num_episodes}, "
                  f"Success: {tracker.success_rates[-1]:.2%}, "
                  f"Time: {episode_time:.2f}s, "
                  f"Illegal: {illegal_action_count}")
    
    if render_test:
        test_policy(q_table, f"{method} Q-learning")
    
    return q_table, tracker

# ==================== TESTING ====================
def test_policy(q_table, agent_name="Agent", num_test_episodes=20):
    env_test = gym.make('Taxi-v3', render_mode='ansi')
    total_rewards = []
    total_steps = []
    successes = []
    illegal_actions = []
    
    print(f"\nTesting {agent_name}...")
    
    for episode in range(num_test_episodes):
        state, _ = env_test.reset()
        state = int(state)
        episode_reward = 0
        illegal_count = 0
        done = False
        
        for step in range(MAX_STEPS_TEST):
            action = np.argmax(q_table[state])
            # Add action noise for robustness
            if random.random() < ACTION_NOISE_PROB:
                action = env_test.action_space.sample()
            
            next_state, reward, terminated, truncated, _ = env_test.step(action)
            next_state = int(next_state)
            done = terminated or truncated
            
            if reward == -10:
                illegal_count += 1
                
            episode_reward += reward
            state = next_state
            
            if done:
                break
        
        total_rewards.append(episode_reward)
        total_steps.append(step + 1)
        successes.append(1 if episode_reward >= 0 else 0)
        illegal_actions.append(illegal_count)
        
        print(f"Test {episode+1}: Reward={episode_reward}, Steps={step+1}, Illegal={illegal_count}")
    
    success_rate = np.mean(successes)
    avg_reward = np.mean(total_rewards)
    avg_steps = np.mean(total_steps)
    avg_illegal = np.mean(illegal_actions)
    
    print(f"\n{agent_name} Test Results:")
    print(f"Success Rate: {success_rate:.2%}")
    print(f"Avg Reward: {avg_reward:.2f}")
    print(f"Avg Steps: {avg_steps:.2f}")
    print(f"Avg Illegal Actions: {avg_illegal:.2f}")
    
    env_test.close()
    return success_rate, avg_reward, avg_steps, avg_illegal

# ==================== VISUALIZATION ====================
def plot_performance_metrics(standard_tracker, irl_tracker, sparc_tracker):
    plt.figure(figsize=(24, 18))
    plt.suptitle("Taxi Environment Learning Performance", fontsize=16, y=1.02)
    
    def smooth(data, window=100):
        return np.convolve(data, np.ones(window)/window, mode='valid')
    
    # 1. Environment Rewards
    plt.subplot(3, 3, 1)
    plt.plot(smooth(standard_tracker.episode_rewards), label='Standard', color='blue')
    plt.plot(smooth(irl_tracker.episode_rewards), label='IRL', color='orange')
    plt.plot(smooth(sparc_tracker.episode_rewards), label='SPARC', color='green')
    plt.title("Environment Rewards\n(100-episode moving avg)")
    plt.xlabel("Episode")
    plt.ylabel("Avg Reward")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Q-value Changes
    plt.subplot(3, 3, 2)
    plt.plot(smooth(standard_tracker.q_value_changes), label='Standard', color='blue')
    plt.plot(smooth(irl_tracker.q_value_changes), label='IRL', color='orange')
    plt.plot(smooth(sparc_tracker.q_value_changes), label='SPARC', color='green')
    plt.title("Q-value Changes\n(Convergence Measure)")
    plt.xlabel("Episode")
    plt.ylabel("Avg Q-value Change")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 3. Illegal Actions
    plt.subplot(3, 3, 3)
    plt.plot(smooth(standard_tracker.illegal_actions), label='Standard', color='blue')
    plt.plot(smooth(irl_tracker.illegal_actions), label='IRL', color='orange')
    plt.plot(smooth(sparc_tracker.illegal_actions), label='SPARC', color='green')
    plt.title("Illegal Actions\n(100-episode moving avg)")
    plt.xlabel("Episode")
    plt.ylabel("Count")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 4. Training Time
    plt.subplot(3, 3, 4)
    window = 100
    plt.plot(standard_tracker.episode_times, color='blue', alpha=0.3)
    plt.plot(irl_tracker.episode_times, color='orange', alpha=0.3)
    plt.plot(sparc_tracker.episode_times, color='green', alpha=0.3)
    plt.plot(smooth(standard_tracker.episode_times, window), label='Standard', color='blue')
    plt.plot(smooth(irl_tracker.episode_times, window), label='IRL', color='orange')
    plt.plot(smooth(sparc_tracker.episode_times, window), label='SPARC', color='green')
    plt.title("Training Time per Episode\n(100-episode moving avg)")
    plt.xlabel("Episode")
    plt.ylabel("Time (s)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 5. Average Q-values
    plt.subplot(3, 3, 5)
    plt.plot(smooth(standard_tracker.avg_q_values), label='Standard', color='blue')
    plt.plot(smooth(irl_tracker.avg_q_values), label='IRL', color='orange')
    plt.plot(smooth(sparc_tracker.avg_q_values), label='SPARC', color='green')
    plt.title("Average Q-values\n(100-episode moving avg)")
    plt.xlabel("Episode")
    plt.ylabel("Avg Q-value")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 6. Success Rate
    plt.subplot(3, 3, 6)
    plt.plot(standard_tracker.success_rates, label='Standard', color='blue')
    plt.plot(irl_tracker.success_rates, label='IRL', color='orange')
    plt.plot(sparc_tracker.success_rates, label='SPARC', color='green')
    plt.title("Cumulative Success Rate")
    plt.xlabel("Episode")
    plt.ylabel("Success Rate")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 7. Performance Summary
    plt.subplot(3, 3, 7)
    plt.axis('off')
    
    def get_stats(tracker, name):
        eval_range = slice(int(0.8*len(tracker.episode_rewards)), None)
        return [
            name,
            f"{np.mean(tracker.episode_rewards[eval_range]):.2f}",
            f"{np.mean(tracker.success_rates[eval_range]):.1%}",
            f"{np.mean(tracker.illegal_actions[eval_range]):.1f}",
            f"{np.mean(tracker.episode_times[eval_range]):.3f}s",
            f"{np.mean(tracker.q_value_changes[eval_range]):.4f}"
        ]
    
    metrics = [
        ["Metric", "Standard", "IRL", "SPARC"],
        ["Avg Reward"] + [f"{np.mean(t.episode_rewards[-1000:]):.2f}" 
                         for t in [standard_tracker, irl_tracker, sparc_tracker]],
        ["Success Rate"] + [f"{np.mean(t.success_rates[-1000:]):.1%}" 
                           for t in [standard_tracker, irl_tracker, sparc_tracker]],
        ["Illegal Actions"] + [f"{np.mean(t.illegal_actions[-1000:]):.1f}" 
                              for t in [standard_tracker, irl_tracker, sparc_tracker]],
        ["Avg Time"] + [f"{np.mean(t.episode_times[-1000:]):.3f}s" 
                       for t in [standard_tracker, irl_tracker, sparc_tracker]],
        ["Q-value Change"] + [f"{np.mean(t.q_value_changes[-1000:]):.4f}" 
                             for t in [standard_tracker, irl_tracker, sparc_tracker]]
    ]
    
    table = plt.table(cellText=metrics, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    plt.title("Performance Summary (Last 20% of Training)", y=0.8)
    
    plt.tight_layout()
    plt.savefig('taxi_performance_metrics.png', dpi=300, bbox_inches='tight')

# ==================== MAIN EXECUTION ====================
if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    
    QUICK_TEST = True
    actual_episodes = 5000 if QUICK_TEST else NUM_EPISODES
    
    print(f"Training for {actual_episodes} episodes per algorithm...")
    
    # Train all algorithms
    print("\nTraining Standard Q-learning...")
    standard_q_table, standard_tracker = shaped_q_learning(actual_episodes, "Standard")
    
    print("\nTraining IRL Q-learning...")
    irl_q_table, irl_tracker = shaped_q_learning(actual_episodes, "IRL")
    
    print("\nTraining SPARC Q-learning...")
    sparc_q_table, sparc_tracker = shaped_q_learning(actual_episodes, "SPARC")
    
    # Test all policies
    print("\nTesting all algorithms...")
    standard_results = test_policy(standard_q_table, "Standard Q-learning")
    irl_results = test_policy(irl_q_table, "IRL Q-learning")
    sparc_results = test_policy(sparc_q_table, "SPARC Q-learning")
    
    # Plot results
    plot_performance_metrics(standard_tracker, irl_tracker, sparc_tracker)
    
    print("\nTraining complete. Results saved to 'taxi_performance2_metrics.png'")
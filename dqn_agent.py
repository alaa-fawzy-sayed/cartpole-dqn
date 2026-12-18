# dqn_agent.py - Stage 2 deliverable for the CartPole DQN project.
# Contains the replay buffer, the Q-network and the training-loop skeleton.
# The task sheet's skeleton referred to an undefined variable `step` and never reset the
# environment inside the loop; this version fixes both.
import numpy as np
import torch
import torch.nn as nn


class ReplayBuffer:
    # Fixed-capacity circular buffer of (state, action, reward, next_state, done).
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (
            np.asarray(state, dtype=np.float32),
            int(action),
            float(reward),
            np.asarray(next_state, dtype=np.float32),
            float(done),
        )
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        idx = np.random.randint(0, len(self.buffer), size=batch_size)
        batch = [self.buffer[i] for i in idx]
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.stack(states),
                np.array(actions, dtype=np.int64),
                np.array(rewards, dtype=np.float32),
                np.stack(next_states),
                np.array(dones, dtype=np.float32))

    def __len__(self):
        return len(self.buffer)


class DQN(nn.Module):
    # Two hidden layers of width hidden_dim, ReLU, one output per action.
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        return self.network(x)

    def q_values(self, state):
        with torch.no_grad():
            return self.forward(torch.as_tensor(np.asarray(state, dtype=np.float32)).unsqueeze(0))

    def act(self, state, epsilon=0.0):
        # Epsilon-greedy action selection.
        if np.random.random() < epsilon:
            return np.random.randint(self.network[-1].out_features)
        return int(self.q_values(state).argmax(dim=1).item())


def training_loop_skeleton(env, q_network, replay_buffer, train_step,
                           episodes=5, batch_size=64, epsilon=0.1, verbose=True):
    # The task sheet's loop with the `step` bug fixed: `episode` is the loop variable,
    # the environment is reset inside the loop, and done = terminated or truncated.
    returns = []
    for episode in range(episodes):
        state, _ = env.reset()
        done = False
        episode_return = 0.0
        while not done:
            action = q_network.act(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            replay_buffer.push(state, action, reward, next_state, float(done))
            state = next_state
            episode_return += reward
            if len(replay_buffer) >= batch_size:
                train_step()
        returns.append(episode_return)
        if verbose:
            print('episode %d: return %.1f' % (episode + 1, episode_return))
    return returns


if __name__ == '__main__':
    import gymnasium as gym
    env = gym.make('CartPole-v1')
    net = DQN(4, 2, 32)
    buf = ReplayBuffer(1000)
    training_loop_skeleton(env, net, buf, train_step=lambda: None, episodes=2)
    print('buffer size:', len(buf))

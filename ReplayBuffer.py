from collections import deque
import random
import torch
import numpy as np
from State import State


class ReplayBuffer:
    """
    Implements a simple Experience Replay Buffer using a deque.
    Stores and samples transition tuples (s, a, r, s', done) as PyTorch tensors.
    """
    def __init__(self, capacity= 10000) -> None:
        """Initializes the buffer with a maximum capacity."""
        self.buffer = deque(maxlen=capacity)

    def push (self, state : State, action, reward, next_state : State, done):
        """
        Converts inputs to PyTorch tensors and appends the transition to the buffer.
        
        Args:
            state (State): Starting state of the transition.
            action (tuple): (row, col) action taken.
            reward (int/float): Reward received.
            next_state (State): State after taking the action.
            done (int): 0 if the game continues, non-zero (1, -1, 2) if the game ended.
        """
        self.buffer.append((state.toTensor(), torch.from_numpy(np.array(action)), 
                            torch.tensor(reward), next_state.toTensor(), torch.tensor(done)))

    def push_tensors (self, state_tensor, action_tensor, reward_tensor, next_state_tensor, done):
        """Directly pushes pre-constructed PyTorch tensors into the buffer."""
        self.buffer.append((state_tensor, action_tensor, reward_tensor, next_state_tensor, done))
            
    def sample (self, batch_size):
        """
        Randomly samples a batch of transitions from the buffer.
        Stacks individual transition tensors into mini-batches.
        
        Args:
            batch_size (int): Number of transitions to sample.
        Returns:
            tuple: (states, actions, rewards, next_states, done_tensors)
                   All returned values are PyTorch Tensors.
        """
        if (batch_size > self.__len__()):
            batch_size = self.__len__()
        state_tensors, action_tensor, reward_tensors, \
                   next_state_tensors, dones = zip(*random.sample(self.buffer, batch_size))
        
        # Vertically stack the individual tensors to form batch tensors
        states = torch.vstack(state_tensors)
        actions = torch.vstack(action_tensor)
        rewards = torch.vstack(reward_tensors)
        next_states = torch.vstack(next_state_tensors)
        done_tensor = torch.tensor(dones).long().reshape(-1,1)
        return states, actions, rewards, next_states, done_tensor

    def __len__(self):
        """Returns the current size of the buffer."""
        return len(self.buffer)


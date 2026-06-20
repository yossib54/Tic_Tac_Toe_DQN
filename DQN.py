import math
import random
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

# Parameters
# The model takes as input: the flat board (9 elements) concatenated with the action (2 elements: row, col).
input_size = 11 
layer1 = 128
layer2 = 64
output_size = 1 # Outputs a single Q(s,a) value for the state-action pair
gamma = 0.99 
MSELoss = nn.MSELoss()

class DQN (nn.Module):
    """
    Deep Q-Network (DQN) model for Tic-Tac-Toe.
    Approximates the action-value function Q(s, a).
    """
    def __init__(self) -> None:
        super().__init__()
        # Set to CPU by default. Can be switched to CUDA if GPU training is desired.
        if torch.cuda.is_available:
            self.device = torch.device('cpu') # 'cuda'
        else:
            self.device = torch.device('cpu')
        
        self.linear1 = nn.Linear(input_size, layer1)
        self.linear2 = nn.Linear(layer1, layer2)
        self.output = nn.Linear(layer2, output_size)
        
    def forward (self, x):
        """
        Defines the forward pass of the network.
        
        Args:
            x (torch.Tensor): Tensor of shape (batch_size, 11) containing [state, action].
        Returns:
            torch.Tensor: Q-value of shape (batch_size, 1) for each input transition.
        """
        x = self.linear1(x)
        x = F.relu(x)
        x = self.linear2(x)
        x = F.relu(x)
        x = self.output(x)
        return x
    
    def load_params(self, path):
        """Loads saved weights into the model."""
        self.load_state_dict(torch.load(path))

    def save_params(self, path):
        """Saves current model weights to a file."""
        torch.save(self.state_dict(), path)

    def copy (self):
        """Creates a copy of the DQN network with identical weights (used for target network)."""
        new_DQN = DQN()
        new_DQN.load_state_dict(self.state_dict())
        return new_DQN
    
    def loss (self, Q_value, rewards, Q_next_Values, Dones ):
        """
        Calculates the Mean Squared Error (MSE) Q-learning/SARSA loss.
        Target Q-value is computed as: Q_new = reward + gamma * Q_next_value * (1 - done)
        
        Args:
            Q_value (torch.Tensor): Current estimated Q-values Q(s, a).
            rewards (torch.Tensor): Batch of rewards.
            Q_next_Values (torch.Tensor): Estimated Q-values for the next state-action pairs.
            Dones (torch.Tensor): Batch of boolean flags (1 for terminal state, 0 otherwise).
        Returns:
            torch.Tensor: MSE Loss.
        """
        Q_new = rewards + gamma * Q_next_Values * (1- Dones)
        return MSELoss(Q_value, Q_new)

    def __call__(self, states, actions):
        """
        Convenience method to query the model for given states and actions.
        Concatenates state and action tensors along the feature dimension.
        
        Args:
            states (torch.Tensor): States tensor of shape (batch_size, 9).
            actions (torch.Tensor): Actions tensor of shape (batch_size, 2).
        Returns:
            torch.Tensor: Forward pass outputs.
        """
        state_action = torch.cat((states,actions), dim=1)
        return self.forward(state_action)
    

    
from DQN import DQN
from DQN_Agent import DQN_Agent
from Random_Agent import Random_Agent
from Random_Agent_Advanced import Random_Agent_Advanced
from TicTacToe import TicTacToe
from ReplayBuffer import ReplayBuffer
from State import State

import torch 

# Training Hyperparameters
epochs = 500000                 # Higher number of training epochs
C = 300                        # Target network update frequency
batch = 64                     # Mini-batch size
learning_rate = 0.1            # SGD learning rate
path = "Data\DQN_PARAM_yossi.pth" # Output path for trained network weights

def main ():
    """
    Advanced training loop with a higher epoch count (500,000) and evaluation tracking.
    
    Plays against Random_Agent_Advanced (which performs winning moves or blocks opponent moves).
    Accumulates wins, losses, and ties in blocks of 100 games and saves these statistics
    to `Data/results_2.pth` for evaluation (e.g. plotting convergence graphs).
    """
    env = TicTacToe()
    player1 = DQN_Agent(1, env=env)
    player2 = Random_Agent_Advanced(player=-1, env=env)
    replay = ReplayBuffer()
    Q = player1.DQN
    Q_hat :DQN = Q.copy()
    Q_hat.train = False
    optim = torch.optim.SGD(Q.parameters(), lr=learning_rate)
    
    # Lists to store training metrics/statistics
    results = []
    result = [0,0,0] # Format: [wins, losses, ties] for current 100-game window
    loss = torch.tensor(0)
    
    for epoch in range(epochs):
        # Print progress status dynamically
        print (epoch, end="\r")
        state = State()
        
        while not env.end_of_game(state):
            action = player1.get_action(state, epoch=epoch)
            after_state, reward = env.next_state(state, action)
            if env.end_of_game(after_state):
                replay.push(state, action, reward, after_state, env.end_of_game(after_state))
                break
            after_action = player2.get_action(state=after_state)
            next_state, reward = env.next_state(after_state, after_action)
            replay.push(state, action, reward, next_state, env.end_of_game(next_state))
            state = next_state

            if epoch < 5000:
                continue
            states, actions, rewards, next_states, dones = replay.sample(batch)
            Q_values = Q(states, actions)
            next_actions = player1.get_actions(next_states, dones)
            with torch.no_grad():
                Q_hat_Values = Q_hat(next_states, next_actions)
            
            loss = Q.loss(Q_values, rewards, Q_hat_Values, dones)
            loss.backward()
            optim.step()
            optim.zero_grad()
            
        if epoch % C == 0:
            Q_hat.load_state_dict(Q.state_dict())
        
        # Periodically log loss and performance stats to console
        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.3f}, result: {result} ")
                   
        # Log performance stats every 100 epochs, reset tracking
        if epoch % 100 == 0:
            results.append(result)
            result = [0,0,0]
        else:
            if reward == 1:
                result[0] += 1  # Player 1 wins
            elif reward < 0: 
                result[1] += 1  # Player 1 loses (reward is -1)
            else: 
                result[2] += 1  # Tie (reward is 0)

    # Save trained model parameters and historical performance results
    player1.save_param(path)
    torch.save(results, f"Data/results_2.pth")

if __name__ == '__main__':
    main()
from TicTacToe import TicTacToe
from State import State
from Human_Agent import Human_Agent
from Random_Agent import Random_Agent
from Random_Agent_Advanced import Random_Agent_Advanced
from DQN_Agent import DQN_Agent

# Path to load trained model weights for evaluation
PATH = "Data\DQN_PARAM_yossi.pth"
env = TicTacToe(State())

# Setup evaluation players
# Player 1 (X) is the trained DQN model, kept in evaluation mode (train=False)
player1 = DQN_Agent(1, env=env, parametes_path=PATH, train=False)
# Player 2 (O) is the baseline Advanced Random heuristic agent
player2 = Random_Agent_Advanced(-1, env=env, graphics=None)

# Number of evaluation games to simulate
num = 1000

def main ():
    """
    Simulates a batch of 1000 Tic-Tac-Toe games to evaluate agent performance.
    
    Plays the trained DQN model against the baseline agent, tallies outcomes,
    and prints total wins, losses, and ties.
    """
    x_win = 0
    o_win = 0
    tie = 0
        
    for n in range(num):
        state = State()
        player = player1
        
        # Simulate one game to completion
        while not env.end_of_game(state):
            # Query the active player for its action (in validation/non-training mode)
            action = player.get_action(state=state, train=False)
            state, _ = env.next_state(state,action)
            player = switch_players(player)
            
        # Accumulate metrics based on the outcome
        if state.end_of_game == 1:
            x_win += 1
        elif state.end_of_game == -1:
            o_win += 1
        else:
            tie += 1
            
        state.reset()    
        print(n, end = "\r") # Print running game number in-place
        
    print()
    print(f"Results over {num} games (Wins | Losses | Ties):")
    print(f"DQN Agent (X): {x_win} | Opponent (O): {o_win} | Ties: {tie}") 

def switch_players(player):
    """Utility to toggle between player agents."""
    if player == player1:
        return player2
    else:
        return player1

if __name__ == '__main__':
    main()
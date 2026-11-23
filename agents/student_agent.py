"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

WIN = 1000000

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

    '''
    # Defualt random strategy
    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        return random_move(board, reserves, player)
'''


    def step(self, board, reserves, player, opponent):
        """Iterative deepening: search depth 1, 2, 3... until time runs out; return best Move."""
        return random_move(board, reserves, player)   # TEMP: until search is done

    def check_time(self):
        """Stop the search if the time limit is reached."""
        pass

    def search_root(self, board, reserves, depth):
        """Try every move for us at the given depth; return the best Move."""
    def max_value(self, board, reserves, depth, alpha, beta, ply):
        """Our turn: MaxValue(s, alpha, beta) from the slides."""
        pass

    def min_value(self, board, reserves, depth, alpha, beta, ply):
        """Opponent's turn: MinValue(s, alpha, beta) from the slides."""
    def result(self, board, reserves, player, mv):
        """Return copies of (board, reserves) with mv played."""
        pass


    '''
   # scoring function for 1 case,: finished games
    def terminal_value(self, board, last_mover, depth, player):
        """Score if the last move ended the game, else None."""
        winner = check_winner(board, last_mover)
        if winner == 0:
            return None
        if winner == player: 
            return WIN + depth
        if winner != player:
            return -WIN - depth

    '''
        
    def evaluate(self, board, reserves):
        """Heuristic score of a position (issue #2)."""
        pass
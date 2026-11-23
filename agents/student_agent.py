"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

CUTOFF = 3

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
        """Returns the best move."""
        start_time = time.perf_counter()
        return self.search_root(board, reserves, player, opponent, 1)

    def time_remaining(self, start_time):
        """Returns if there is time remaining to make a move"""
        return time.perf_counter() - start_time < STEP_TIME_LIMIT

    def search_root(self, board, reserves, player, opponent, depth):
        best_move = None
        best_value = float("-inf")
        alpha = float("-inf")
        beta = float("inf")

        for move in get_valid_moves(board, reserves, player):
            board_after_move, reserves_after_move = self.after(board, reserves, player, move)
            value = self.min_value(board_after_move, reserves_after_move, opponent, player, alpha, beta, 1)
            if value > best_value:
                best_value = value
                best_move = move
            alpha = max(alpha, best_value)

        return best_move

    # pasted from greedy_agent.py
    def after(self, board, reserves, player, move):
        """Return the position after `player` plays `move`. The original arrays are not changed.

        Takes:  board, reserves - the position before the move.
                player          - the player who moves, 1 or 2.
                move            - a legal Move for that player.
        Returns: (board, reserves), new arrays with the move played.
        Example: b2, r2 = after(board, reserves, 1, Move(None, (0, 0), LARGE))
        """
        b, r = copy_state(board, reserves)
        execute_move(b, r, player, move)
        return b, r

    def max_value(self, board, reserves, player, opponent, alpha, beta, count):
        """Our turn: MaxValue(s, alpha, beta) from the slides."""

        terminal = self.terminal_test(board, reserves, opponent)
        if terminal is not None:
            return terminal
        
        if count == CUTOFF:
            return self.evaluate(board, reserves, player)
        
        for move in get_valid_moves(board, reserves, player):
            board_after_move, reserves_after_move = self.after(board, reserves, player, move)
            alpha = max(alpha, self.min_value(board_after_move, reserves_after_move, opponent, player, alpha, beta, count + 1))
            if alpha >= beta:
                return beta
            
        return alpha

    def min_value(self, board, reserves, player, opponent, alpha, beta, count):
        """Opponent's turn: MinValue(s, alpha, beta) from the slides."""

        terminal = self.terminal_test(board, reserves, opponent)
        if terminal is not None:
            return terminal
        
        if count == CUTOFF:
            return self.evaluate(board, reserves, player)
        
        for move in get_valid_moves(board, reserves, player):
            board_after_move, reserves_after_move = self.after(board, reserves, player, move)
            beta = min(beta, self.max_value(board_after_move, reserves_after_move, opponent, player, alpha, beta, count + 1))
            if alpha >= beta:
                return alpha
        return beta

    def terminal_test(self, board, reserves, player):
        winner = check_winner(board, player)
        if winner is not None:
            return self.evaluate(board, reserves, player)
        return None

    def result(self, board, reserves, player, mv):
        """Return copies of (board, reserves) with mv played."""
        pass

    def terminal_value(self, board, last_mover, depth):
        """Score if the last move ended the game, else None."""
        pass

    def evaluate(self, board, reserves):
        """Heuristic score of a position (issue #2)."""
        pass
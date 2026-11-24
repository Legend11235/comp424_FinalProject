"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time

STEP_SCORE = {1: 1000, 2:500, 3:10, 4:0}
WIN = 1000000
TIME_MARGIN = 0.1 # we will want to tweak this, but this is an idea for "how will you avoid running out of time?"

class TimeoutError(Exception):
    """Raised when the agent runs out of time."""
    pass

@register_agent("student_agent_idfs")          # CHANGED - make sure to change back if this becomes student_agent.py
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

    def step(self, board, reserves, player, opponent):
        """Returns the best move."""
        self.deadline = time.perf_counter() + STEP_TIME_LIMIT - TIME_MARGIN

        # Once we call self.searchRoot, we only end up back here after an exception or a win. So we need to have a fallback move
        best_move = get_valid_moves(board, reserves, player)[0]
        depth = 1
        while True: 
            try:
                move, value = self.search_root(board, reserves, player, opponent, depth, best_move)
            except TimeoutError:
                break

            best_move = move

            # If we find a winning move, we can stop searching. Div. by 2 lets us evaluate two winning moves differently
            # while making sure they still have very high values: we might give a win that takes depth 1 a value of WIN,
            # but a move that takes depth n > 1 a value of WIN - const * n (shallow win preferred)
            if abs(value) >= WIN // 2:
                break
            depth += 1
        return best_move

    def check_time(self):
        """Throws if agent is out of time"""
        if time.perf_counter() > self.deadline:
            raise TimeoutError()


    def search_root(self, board, reserves, player, opponent, depth, first_move):
        moves = get_valid_moves(board, reserves, player)

        # Want to ensure we start with the provided first move; do this by rearranging the moves list
        if first_move in moves:
            moves.remove(first_move)
            moves.insert(0, first_move)

        best_move = moves[0]
        best_value = float("-inf")
        alpha = float("-inf")
        beta = float("inf")

        for move in moves:
            board_after_move, reserves_after_move = self.after(board, reserves, player, move)
            value = self.min_value(board_after_move, reserves_after_move, player, opponent, alpha, beta, 1, depth)
            if value > best_value:
                best_value = value
                best_move = move
            alpha = max(alpha, best_value)

        return best_move, best_value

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

    def max_value(self, board, reserves, player, opponent, alpha, beta, count, depth):
        """Our turn: MaxValue(s, alpha, beta) from the slides."""
        self.check_time()
        terminal = self.terminal_test(board, opponent, player, count)
        if terminal is not None:
            return terminal
        
        if count >= depth:
            return self.evaluate(board, player, opponent)
        
        for move in get_valid_moves(board, reserves, player):
            board_after_move, reserves_after_move = self.after(board, reserves, player, move)
            alpha = max(alpha, self.min_value(board_after_move, reserves_after_move, player, opponent, alpha, beta, count + 1, depth))
            if alpha >= beta:
                return beta
            
        return alpha

    def min_value(self, board, reserves, player, opponent, alpha, beta, count, depth):
        """Opponent's turn: MinValue(s, alpha, beta) from the slides."""
        self.check_time()
        terminal = self.terminal_test(board, player, player, count)
        if terminal is not None:
            return terminal
        
        if count >= depth:
            return self.evaluate(board, player, opponent)
        
        for move in get_valid_moves(board, reserves, opponent):
            board_after_move, reserves_after_move = self.after(board, reserves, opponent, move)
            beta = min(beta, self.max_value(board_after_move, reserves_after_move, player, opponent, alpha, beta, count + 1, depth))
            if alpha >= beta:
                return alpha
        return beta

    def terminal_test(self, board, last_mover, player, count):
        winner = check_winner(board, last_mover)
        if winner == 0:
            return None
        if winner == player:
            return WIN - count
        return -WIN + count

    def evaluate(self, board, player, opponent):
        """Heuristic score of a position (issue #2)."""
        owners, sizes = top_view(board)
        score = 0

        for line in LINES[WIN_LENGTH]:
            mine = 0
            theirs = 0

            for row, col in line:
                owner = owners[row, col]
                if owner == OBSTACLE:
                    break
                if owner == player:
                    mine += 1
                elif owner == opponent:
                    theirs += 1
                # line can no longer contribute to the score
                if mine > 0 and theirs > 0:
                    break
            # loop completed without hitting break
            else:
                if mine > 0:
                    score += STEP_SCORE[4 - mine]
                elif theirs > 0:
                    score -= STEP_SCORE[4 - theirs]

        return score
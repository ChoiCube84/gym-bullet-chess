from __future__ import annotations

from copy import deepcopy
from typing import Any, Literal

import chess
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.error import ResetNeeded

from gym_bullet_chess.actions import (
    action_to_move,
    legal_action_mask,
    move_to_action,
)
from gym_bullet_chess.clock import ChessClock, TimeControl
from gym_bullet_chess.constants import (
    ACTION_COUNT,
    BOARD_PLANES,
    CLAIM_DRAW_ACTION,
    DEFAULT_IMAGE_SIZE,
    STATE_FEATURES,
)
from gym_bullet_chess.observation import encode_board, encode_rule_state
from gym_bullet_chess.opponents import (
    OpponentDecision,
    OpponentPolicy,
    RandomOpponent,
)
from gym_bullet_chess.renderer import BoardRenderer, validate_image_size

Perspective = Literal["white", "black", "side_to_move", "agent"]


def parse_color(value: str | chess.Color) -> chess.Color:
    if value is chess.WHITE or value == "white":
        return chess.WHITE
    if value is chess.BLACK or value == "black":
        return chess.BLACK
    raise ValueError("color must be 'white', 'black', chess.WHITE, or chess.BLACK")


def color_name(color: chess.Color | None) -> str | None:
    if color is None:
        return None
    return "white" if color == chess.WHITE else "black"


class BulletChessEnv(gym.Env[dict[str, np.ndarray], int]):
    """
    Clock-aware chess environment for studying quality/latency trade-offs.

    The base Gym action is always an integer. Wall-clock and simulated latency
    wrappers inject a validated, single-use elapsed time before calling step().
    """

    metadata = {"render_modes": ["ansi", "rgb_array"], "render_fps": 4}
    reward_range = (-1.0, 1.0)

    def __init__(
        self,
        *,
        render_mode: str | None = None,
        initial_seconds: float = 60.0,
        increment_seconds: float = 0.0,
        opponent: OpponentPolicy | Literal["random"] | None = None,
        agent_color: str | chess.Color = "white",
        perspective: Perspective = "side_to_move",
        include_board_image: bool = False,
        image_size: int = DEFAULT_IMAGE_SIZE,
        illegal_move_reward: float = -1.0,
    ) -> None:
        if render_mode not in {None, *self.metadata["render_modes"]}:
            raise ValueError(
                f"unsupported render_mode {render_mode!r}; "
                "expected 'ansi' or 'rgb_array'"
            )
        if perspective not in {"white", "black", "side_to_move", "agent"}:
            raise ValueError(f"unsupported perspective: {perspective!r}")
        illegal_move_reward = float(illegal_move_reward)
        if (
            not np.isfinite(illegal_move_reward)
            or not -1.0 <= illegal_move_reward <= 0.0
        ):
            raise ValueError("illegal_move_reward must be finite and in [-1, 0]")

        self.render_mode = render_mode
        self.time_control = TimeControl(initial_seconds, increment_seconds)
        self.clock = ChessClock(self.time_control)
        self.agent_color = parse_color(agent_color)
        self.perspective = perspective
        self.include_board_image = bool(include_board_image)
        self.image_size = validate_image_size(image_size)
        self.illegal_move_reward = illegal_move_reward

        if opponent == "random":
            self.opponent: OpponentPolicy | None = RandomOpponent()
        elif opponent is None or hasattr(opponent, "select_move"):
            self.opponent = opponent
        else:
            raise TypeError("opponent must be None, 'random', or an OpponentPolicy")

        self.action_space = spaces.Discrete(ACTION_COUNT)
        max_float = np.finfo(np.float32).max
        observation_spaces: dict[str, spaces.Space[Any]] = {
            "board": spaces.Box(
                low=0.0,
                high=1.0,
                shape=(8, 8, BOARD_PLANES),
                dtype=np.float32,
            ),
            "state": spaces.Box(
                low=0.0,
                high=max_float,
                shape=(STATE_FEATURES,),
                dtype=np.float32,
            ),
            "clocks": spaces.Box(
                low=0.0,
                high=max_float,
                shape=(2,),
                dtype=np.float32,
            ),
            "action_mask": spaces.MultiBinary(ACTION_COUNT),
        }
        if self.include_board_image:
            observation_spaces["board_image"] = spaces.Box(
                low=0,
                high=255,
                shape=(image_size, image_size, 3),
                dtype=np.uint8,
            )
        self.observation_space = spaces.Dict(observation_spaces)

        self.board = chess.Board()
        self._renderer: BoardRenderer | None = None
        self._pending_elapsed_seconds: float | None = None
        self._episode_done = False
        self._has_reset = False
        self._last_move: chess.Move | None = None
        self._outcome: dict[str, Any] | None = None
        self._trace: list[dict[str, Any]] = []

    @property
    def self_play(self) -> bool:
        return self.opponent is None

    @property
    def current_view_color(self) -> chess.Color:
        if self.perspective == "white":
            return chess.WHITE
        if self.perspective == "black":
            return chess.BLACK
        if self.perspective == "agent" and not self.self_play:
            return self.agent_color
        return self.board.turn

    @property
    def episode_trace(self) -> tuple[dict[str, Any], ...]:
        return tuple(deepcopy(self._trace))

    def set_next_move_elapsed(self, elapsed_seconds: float) -> None:
        """
        Inject think time for exactly one subsequent step.

        This method exists for experiment runners and clock wrappers. Policies
        should not call it directly during benchmark evaluation.
        """
        elapsed = float(elapsed_seconds)
        if not np.isfinite(elapsed) or elapsed < 0.0:
            raise ValueError("elapsed_seconds must be finite and non-negative")
        if self._pending_elapsed_seconds is not None:
            raise RuntimeError("elapsed time is already pending for the next step")
        self._pending_elapsed_seconds = elapsed

    def _clear_pending_elapsed(self) -> None:
        """Clear an injection when an outer wrapper rejects an action."""
        self._pending_elapsed_seconds = None

    def step_timed(
        self, action: int, elapsed_seconds: float
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Explicit deterministic timing API for experiment orchestration."""
        self.set_next_move_elapsed(elapsed_seconds)
        return self.step(action)

    def action_for_uci(self, uci: str) -> int:
        if uci == "claim_draw":
            return CLAIM_DRAW_ACTION
        move = chess.Move.from_uci(uci)
        return move_to_action(move, self.current_view_color)

    def uci_for_action(self, action: int) -> str:
        if action == CLAIM_DRAW_ACTION:
            return "claim_draw"
        return action_to_move(int(action), self.current_view_color).uci()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        fen = options.get("fen", chess.STARTING_FEN)

        try:
            board = chess.Board(fen)
        except ValueError as exc:
            raise ValueError(f"invalid reset FEN: {fen!r}") from exc
        if not board.is_valid():
            raise ValueError(f"reset FEN describes an invalid chess position: {fen!r}")
        if board.outcome(claim_draw=False) is not None:
            raise ValueError("reset FEN must describe a non-terminal position")

        self.board = board
        self.clock.reset()
        self._pending_elapsed_seconds = None
        self._episode_done = False
        self._has_reset = True
        self._last_move = None
        self._outcome = None
        self._trace = []

        reset_event = "reset"
        if not self.self_play and self.board.turn != self.agent_color:
            _, terminated, reset_event = self._play_opponent_turn()
            if terminated:
                raise RuntimeError(
                    "opponent ended the episode during reset; Gymnasium reset() "
                    "cannot return a terminal transition"
                )

        return self._observation(), self._info(event=reset_event)

    def step(
        self, action: int
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        if not self._has_reset:
            raise ResetNeeded("reset() must be called before step()")
        if self._episode_done:
            raise ResetNeeded("episode has ended; call reset() before another step()")
        if not self.self_play and self.board.turn != self.agent_color:
            raise RuntimeError("environment returned control on the opponent's turn")

        actor = self.board.turn
        elapsed = self._consume_elapsed()

        if self.clock.charge(actor, elapsed):
            self._record_decision(
                actor=actor,
                source="agent",
                action=action,
                move=None,
                san=None,
                elapsed=elapsed,
                event="timeout",
            )
            reward = self._finish(
                winner=self._timeout_winner(actor),
                termination="timeout",
                reward_actor=actor,
            )
            return (
                self._observation(),
                reward,
                True,
                False,
                self._info(event="timeout", agent_elapsed_seconds=elapsed),
            )

        if not self.action_space.contains(action):
            return self._illegal_action(actor, action, elapsed, "action_out_of_bounds")
        action = int(action)

        if action == CLAIM_DRAW_ACTION:
            if not self.board.can_claim_draw():
                return self._illegal_action(
                    actor, action, elapsed, "illegal_draw_claim"
                )
            outcome = self.board.outcome(claim_draw=True)
            if outcome is None:
                raise RuntimeError(
                    "python-chess accepted a draw claim without an outcome"
                )
            self._record_decision(
                actor=actor,
                source="agent",
                action=action,
                move=None,
                san=None,
                elapsed=elapsed,
                event="draw_claim",
            )
            reward = self._finish_chess_outcome(outcome, actor)
            return (
                self._observation(),
                reward,
                True,
                False,
                self._info(event="draw_claim", agent_elapsed_seconds=elapsed),
            )

        move = action_to_move(action, self.current_view_color)
        if move not in self.board.legal_moves:
            return self._illegal_action(actor, action, elapsed, "illegal_move")

        san = self.board.san(move)
        self.board.push(move)
        self.clock.complete_move(actor)
        self._last_move = move
        self._record_decision(
            actor=actor,
            source="agent",
            action=action,
            move=move,
            san=san,
            elapsed=elapsed,
            event="move",
        )

        outcome = self.board.outcome(claim_draw=False)
        if outcome is not None:
            reward = self._finish_chess_outcome(outcome, actor)
            return (
                self._observation(),
                reward,
                True,
                False,
                self._info(
                    event=self._outcome["termination"],
                    agent_elapsed_seconds=elapsed,
                ),
            )

        opponent_elapsed: float | None = None
        if not self.self_play:
            opponent_elapsed, terminated, event = self._play_opponent_turn()
            if terminated:
                reward = self._reward_for_outcome(actor)
                return (
                    self._observation(),
                    reward,
                    True,
                    False,
                    self._info(
                        event=event,
                        agent_elapsed_seconds=elapsed,
                        opponent_elapsed_seconds=opponent_elapsed,
                    ),
                )

        return (
            self._observation(),
            0.0,
            False,
            False,
            self._info(
                event="move",
                agent_elapsed_seconds=elapsed,
                opponent_elapsed_seconds=opponent_elapsed,
            ),
        )

    def render(self) -> str | np.ndarray | None:
        if self.render_mode is None:
            return None
        if self.render_mode == "ansi":
            return self.board.unicode(
                borders=True,
                orientation=self.current_view_color,
            )
        return self._render_rgb()

    def close(self) -> None:
        self._renderer = None

    def _consume_elapsed(self) -> float:
        elapsed = (
            0.0
            if self._pending_elapsed_seconds is None
            else self._pending_elapsed_seconds
        )
        self._pending_elapsed_seconds = None
        return elapsed

    def _illegal_action(
        self,
        actor: chess.Color,
        action: Any,
        elapsed: float,
        event: str,
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        self._record_decision(
            actor=actor,
            source="agent",
            action=action,
            move=None,
            san=None,
            elapsed=elapsed,
            event=event,
        )
        self._finish(
            winner=not actor,
            termination=event,
            reward_actor=actor,
        )
        return (
            self._observation(),
            self.illegal_move_reward,
            True,
            False,
            self._info(event=event, agent_elapsed_seconds=elapsed),
        )

    def _play_opponent_turn(self) -> tuple[float, bool, str]:
        if self.opponent is None:
            raise RuntimeError("no opponent policy is configured")

        actor = self.board.turn
        raw_decision = self.opponent.select_move(self.board.copy(), self.np_random)
        decision = (
            OpponentDecision(raw_decision)
            if isinstance(raw_decision, chess.Move)
            else raw_decision
        )
        if not isinstance(decision, OpponentDecision):
            raise TypeError("opponent must return OpponentDecision or chess.Move")

        elapsed = decision.elapsed_seconds
        if self.clock.charge(actor, elapsed):
            self._record_decision(
                actor=actor,
                source="opponent",
                action=None,
                move=None,
                san=None,
                elapsed=elapsed,
                event="opponent_timeout",
            )
            self._finish(
                winner=self._timeout_winner(actor),
                termination="timeout",
                reward_actor=self.agent_color,
            )
            return elapsed, True, "opponent_timeout"

        move = decision.move
        if move not in self.board.legal_moves:
            raise RuntimeError(
                f"opponent policy returned an illegal move: {move.uci()}"
            )

        san = self.board.san(move)
        self.board.push(move)
        self.clock.complete_move(actor)
        self._last_move = move
        self._record_decision(
            actor=actor,
            source="opponent",
            action=None,
            move=move,
            san=san,
            elapsed=elapsed,
            event="opponent_move",
        )

        outcome = self.board.outcome(claim_draw=False)
        if outcome is not None:
            self._finish_chess_outcome(outcome, self.agent_color)
            return elapsed, True, self._outcome["termination"]
        return elapsed, False, "opponent_move"

    def _finish_chess_outcome(
        self, outcome: chess.Outcome, reward_actor: chess.Color
    ) -> float:
        return self._finish(
            winner=outcome.winner,
            termination=outcome.termination.name.lower(),
            reward_actor=reward_actor,
        )

    def _timeout_winner(self, flagged_color: chess.Color) -> chess.Color | None:
        winner = not flagged_color
        return None if self.board.has_insufficient_material(winner) else winner

    def _finish(
        self,
        *,
        winner: chess.Color | None,
        termination: str,
        reward_actor: chess.Color,
    ) -> float:
        self._episode_done = True
        result = (
            "1/2-1/2" if winner is None else ("1-0" if winner == chess.WHITE else "0-1")
        )
        self._outcome = {
            "winner": color_name(winner),
            "termination": termination,
            "result": result,
        }
        return self._reward_for_outcome(reward_actor)

    def _reward_for_outcome(self, reward_actor: chess.Color) -> float:
        if self._outcome is None or self._outcome["winner"] is None:
            return 0.0
        winner = parse_color(self._outcome["winner"])
        perspective = self.agent_color if not self.self_play else reward_actor
        return 1.0 if winner == perspective else -1.0

    def _record_decision(
        self,
        *,
        actor: chess.Color,
        source: str,
        action: Any,
        move: chess.Move | None,
        san: str | None,
        elapsed: float,
        event: str,
    ) -> None:
        normalized_action = (
            int(action) if isinstance(action, (int, np.integer)) else repr(action)
        )
        self._trace.append(
            {
                "decision_index": len(self._trace),
                "ply": len(self.board.move_stack),
                "actor": color_name(actor),
                "source": source,
                "action": normalized_action,
                "uci": None if move is None else move.uci(),
                "san": san,
                "elapsed_seconds": elapsed,
                "remaining_seconds_after": self.clock.remaining(actor),
                "event": event,
            }
        )

    def _observation(self) -> dict[str, np.ndarray]:
        view_color = self.current_view_color
        mask = (
            np.zeros(ACTION_COUNT, dtype=np.int8)
            if self._episode_done
            else legal_action_mask(self.board, view_color)
        )
        observation = {
            "board": encode_board(self.board, view_color),
            "state": encode_rule_state(self.board),
            "clocks": self.clock.as_array(),
            "action_mask": mask,
        }
        if self.include_board_image:
            observation["board_image"] = self._render_rgb()
        return observation

    def _render_rgb(self) -> np.ndarray:
        if self._renderer is None:
            self._renderer = BoardRenderer(self.image_size)
        return self._renderer.render(
            self.board,
            self.current_view_color,
            self._last_move,
        )

    def _info(self, *, event: str, **timing: Any) -> dict[str, Any]:
        legal_moves = (
            ()
            if self._episode_done
            else tuple(move.uci() for move in self.board.legal_moves)
        )
        return {
            "event": event,
            "fen": self.board.fen(),
            "turn": color_name(self.board.turn),
            "view": color_name(self.current_view_color),
            "mode": "self_play" if self.self_play else "vs_opponent",
            "remaining_seconds": self.clock.as_dict(),
            "legal_moves_uci": legal_moves,
            "can_claim_draw": bool(
                not self._episode_done and self.board.can_claim_draw()
            ),
            "last_move_uci": (
                None if self._last_move is None else self._last_move.uci()
            ),
            "outcome": deepcopy(self._outcome),
            "trace_length": len(self._trace),
            **{key: value for key, value in timing.items() if value is not None},
        }

from __future__ import annotations

import time

from gym_bullet_chess import (
    BulletChessEnv,
    RealTimeClock,
    UCIActionWrapper,
    format_position_for_llm,
)


def main() -> None:
    env = RealTimeClock(
        UCIActionWrapper(
            BulletChessEnv(
                initial_seconds=10.0,
                include_board_image=True,
            )
        )
    )
    _, info = env.reset(seed=0)

    while True:
        print(format_position_for_llm(info))
        time.sleep(0.05)
        action = info["legal_moves_uci"][0]
        _, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            print(f"reward={reward} outcome={info['outcome']}")
            break

    env.close()


if __name__ == "__main__":
    main()

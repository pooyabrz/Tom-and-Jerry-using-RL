import argparse

from .baselines import BOTS
from .env import ROLES
from .evaluation import evaluate
from .training import train


def main():
    parser = argparse.ArgumentParser(prog="python -m pursuit")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("config")
    training.add_argument("out")
    evaluation = commands.add_parser("eval")
    play = commands.add_parser("play")
    for cmd in (evaluation, play):
        cmd.add_argument("--checkpoint")
        cmd.add_argument(
            "--sample",
            action="store_true",
            help="Sample the focal PPO or SAC policy with a separate seeded RNG",
        )
        cmd.add_argument(
            "--role", choices=ROLES, default="tom", help="Role controlled by the agent"
        )
        cmd.add_argument(
            "--bot", choices=BOTS, default="astar" if cmd is evaluation else None
        )
        cmd.add_argument("--seed", type=int, default=100000)
        cmd.add_argument("--port", type=int, default=8765)
    evaluation.add_argument("--episodes", type=int, default=10)
    evaluation.add_argument("--out", default="runs/eval")
    evaluation.add_argument("--prior", nargs="*", default=[])
    evaluation.add_argument("--target", type=float, default=1100)
    evaluation.add_argument("--curve", action="store_true")
    evaluation.add_argument("--play", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        return train(args.config, args.out)
    if args.command == "eval":
        evaluate(args)
        if not args.play:
            return
    from .demo import serve

    serve(args)


if __name__ == "__main__":
    main()

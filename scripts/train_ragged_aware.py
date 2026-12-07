"""Launch the paper's direct Ragged-aware baseline on a matched local dataset."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from ep_loop.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda', choices=['cuda'])
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    from ep_loop.fastpath.ra_training import train

    train(load_config(args.config), args.output, args.resume)


if __name__ == '__main__':
    main()

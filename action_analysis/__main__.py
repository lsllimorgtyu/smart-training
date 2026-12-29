"""CLI 入口：python -m action_analysis [--bootstrap | --dataset DIR | --from-db | --status]"""

import sys

from .train import main

if __name__ == "__main__":
    sys.exit(main())

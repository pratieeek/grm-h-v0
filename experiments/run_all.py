# Run both experiments.
# Usage from the v0.1 folder:  .venv/bin/python experiments/run_all.py
import os
import sys

# So this also works when run as a module or from another folder,
# not only when python puts experiments/ on the path for us.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import memory_test
import pong_test

if __name__ == "__main__":
    print("== memory ==")
    memory_test.main()
    print("\n== pong ==")
    pong_test.main()

"""Entry point of the bee-colony multimodal VAE: python APPLSCI_WINTER/NEURAL_NETS/run_nn.py --help"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from beehive.pipeline import main  # noqa: E402

if __name__ == "__main__":
    main()

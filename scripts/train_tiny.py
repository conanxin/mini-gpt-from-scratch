from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_gpt.train import train_tiny


if __name__ == "__main__":
    train_tiny(steps=50)


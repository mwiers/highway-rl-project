"""Study entry point; shared diagnostic implementation stays in scripts/."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from review_pretrained_repeats import main

if __name__ == "__main__":
    main()

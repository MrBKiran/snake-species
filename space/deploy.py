"""Create the Hugging Face Space and upload only the files the app needs. Sign in first: hf auth login.

  .\\.venv\\Scripts\\python space\\deploy.py [--private]
"""
import argparse
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parents[1]


def files() -> dict[str, Path]:
    """{path in the Space: local file}. An explicit list, so no photo, cache or secret is ever uploaded."""
    same = ["space/space.py", "app/app.py", "app/style.css", "src/snakeid/countries.json", "data/processed/species_info.csv",
            "data/processed/country_priors.npz", "models/linear_head.npz"]
    same += [p.relative_to(ROOT).as_posix() for p in (ROOT / "src" / "snakeid").rglob("*.py")]
    chosen = {name: ROOT / name for name in same}
    chosen |= {"README.md": ROOT / "space" / "README.md", "requirements.txt": ROOT / "space" / "requirements.txt"}
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private", action="store_true", help="only you can open the Space")
    args = parser.parse_args()
    api = HfApi()
    repo = f"{api.whoami()['name']}/snake-species"
    api.create_repo(repo, repo_type="space", space_sdk="gradio", space_hardware="zero-a10g", private=args.private,
                    exist_ok=True)
    operations = [CommitOperationAdd(name, path) for name, path in files().items()]
    api.create_commit(repo, operations, commit_message="Deploy the app", repo_type="space")
    print(f"https://huggingface.co/spaces/{repo}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Publish a promoted Fucker adapter or merged model to Hugging Face Hub."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="owner/model-id")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--promotion", type=Path, required=True)
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--token-env", default="HF_TOKEN")
    parser.add_argument("--commit-message", default="Publish promoted Fucker candidate")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.model_dir.is_dir():
        parser.error(f"Model directory missing: {args.model_dir}")
    promotion = json.loads(args.promotion.read_text(encoding="utf-8"))
    if promotion.get("status") != "complete":
        parser.error("Promotion report is not complete")
    candidates = promotion.get("candidates", [])
    best = promotion.get("best")
    if not best:
        parser.error("Promotion report has no selected candidate")

    token = os.environ.get(args.token_env)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "repo": args.repo,
                          "model_dir": str(args.model_dir),
                          "promotion_status": promotion.get("status"),
                          "best": best["name"], "private": args.private}, indent=2))
        return
    if not token:
        parser.error(f"Set {args.token_env} and do not put it in Git")

    try:
        from huggingface_hub import HfApi, ModelCard, ModelCardData
    except ImportError:
        raise SystemExit("Install huggingface_hub in model/.venv")

    card = ModelCard.from_template(
        ModelCardData(
            language="en", license="apache-2.0",
            base_model="Qwen/Qwen2.5-Coder-1.5B-Instruct",
            tags=["brainfuck", "code-generation", "qLoRA", "esolang"],
        ),
        template_path=None,
        model_name=args.repo.rsplit("/", 1)[-1],
        model_description=(
            "A verified Brainfuck generation model candidate. Promotion is based on "
            "Tritium-executed benchmark pass counts, not training loss alone."
        ),
    )
    card_text = str(card)
    (args.model_dir / "README.md").write_text(card_text, encoding="utf-8")

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo,
        folder_path=str(args.model_dir),
        repo_type="model",
        revision=args.revision,
        commit_message=args.commit_message,
    )
    print(json.dumps({"repo": args.repo, "revision": args.revision,
                      "private": args.private, "selected": best["name"]}, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v gh >/dev/null; then
  echo 'Install GitHub CLI from https://cli.github.com/, then run gh auth login --hostname github.com.' >&2
  exit 2
fi
gh auth status --hostname github.com
account=$(gh api user --jq .login)
repo="$account/flow-matching-error-analysis"
if [[ -n "$(git status --porcelain)" ]]; then
  echo 'Working tree has uncommitted changes; review and commit them before publishing.' >&2
  exit 3
fi
if gh repo view "$repo" --json nameWithOwner,isPrivate >/dev/null 2>&1; then
  gh repo view "$repo" --json nameWithOwner,isPrivate,url,description
  echo 'Repository already exists. Inspect its contents and history before connecting or pushing; no changes made.' >&2
  exit 4
fi
# Creation fails safely if an existing repository could not be inspected.
gh repo create "$repo" --private --description 'A theoretical and empirical study of numerical integration and distributional errors in Flow Matching.' --source . --remote origin --push
gh repo view "$repo" --json url,isPrivate

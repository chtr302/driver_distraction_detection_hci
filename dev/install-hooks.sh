#!/bin/sh
# Install the repo's git hooks (dev/hooks) into this clone; worktrees of this clone share them.
set -e
hooks=$(git rev-parse --path-format=absolute --git-common-dir)/hooks
cp dev/hooks/pre-commit "$hooks/pre-commit"
chmod +x "$hooks/pre-commit"
echo "installed pre-commit into $hooks"

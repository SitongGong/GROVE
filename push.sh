#!/usr/bin/env bash
# 推送到 GitHub。先 `source env.sh` 载入 GITHUB_TOKEN,再执行本脚本。
# token 只在本次 push 的 URL 里出现,不写入 .git/config,也不留在 shell 历史。
set -euo pipefail

: "${GITHUB_TOKEN:?未设置 GITHUB_TOKEN —— 请先执行: source env.sh}"
: "${GITHUB_USER:=SitongGong}"
: "${GITHUB_REPO:=GROVE}"

BRANCH="$(git rev-parse --abbrev-ref HEAD)"

# 确保凭证文件不会被提交
if git ls-files --error-unmatch env.sh >/dev/null 2>&1; then
  echo "✗ env.sh 被 git 跟踪了,中止推送" >&2
  exit 1
fi

echo "→ 推送 ${BRANCH} 到 ${GITHUB_USER}/${GITHUB_REPO}"
git push "https://${GITHUB_USER}:${GITHUB_TOKEN}@github.com/${GITHUB_USER}/${GITHUB_REPO}.git" "${BRANCH}"

echo "✓ 完成。请到 GitHub 撤销这枚 token 并重新生成:"
echo "  Settings → Developer settings → Personal access tokens"

#!/bin/bash
# scan.sh [DIR]: privacy and secret scan of every tracked or untracked-but-not-ignored text file under DIR
# (default: the repo), and with --history of every commit too. Prints each hit; exit 0 = 0 hits, 1 = hits.
# Built-in patterns: home paths, private/tailnet IPs, tailnet names, emails, key and token shapes.
# Extra patterns (host names, user names, internal project names): one extended regex per line in
# .scan-names (git-ignored, keep it local). Usage: tools/scan.sh [--history] [DIR]
HIST=0; [ "$1" = "--history" ] && { HIST=1; shift; }
DIR=${1:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$DIR" || exit 2
P=(
  '/home/[a-z_][a-z0-9_-]*/' '/Users/[A-Za-z0-9_.-]+/' 'C:\\Users\\' '/root/'
  '(^|[^0-9.])(10\.[0-9]{1,3}|192\.168|172\.(1[6-9]|2[0-9]|3[01]))\.[0-9]{1,3}\.[0-9]{1,3}([^0-9]|$)'
  '(^|[^0-9.])100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]{1,3}\.[0-9]{1,3}([^0-9]|$)'
  '\.ts\.net' 'tailscale' '\.local([^A-Za-z0-9_]|$)'
  '[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}'
  '(api[_-]?key|secret|passwd|password|bearer)[A-Za-z_]*[ ]*[=:][ ]*["'"'"'][^"'"'"' ]+'
  'ghp_[A-Za-z0-9]{20,}' 'github_pat_[A-Za-z0-9_]{20,}' 'hf_[A-Za-z0-9]{30,}' 'sk-[A-Za-z0-9]{20,}' 'AKIA[0-9A-Z]{16}'
  'BEGIN [A-Z ]*PRIVATE KEY' 'token[ ]*[=:][ ]*["'"'"'][A-Za-z0-9_./+-]{12,}'
)
[ -f .scan-names ] && while IFS= read -r l; do [ -n "$l" ] && P+=("$l"); done < .scan-names
RE=$(IFS='|'; echo "${P[*]}")
n=0
if [ $HIST = 1 ]; then
  # file contents of every commit, then author/committer/message of every commit
  for c in $(git rev-list --all); do
    h=$(git grep -aEIn -e "$RE" "$c" -- . ':!tools/scan.sh' | grep -v 'noreply@')
    [ -n "$h" ] && { echo "$h"; n=$((n + $(echo "$h" | wc -l))); }
    h=$(git show -s --format='%an %ae %cn %ce%n%B' "$c" | sed -E 's/[A-Za-z0-9._-]+@users\.noreply\.[a-z.]+//g; s/noreply@anthropic\.com//g' | grep -aEn -e "$RE")
    [ -n "$h" ] && { echo "== meta $c"; echo "$h"; n=$((n + $(echo "$h" | wc -l))); }
  done
else
  while read -r f; do
    [ "$f" = tools/scan.sh ] && continue
    h=$(grep -aEIn -- "$RE" "$f" | grep -v 'noreply@')
    [ -n "$h" ] && { echo "$h" | sed "s#^#$f:#"; n=$((n + $(echo "$h" | wc -l))); }
  done < <(git ls-files -co --exclude-standard)
fi
echo "scan.sh: $n hits"
[ $n = 0 ]

#!/bin/bash
. /opt/cut/h/lib.sh
mkdir -p "$W/sample"
printf 'def hmig_sample_function():\n    return 1\n\n\nclass HmigSample:\n    pass\n\n\ndef caller():\n    return hmig_sample_function()\n' > "$W/sample/mod.py"
G="$W/origin.git"
git init -q --bare "$G"
to 900 git --git-dir="$G" fetch -q "https://github.com/$GITHUB_REPOSITORY.git" \
  '+refs/heads/main:refs/heads/main' '+refs/heads/candidate/v1.1.0:refs/keep/cand-src' '+refs/tags/*:refs/tags/*' || die "fetch fork"
git --git-dir="$G" symbolic-ref HEAD refs/heads/main
git --git-dir="$G" config uploadpack.allowFilter true
git --git-dir="$G" config uploadpack.allowAnySHA1InWant true
old=$(git --git-dir="$G" rev-parse refs/heads/main)
prev=$(git --git-dir="$G" rev-parse 'refs/heads/main^')
src=$(git --git-dir="$G" rev-parse refs/keep/cand-src)
prepm=$(git --git-dir="$G" rev-parse '39fc142b7e6^1') || die "pre-PM commit"
tree=$(git --git-dir="$G" rev-parse "$src^{tree}")
if [ -s "$H/fix.patch" ]; then
  export GIT_INDEX_FILE="$W/idx"
  git --git-dir="$G" read-tree "$src"
  git --git-dir="$G" apply --cached "$H/fix.patch" || die "apply fix.patch to the candidate tree"
  tree=$(git --git-dir="$G" write-tree)
  unset GIT_INDEX_FILE
  info "fix.patch applied to the candidate tree" "$(grep -c '^diff --git' "$H/fix.patch") file(s)"
fi
cand=$(git --git-dir="$G" commit-tree "$tree" -p "$old" -p "$src" -m "Merge candidate/v1.1.0") || die "commit-tree"
git --git-dir="$G" update-ref refs/keep/old "$old"
git --git-dir="$G" update-ref refs/keep/prev "$prev"
git --git-dir="$G" update-ref refs/keep/prepm "$prepm"
git --git-dir="$G" update-ref refs/keep/candidate "$cand"
info "commits" "prev=${prev:0:11} old-main=${old:0:11} candidate-branch=${src:0:11} merge-on-main=${cand:0:11}"
{ echo "export OLD=$old PREV=$prev PREPM=$prepm CAND=$cand"; } >> "$W/env.sh"
API_KEY="$(openssl rand -hex 24)"
echo "export API_KEY=$API_KEY" >> "$W/env.sh"
setsid nohup python3 -I "$H/fake_llm.py" "$W" > "$OUT/fake.log" 2>&1 < /dev/null &
sleep 2
expect "fake model is up" "" curl -sf -m 5 -o /dev/null http://127.0.0.1:8099/v1/models
exit 0

#!/bin/bash
# Runs as the runner's root (sudo) before anything else: harness, root's user manager, gh stub.
set -x
mkdir -p /opt/cut/h /opt/cut/out
cp -r server-e2e/. /opt/cut/h/
chmod -R a+rX /opt/cut
chmod +x /opt/cut/h/*.sh
loginctl enable-linger root
systemctl start user@0.service
systemctl start cron
systemctl is-active cron user@0.service
# The server's GitHub account can push to the fork. Simulated: a gh that answers so, no network.
for gh in /usr/bin/gh /usr/local/bin/gh; do
  [ -e "$gh" ] && mv "$gh" "$gh.real"
  cat > "$gh" <<'EOF'
#!/bin/sh
case "$*" in
  "api user"*) echo hmig-owner ;;
  "api repos/"*) echo '{"admin":false,"maintain":false,"push":true,"pull":true}' ;;
esac
exit 0
EOF
  chmod 755 "$gh"
done
mkdir -p /root/.config/gh
printf 'github.com:\n    oauth_token: dummy\n    user: hmig-owner\n' > /root/.config/gh/hosts.yml
ls -ld /root /root/.local 2>/dev/null
exit 0

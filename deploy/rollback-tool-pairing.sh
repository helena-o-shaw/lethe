#!/usr/bin/env bash
set -euo pipefail
# Run as the lethe user (NOT sudo). Restores the original ExecStart.
[[ "$(id -un)" == lethe ]] || { echo 'Run as user lethe, without sudo' >&2; exit 2; }
unit=/home/lethe/.config/systemd/user/lethe.service.d/90-tool-pairing.conf
backup=/home/lethe/.lethe/backups/tool-pairing-20261209/original-lethe
original=7eff21ee2321a412ddff37169f2935f2e272cd678976b00c30ab6bad5a06d659
[[ -f "$backup" ]] || { echo 'Original backup missing; refusing rollback' >&2; exit 3; }
[[ "$(sha256sum "$backup" | cut -d' ' -f1)" == "$original" ]] || { echo 'Original backup checksum mismatch' >&2; exit 4; }
[[ "$(sha256sum /usr/local/bin/lethe | cut -d' ' -f1)" == "$original" ]] || { echo 'Original /usr/local/bin/lethe changed; stop and review' >&2; exit 5; }
rm -f "$unit"
systemctl --user daemon-reload
systemctl --user restart lethe
sleep 4
systemctl --user is-active --quiet lethe || { echo 'Service not active after rollback' >&2; exit 6; }
systemctl --user show lethe -p MainPID -p ExecStart --no-pager
[[ "$(systemctl --user show lethe -p ExecStart --value)" == *'/usr/local/bin/lethe'* ]] || { echo 'Original executable not active' >&2; exit 7; }
echo 'Rollback complete. Backup and staged candidate retained.'

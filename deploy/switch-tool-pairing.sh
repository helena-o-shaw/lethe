#!/usr/bin/env bash
set -euo pipefail
# Run as the lethe user (NOT sudo). Changes only the lethe user service.
[[ "$(id -un)" == lethe ]] || { echo 'Run as user lethe, without sudo' >&2; exit 2; }
repo=/home/lethe/lethe
candidate="$repo/target/debug/lethe"
expected=84b1c317d730e63ad3f5e267d68cab000291384649c29f75d8e19459c17a0905
original=7eff21ee2321a412ddff37169f2935f2e272cd678976b00c30ab6bad5a06d659
slot=/home/lethe/.lethe/bin/lethe-tool-pairing-20261208
backup=/home/lethe/.lethe/backups/tool-pairing-20261209
unit_dir=/home/lethe/.config/systemd/user/lethe.service.d
unit="$unit_dir/90-tool-pairing.conf"
[[ -f "$candidate" && -f /usr/local/bin/lethe ]] || { echo 'Missing candidate or original binary' >&2; exit 3; }
[[ "$(sha256sum "$candidate" | cut -d' ' -f1)" == "$expected" ]] || { echo 'Candidate checksum mismatch' >&2; exit 4; }
[[ "$(sha256sum /usr/local/bin/lethe | cut -d' ' -f1)" == "$original" ]] || { echo 'Original binary changed; stop and review' >&2; exit 5; }
[[ ! -e "$unit" ]] || { echo "Override already exists: $unit" >&2; exit 6; }
mkdir -p "$backup" "$unit_dir"
cp -p /usr/local/bin/lethe "$backup/original-lethe"
printf '%s  %s\n' "$original" "$backup/original-lethe" | sha256sum -c - >/dev/null
install -m 755 "$candidate" "$slot.tmp"
mv -f "$slot.tmp" "$slot"
[[ "$(sha256sum "$slot" | cut -d' ' -f1)" == "$expected" ]] || { echo 'Staged checksum mismatch' >&2; exit 7; }
cat > "$unit.tmp" <<EOT
[Service]
ExecStart=
ExecStart=$slot run --yolo
EOT
mv -f "$unit.tmp" "$unit"
printf 'Backup: %s\nStaged: %s\nOverride: %s\n' "$backup/original-lethe" "$slot" "$unit"
echo 'Restarting user service. This TUI session may disconnect; use rollback script if health check fails.'
systemctl --user daemon-reload
systemctl --user restart lethe
sleep 4
systemctl --user is-active --quiet lethe || { echo 'Service not active; run rollback script' >&2; exit 8; }
systemctl --user show lethe -p MainPID -p ExecStart --no-pager
[[ "$(systemctl --user show lethe -p ExecStart --value)" == *"$slot"* ]] || { echo 'Wrong executable; run rollback' >&2; exit 9; }
echo 'Switched. Verify TUI + Telegram + tool call; rollback if any failure.'

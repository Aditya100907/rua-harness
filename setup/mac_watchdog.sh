#!/bin/bash
# Mac watchdog for the Claude Code experiment session (Adi, Nov 29: four stalls of 5, 9, 17 and 9 hours).
#
#   bash setup/mac_watchdog.sh start    # tmux session "rua": Claude in a restart loop + watchdog + caffeinate
#   bash setup/mac_watchdog.sh attach   # watch or type into Claude (detach: Ctrl-b then d)
#   bash setup/mac_watchdog.sh status   # heartbeat age, last watchdog actions
#   bash setup/mac_watchdog.sh stop     # stop everything (Claude exits; helpers it started stop too)
#   bash setup/mac_watchdog.sh ensure   # start unless running or STOP file present (launchd runs this every 5 min)
#   bash setup/mac_watchdog.sh install  # LaunchAgent com.rua.watchdog: survives the Claude session, logout, reboot
#   bash setup/mac_watchdog.sh uninstall
#
# Standby (Nov 30): when the loop starts while another Claude session is active (heartbeat fresher than
# STALE_MIN), it does not start a second Claude; it waits until the heartbeat goes stale (that session ended or
# stalled), then starts `claude --continue`, which picks up the newest conversation. Nudges and restarts only
# act on the tmux Claude ($RUNF present), never on a session outside tmux.
#
# Heartbeat: the modification time of the newest main-session transcript in Claude's project folder
# (~/.claude/projects/<repo>/*.jsonl; subagent transcripts live in subfolders and do not count). It changes
# whenever the main session reads a tool result or writes a reply, and stays still when the session stalls.
# Escalation when the heartbeat is older than STALE_MIN (15) minutes:
#   1st and 2nd time: type a nudge into the Claude pane (it arrives as a user message and starts a turn);
#   3rd time (still stale NUDGE_GAP_MIN after the 2nd nudge): kill and restart Claude with --continue.
# Every action shows a macOS notification, speaks a short message and is logged to $LOGF.
# The Claude loop restarts Claude with --continue when it exits; touch $STOPF to end the loop.
set -u
REPO=${REPO:-/Users/aditya/apollo-lab/rua-harness}
PROJ_DIR=${PROJ_DIR:-$HOME/.claude/projects/-Users-aditya-apollo-lab-rua-harness}
SESSION=${SESSION:-rua}
STALE_MIN=${STALE_MIN:-15}
NUDGE_GAP_MIN=${NUDGE_GAP_MIN:-15}
CHECK_S=${CHECK_S:-60}
LOGD=${LOGD:-$HOME/apollo-lab/runs}
LOGF=$LOGD/mac_watchdog.log
STOPF=$LOGD/mac_watchdog.STOP
RUNF=$LOGD/mac_watchdog.RUNNING
PLIST=$HOME/Library/LaunchAgents/com.rua.watchdog.plist
export PATH=$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH
CLAUDE_CMD=${CLAUDE_CMD:-claude --permission-mode auto}
TMUX_BIN=${TMUX_BIN:-/opt/homebrew/bin/tmux}
NUDGE="Watchdog (outside your session): no activity for ${STALE_MIN} minutes. Resume the standing-orders cycle now: read docs/STANDING_ORDERS.md if needed, check running helpers and the cluster, restart your 10-minute timer, and keep working. Log the gap in docs/experiment_log.md."
mkdir -p "$LOGD"

log() { echo "$(date '+%F %T') $*" >> "$LOGF"; }
alert() {
  log "ALERT $*"
  osascript -e "display notification \"$*\" with title \"rua watchdog\"" >/dev/null 2>&1 || true
  say "rua watchdog. $*" >/dev/null 2>&1 &
}
# Other sessions that share this project folder (the research agent, Nov 30) must not count as our heartbeat:
# $EXCLF lists their session ids, one per line. $SIDF holds our session id; restarts resume it.
EXCLF=$LOGD/mac_watchdog.exclude
SIDF=$LOGD/mac_watchdog.session_id
heartbeat_age_s() {
  local f; f=$(ls -t "$PROJ_DIR"/*.jsonl 2>/dev/null | grep -v -F -f <(cat "$EXCLF" 2>/dev/null; echo __none__) | head -1)
  [ -n "$f" ] || { echo 999999; return; }
  echo $(( $(date +%s) - $(stat -f %m "$f") ))
}

claude_loop() {   # runs in tmux window "claude"
  cd "$REPO" || exit 1
  local n=0 recent=()
  rm -f "$RUNF"
  while [ ! -e "$STOPF" ] && [ "$(heartbeat_age_s)" -lt $((STALE_MIN * 60)) ]; do
    [ $n = 0 ] && log "loop: standby, another session is active (heartbeat $(heartbeat_age_s)s)"
    n=-1; sleep "$CHECK_S"
  done
  [ $n = -1 ] && alert "The outside session went quiet. Starting Claude in tmux with continue."
  n=0
  while true; do
    [ -e "$STOPF" ] && { log "loop: STOP file present, not restarting"; break; }
    n=$((n+1)); log "loop: start claude ($n) with --continue"
    touch "$RUNF"
    if [ -s "$SIDF" ]; then $CLAUDE_CMD --resume "$(head -1 "$SIDF")" || $CLAUDE_CMD --continue || $CLAUDE_CMD
    else $CLAUDE_CMD --continue || $CLAUDE_CMD; fi
    rm -f "$RUNF"
    log "loop: claude exited rc=$?"
    local now; now=$(date +%s)
    recent=($(for t in "${recent[@]}" $now; do [ $((now - t)) -lt 900 ] && echo $t; done))
    if [ ${#recent[@]} -ge 5 ]; then alert "Claude exited 5 times in 15 minutes. Backing off 30 minutes."; sleep 1800; recent=()
    else sleep 20; fi
  done
}

watchdog_loop() {   # runs in tmux window "watchdog"
  local nudges=0 last_action=0
  log "watchdog: started (stale ${STALE_MIN} min, check every ${CHECK_S} s)"
  while [ ! -e "$STOPF" ]; do
    local age now; age=$(heartbeat_age_s); now=$(date +%s)
    if [ ! -e "$RUNF" ]; then
      nudges=0                                # standby or between restarts: nothing in tmux to nudge
    elif [ "$age" -lt $((STALE_MIN * 60)) ]; then
      [ $nudges -gt 0 ] && log "watchdog: heartbeat fresh again (${age}s) after $nudges nudge(s)"
      nudges=0
    elif [ $((now - last_action)) -ge $((NUDGE_GAP_MIN * 60)) ] || [ $last_action = 0 ]; then
      if [ $nudges -lt 2 ]; then
        nudges=$((nudges+1)); last_action=$now
        "$TMUX_BIN" send-keys -t "$SESSION:claude" -l "$NUDGE" && sleep 1 && "$TMUX_BIN" send-keys -t "$SESSION:claude" Enter
        alert "No activity for $((age / 60)) minutes. Sent nudge $nudges."
      else
        nudges=0; last_action=$now
        alert "Still stalled after two nudges. Restarting Claude with continue."
        "$TMUX_BIN" respawn-pane -k -t "$SESSION:claude" "bash $REPO/setup/mac_watchdog.sh _loop"
      fi
    fi
    sleep "$CHECK_S"
  done
  log "watchdog: STOP file present, exiting"
}

case "${1:-}" in
  start)
    "$TMUX_BIN" has-session -t "$SESSION" 2>/dev/null && { echo "tmux session $SESSION already exists (bash $0 attach)"; exit 1; }
    rm -f "$STOPF"
    "$TMUX_BIN" new-session -d -s "$SESSION" -n claude -c "$REPO" "bash $REPO/setup/mac_watchdog.sh _loop"
    "$TMUX_BIN" new-window -d -t "$SESSION" -n watchdog "bash $REPO/setup/mac_watchdog.sh _watch"
    "$TMUX_BIN" new-window -d -t "$SESSION" -n awake "caffeinate -i -s"
    log "start: tmux session $SESSION (claude, watchdog, awake)"
    echo "started tmux session '$SESSION'. Attach: bash $0 attach   (detach: Ctrl-b then d)";;
  ensure)
    [ -e "$STOPF" ] && exit 0
    "$TMUX_BIN" has-session -t "$SESSION" 2>/dev/null && exit 0
    log "ensure: session $SESSION missing, starting"
    exec bash "$0" start;;
  install)
    mkdir -p "$(dirname "$PLIST")"
    cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>com.rua.watchdog</string>
  <key>ProgramArguments</key><array><string>/bin/bash</string><string>$REPO/setup/mac_watchdog.sh</string><string>ensure</string></array>
  <key>RunAtLoad</key><true/>
  <key>StartInterval</key><integer>300</integer>
  <key>AbandonProcessGroup</key><true/>
  <key>EnvironmentVariables</key><dict><key>PATH</key><string>$PATH</string><key>HOME</key><string>$HOME</string></dict>
  <key>StandardOutPath</key><string>$LOGD/mac_watchdog.launchd.log</string>
  <key>StandardErrorPath</key><string>$LOGD/mac_watchdog.launchd.log</string>
</dict></plist>
PL
    launchctl bootout gui/$(id -u)/com.rua.watchdog 2>/dev/null
    launchctl bootstrap gui/$(id -u) "$PLIST" && log "install: LaunchAgent loaded" && echo "installed $PLIST";;
  uninstall)
    launchctl bootout gui/$(id -u)/com.rua.watchdog 2>/dev/null; rm -f "$PLIST"; log "uninstall"; echo removed;;
  attach) exec "$TMUX_BIN" attach -t "$SESSION";;
  status)
    a=$(heartbeat_age_s); echo "heartbeat age: $((a / 60)) min $((a % 60)) s"
    "$TMUX_BIN" list-windows -t "$SESSION" 2>/dev/null || echo "no tmux session $SESSION"
    tail -5 "$LOGF" 2>/dev/null;;
  stop)
    touch "$STOPF"; log "stop requested"
    "$TMUX_BIN" kill-session -t "$SESSION" 2>/dev/null; echo "stopped";;
  _loop) claude_loop;;
  _watch) watchdog_loop;;
  *) sed -n 2,7p "$0"; exit 1;;
esac

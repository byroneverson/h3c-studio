package server

// The shutdown channel for `h3studio shutdown`: the server records its
// pid in sessions/studio.pid while it runs; the shutdown command reads
// the file, verifies the pid is really a studio process (pid reuse
// after a crash must not signal strangers), sends SIGTERM — the
// server's own graceful path cancels renders, unloads interactive
// h3.c, kills the shell terminal and removes its tunnel route — and
// waits for it to exit, escalating to SIGKILL only if it is wedged.

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// pidFileName is the studio.pid file inside sessions/.
const pidFileName = "studio.pid"

// stopWaitBudget bounds the SIGTERM wait. The server's graceful path is
// ~5 s of HTTP drain plus a few seconds of render/interactive/shell
// teardown; anything past this budget means it is wedged.
const stopWaitBudget = 15 * time.Second

// ErrStudioNotRunning means no live studio process was found.
var ErrStudioNotRunning = errors.New("h3 studio is not running")

// studioProcessMatch is the substring the target's process command name
// must contain for its pid to be treated as "our" studio. Guarded by
// ps(1) so a recycled pid never gets signalled. Tests override it.
var studioProcessMatch = "h3studio"

// StopOutcome describes what StopRunningServer did.
type StopOutcome int

const (
	// StopNotRunning: no server process (no pid file, dead or recycled
	// pid). Any stale pid file has been removed.
	StopNotRunning StopOutcome = iota
	// StopStopped: the server was running and exited on SIGTERM.
	StopStopped
	// StopKilled: the server ignored SIGTERM and was SIGKILLed. Its
	// cleanup (pid file, tunnel route) did not run; the caller should
	// finish it.
	StopKilled
)

// WritePidFile records the running server (pid, port, start time) in
// sessions/studio.pid. A failure here is not fatal — the server runs
// fine, `h3studio shutdown` just falls back to Ctrl+C / kill.
func WritePidFile(sessions string, port int) error {
	info := map[string]any{
		"pid":     os.Getpid(),
		"port":    port,
		"started": time.Now().Format(time.RFC3339),
	}
	return writeJSONAtomic(filepath.Join(sessions, pidFileName), info)
}

// ReadPidFile returns the recorded server, if the file exists and parses.
func ReadPidFile(sessions string) (pid, port int, ok bool) {
	data := readJSONObject(filepath.Join(sessions, pidFileName))
	pidF, pidOK := data["pid"].(float64)
	portF, portOK := data["port"].(float64)
	if !pidOK || pidF <= 0 {
		return 0, 0, false
	}
	if !portOK {
		return int(pidF), 0, true
	}
	return int(pidF), int(portF), true
}

// RemovePidFile deletes the pid file (missing file is not an error).
func RemovePidFile(sessions string) {
	_ = os.Remove(filepath.Join(sessions, pidFileName))
}

// StudioRunning reports whether a live studio process is recorded in the
// pid file (verified by process identity, so a recycled pid does not
// count). Used to refuse starting a second server on the same root.
func StudioRunning(sessions string) (pid, port int, running bool) {
	pid, port, ok := ReadPidFile(sessions)
	if !ok || !processAlive(pid) {
		return 0, 0, false
	}
	comm, alive := processCommand(pid)
	if !alive || !strings.Contains(comm, studioProcessMatch) {
		return 0, 0, false
	}
	return pid, port, true
}

// StopRunningServer shuts a running studio down through its pid file and
// waits for it to exit. The error is non-nil only for outcomes the
// caller should know about (a recycled pid, a server that survived
// SIGKILL); "not running" is an outcome, not a failure.
func StopRunningServer(sessions string) (StopOutcome, error) {
	pid, _, ok := ReadPidFile(sessions)
	path := filepath.Join(sessions, pidFileName)
	if !ok {
		return StopNotRunning, nil
	}
	if !processAlive(pid) {
		_ = os.Remove(path)
		return StopNotRunning, nil
	}
	if comm, _ := processCommand(pid); !strings.Contains(comm, studioProcessMatch) {
		// The pid was recycled by an unrelated process (studio crashed
		// without cleaning up). Remove the stale file; never signal it.
		_ = os.Remove(path)
		return StopNotRunning, fmt.Errorf("pid %d is %q, not h3 studio — stale pid file removed", pid, comm)
	}
	if err := syscall.Kill(pid, syscall.SIGTERM); err != nil {
		_ = os.Remove(path)
		return StopNotRunning, nil
	}
	// Wait for the process to exit or its pid file to disappear (the
	// server removes the file as the last step of its shutdown path —
	// this also covers zombie pids, which keep answering kill(0)).
	deadline := time.Now().Add(stopWaitBudget)
	for time.Now().Before(deadline) {
		if !processAlive(pid) || !fileExists(path) {
			_ = os.Remove(path) // idempotent with the server's own removal
			return StopStopped, nil
		}
		time.Sleep(100 * time.Millisecond)
	}
	// Wedged: kill it. Cleanup it never ran is the caller's problem.
	_ = syscall.Kill(pid, syscall.SIGKILL)
	for i := 0; i < 30; i++ {
		if !processAlive(pid) {
			_ = os.Remove(path)
			return StopKilled, errors.New("studio did not exit on SIGTERM within " + stopWaitBudget.String() + "; killed it")
		}
		time.Sleep(100 * time.Millisecond)
	}
	return StopKilled, fmt.Errorf("pid %d survived SIGKILL", pid)
}

func processAlive(pid int) bool {
	if syscall.Kill(pid, 0) != nil {
		return false
	}
	// kill(0) succeeds for zombies (dead but not yet reaped by their
	// parent); ps state Z means the process is effectively gone. If ps
	// is unavailable the state is "" and this degrades to kill(0).
	return !strings.HasPrefix(processState(pid), "Z")
}

// processCommand returns the process's command name via ps(1); alive
// reports whether the pid exists at all.
func processCommand(pid int) (comm string, alive bool) {
	out, err := exec.Command("ps", "-p", strconv.Itoa(pid), "-o", "comm=").Output()
	if err != nil {
		return "", false
	}
	return strings.TrimSpace(string(out)), true
}

// processState returns the ps(1) state character ("Z" = zombie: dead
// but not yet reaped, for which kill(0) still succeeds).
func processState(pid int) string {
	out, err := exec.Command("ps", "-p", strconv.Itoa(pid), "-o", "state=").Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

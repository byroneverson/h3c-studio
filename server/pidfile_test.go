package server

// Tests for the `h3studio shutdown` machinery: the pid file and the
// stop-running-server path (pidfile.go), plus the runner shutdown that
// cancels queued renders.

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func writeTestPidFile(t *testing.T, sessions string, pid, port int) {
	t.Helper()
	if err := writeJSONAtomic(filepath.Join(sessions, pidFileName),
		map[string]any{"pid": pid, "port": port, "started": "test"}); err != nil {
		t.Fatal(err)
	}
}

func TestPidFileRoundTrip(t *testing.T) {
	sessions := t.TempDir()
	if _, _, ok := ReadPidFile(sessions); ok {
		t.Fatal("ReadPidFile on a missing file = ok, want false")
	}
	writeTestPidFile(t, sessions, 4321, 8710)
	pid, port, ok := ReadPidFile(sessions)
	if !ok || pid != 4321 || port != 8710 {
		t.Fatalf("ReadPidFile = (%d, %d, %v), want (4321, 8710, true)", pid, port, ok)
	}
	RemovePidFile(sessions)
	if _, _, ok := ReadPidFile(sessions); ok {
		t.Fatal("ReadPidFile after RemovePidFile = ok, want false")
	}
	RemovePidFile(sessions) // missing file is not an error
}

func TestStopRunningServerNoFile(t *testing.T) {
	outcome, err := StopRunningServer(t.TempDir())
	if outcome != StopNotRunning || err != nil {
		t.Fatalf("StopRunningServer on no file = (%v, %v), want (StopNotRunning, nil)", outcome, err)
	}
}

func TestStopRunningServerStaleDeadPid(t *testing.T) {
	sessions := t.TempDir()
	// A pid that was never ours: spawn a process, let it exit, keep its
	// pid in the file.
	cmd := exec.Command("true")
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	pid := cmd.Process.Pid
	_ = cmd.Wait()
	writeTestPidFile(t, sessions, pid, 8710)
	outcome, err := StopRunningServer(sessions)
	if outcome != StopNotRunning || err != nil {
		t.Fatalf("StopRunningServer on a dead pid = (%v, %v), want (StopNotRunning, nil)", outcome, err)
	}
	if _, err := os.Stat(filepath.Join(sessions, pidFileName)); !os.IsNotExist(err) {
		t.Fatal("stale pid file must be removed")
	}
}

func TestStopRunningServerKillsTarget(t *testing.T) {
	sessions := t.TempDir()
	cmd := exec.Command("sleep", "30")
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = cmd.Process.Kill() })
	pid := cmd.Process.Pid
	writeTestPidFile(t, sessions, pid, 8710)

	// The identity guard would (correctly) refuse a real `sleep`; point
	// the matcher at it for the duration of this test.
	old := studioProcessMatch
	studioProcessMatch = "sleep"
	t.Cleanup(func() { studioProcessMatch = old })

	outcome, err := StopRunningServer(sessions)
	if outcome != StopStopped || err != nil {
		t.Fatalf("StopRunningServer = (%v, %v), want (StopStopped, nil)", outcome, err)
	}
	if processAlive(pid) {
		t.Fatal("target process survived SIGTERM")
	}
	if _, err := os.Stat(filepath.Join(sessions, pidFileName)); !os.IsNotExist(err) {
		t.Fatal("pid file must be removed after a successful stop")
	}
}

func TestStopRunningServerRefusesForeignPid(t *testing.T) {
	sessions := t.TempDir()
	cmd := exec.Command("sleep", "30")
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = cmd.Process.Kill() })
	pid := cmd.Process.Pid
	writeTestPidFile(t, sessions, pid, 8710)

	// Default matcher is "h3studio"; a plain `sleep` must not be touched.
	outcome, err := StopRunningServer(sessions)
	if outcome != StopNotRunning {
		t.Fatalf("StopRunningServer on a foreign pid = %v, want StopNotRunning", outcome)
	}
	if err == nil || !strings.Contains(err.Error(), "not h3 studio") {
		t.Fatalf("StopRunningServer error = %v, want a 'not h3 studio' complaint", err)
	}
	if !processAlive(pid) {
		t.Fatal("foreign process was signalled — the identity guard failed")
	}
	if _, err := os.Stat(filepath.Join(sessions, pidFileName)); !os.IsNotExist(err) {
		t.Fatal("stale pid file must be removed")
	}
}

func TestStudioRunning(t *testing.T) {
	sessions := t.TempDir()
	if _, _, running := StudioRunning(sessions); running {
		t.Fatal("StudioRunning on no file = true, want false")
	}
	cmd := exec.Command("sleep", "30")
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = cmd.Process.Kill() })
	writeTestPidFile(t, sessions, cmd.Process.Pid, 8710)
	if _, _, running := StudioRunning(sessions); running {
		t.Fatal("StudioRunning on a foreign process = true, want false")
	}
	old := studioProcessMatch
	studioProcessMatch = "sleep"
	t.Cleanup(func() { studioProcessMatch = old })
	pid, port, running := StudioRunning(sessions)
	if !running || pid != cmd.Process.Pid || port != 8710 {
		t.Fatalf("StudioRunning = (%d, %d, %v), want the recorded studio", pid, port, running)
	}
}

// TestRunnerShutdownCancelsQueued: a queued render must not survive a
// shutdown — the runner marks it cancelled and drops it from the queue.
func TestRunnerShutdownCancelsQueued(t *testing.T) {
	cfg := newTestConfig(t)
	// Built without NewRunner so no loop goroutine races the assertions.
	r := &Runner{cfg: cfg, events: NewBroker(), logs: NewLogSink(cfg), jobs: map[string]*Job{}}
	r.cond = sync.NewCond(&r.mu)
	job := &Job{ID: "q1", State: "queued", Profile: []ProfileRow{}}
	r.jobs["q1"] = job
	r.pending = []string{"q1"}

	r.Shutdown()

	if got := job.state(); got != "cancelled" {
		t.Errorf("queued job state = %q, want cancelled", got)
	}
	if len(r.pending) != 0 {
		t.Errorf("pending queue = %v, want empty", r.pending)
	}
}

// TestRunnerLoopExitsOnShutdown: the job loop must wake from its wait
// and exit when Shutdown runs, so no queued job can start during
// teardown.
func TestRunnerLoopExitsOnShutdown(t *testing.T) {
	cfg := newTestConfig(t)
	r := &Runner{cfg: cfg, events: NewBroker(), logs: NewLogSink(cfg), jobs: map[string]*Job{}}
	r.cond = sync.NewCond(&r.mu)
	done := make(chan struct{})
	go func() { r.loop(); close(done) }()
	// Let the loop park on cond.Wait before shutting down.
	time.Sleep(50 * time.Millisecond)
	r.Shutdown()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("job loop did not exit after Shutdown")
	}
}

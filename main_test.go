package main

// Tests for the shutdown subcommand's remote teardown (`shutdown
// --full`). A fake opentunnel CLI on a temp PATH stands in for the real
// one, so no test ever touches a live tunnel.

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"h3studio/server"
)

func writeFakeCLI(t *testing.T, dir, name, body string) {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, []byte("#!/bin/sh\n"+body), 0o755); err != nil {
		t.Fatal(err)
	}
}

func newSessionsDir(t *testing.T) string {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "sessions")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	return dir
}

func TestFullRemoteShutdown(t *testing.T) {
	t.Run("removes the route, disables remote, stops the service", func(t *testing.T) {
		dir := t.TempDir()
		log := filepath.Join(dir, "calls.log")
		writeFakeCLI(t, dir, "opentunnel", "echo \"$@\" >> \""+log+"\"\n")
		t.Setenv("PATH", dir)

		sessions := newSessionsDir(t)
		if err := server.SaveRemote(sessions, server.RemoteState{Enabled: true, Accepted: true, Route: "abc123"}); err != nil {
			t.Fatal(err)
		}

		fullRemoteShutdown(sessions)

		calls, _ := os.ReadFile(log)
		if !strings.Contains(string(calls), "route remove abc123") {
			t.Errorf("CLI calls = %q, want 'route remove abc123'", calls)
		}
		if !strings.Contains(string(calls), "down") {
			t.Errorf("CLI calls = %q, want 'down'", calls)
		}
		state := server.LoadRemote(sessions)
		if state.Enabled {
			t.Error("remote should be disabled after --full")
		}
		if !state.Accepted {
			t.Error("the exposure consent should survive --full")
		}
		if state.Route != "" {
			t.Errorf("route record = %q, want cleared", state.Route)
		}
	})

	t.Run("failed removal keeps the record for a later reap", func(t *testing.T) {
		dir := t.TempDir()
		log := filepath.Join(dir, "calls.log")
		writeFakeCLI(t, dir, "opentunnel",
			"echo \"$@\" >> \""+log+"\"\ncase \"$1 $2\" in \"route remove\") exit 1 ;; esac\nexit 0\n")
		t.Setenv("PATH", dir)

		sessions := newSessionsDir(t)
		if err := server.SaveRemote(sessions, server.RemoteState{Enabled: true, Accepted: true, Route: "abc123"}); err != nil {
			t.Fatal(err)
		}

		fullRemoteShutdown(sessions)

		state := server.LoadRemote(sessions)
		if state.Route != "abc123" {
			t.Errorf("route record = %q, want kept for a later reap", state.Route)
		}
		if state.Enabled {
			t.Error("remote should still be disabled after --full")
		}
		calls, _ := os.ReadFile(log)
		if !strings.Contains(string(calls), "down") {
			t.Errorf("CLI calls = %q, want the service stopped anyway", calls)
		}
	})

	t.Run("no-op without remote state", func(t *testing.T) {
		dir := t.TempDir()
		log := filepath.Join(dir, "calls.log")
		writeFakeCLI(t, dir, "opentunnel", "echo \"$@\" >> \""+log+"\"\n")
		t.Setenv("PATH", dir)

		sessions := newSessionsDir(t)
		fullRemoteShutdown(sessions)

		if _, err := os.Stat(log); !os.IsNotExist(err) {
			t.Errorf("CLI should not be called without remote state (log: %v)", err)
		}
		if _, err := os.Stat(filepath.Join(sessions, "remote.json")); !os.IsNotExist(err) {
			t.Error("no remote.json should be created")
		}
	})
}

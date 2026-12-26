package server

// OpenTunnel remote access, cloned from how OpenCode v2 does it
// (`opencode pair --remote`): the studio server stays bound to its
// address and an `opentunnel route add` route forwards a public
// https://<route>.<id>.opentunnel.xyz URL to it. OpenTunnel is a blind
// TLS tunnel — the CLI owns the certificate key and terminates TLS
// locally, forwarding plaintext HTTP to the target — so the visitor's
// own Host header (the route hostname) reaches this server; that is why
// the tunnel host must be added to the accepted Host set (Config.
// AllowHost) before the server listens.
//
// The CLI is the supported integration point for anything that is not
// Bun/Node/Rust (opencode embeds its TS SDK; h3 studio is Go stdlib).
// It keeps its own background service (launchd on macOS), so the tunnel
// outlives studio restarts; `route add` is idempotent for the same
// target. A custom relay is honored for free: the CLI reads
// OPENTUNNEL_API from the environment, which this process inherits.

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

// tunnelCommandTimeout bounds one CLI invocation. `route add` may wait
// on certificate issuance the first time a tunnel comes up, so it gets
// a generous but finite budget.
const tunnelCommandTimeout = 90 * time.Second

// ErrTunnelCLIMissing means the opentunnel CLI is not on PATH.
var ErrTunnelCLIMissing = errors.New("opentunnel CLI not found on PATH (install: brew install anomalyco/tap/opentunnel)")

// EnsureTunnelRoute adds (or updates) the route forwarding 127.0.0.1:port
// to a public OpenTunnel URL and returns the URL and the route name. The
// route name is random (never a readable name): route names are the only
// secret in route URLs. The name is remembered (RemoteState.Route) so
// shutdown can remove the route — a stopped studio should not leave a
// public URL forwarding to a dead port.
func EnsureTunnelRoute(port int) (url, route string, err error) {
	bin, err := exec.LookPath("opentunnel")
	if err != nil {
		return "", "", ErrTunnelCLIMissing
	}
	ctx, cancel := context.WithTimeout(context.Background(), tunnelCommandTimeout)
	defer cancel()
	out, err := exec.CommandContext(ctx, bin, "route", "add", fmt.Sprintf("127.0.0.1:%d", port)).CombinedOutput()
	if err != nil {
		return "", "", fmt.Errorf("opentunnel route add: %w (%s)", err, strings.TrimSpace(string(out)))
	}
	url = ParseTunnelURL(string(out))
	if url == "" {
		return "", "", fmt.Errorf("opentunnel route add printed no public URL (%s)", strings.TrimSpace(string(out)))
	}
	return url, ParseRouteName(string(out), url), nil
}

// ParseRouteName extracts the route name from `opentunnel route add`
// output (the CLI confirms with a line like "Added route <name> →
// 127.0.0.1:3000"). Falls back to the first label of the public URL —
// a random route name is exactly that — and to "" on garbage.
func ParseRouteName(out, url string) string {
	fields := strings.Fields(out)
	for i, f := range fields {
		if f == "route" && i+1 < len(fields) {
			name := strings.Trim(fields[i+1], "\"'")
			if name != "" && name != "add" && name != "remove" && !strings.Contains(name, "://") {
				return name
			}
		}
	}
	if host := TunnelHost(url); host != "" {
		return strings.SplitN(host, ".", 2)[0]
	}
	return ""
}

// RemoveTunnelRoute removes a route by name. Best effort by contract:
// callers treat ErrTunnelCLIMissing and "already gone" alike — a route
// that cannot be removed without the CLI cannot be reached through it
// either.
func RemoveTunnelRoute(name string) error {
	if name == "" {
		return errors.New("empty route name")
	}
	bin, err := exec.LookPath("opentunnel")
	if err != nil {
		return ErrTunnelCLIMissing
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, bin, "route", "remove", name).CombinedOutput()
	if err != nil {
		return fmt.Errorf("opentunnel route remove %s: %w (%s)", name, err, strings.TrimSpace(string(out)))
	}
	return nil
}

// StopTunnelService stops the CLI's background service and disables its
// start-at-login (opentunnel down) — the "everything off" lever used by
// `h3studio shutdown --full`. Best-effort semantics match
// RemoveTunnelRoute: a missing CLI is ErrTunnelCLIMissing (nothing to
// stop).
func StopTunnelService() error {
	bin, err := exec.LookPath("opentunnel")
	if err != nil {
		return ErrTunnelCLIMissing
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, bin, "down").CombinedOutput()
	if err != nil {
		return fmt.Errorf("opentunnel down: %w (%s)", err, strings.TrimSpace(string(out)))
	}
	return nil
}

// tunnelCLIInstallTimeout bounds the guided install. Brew is slow
// (taps, bottles, occasional updates) but bounded; a hung install must
// not wedge startup forever.
const tunnelCLIInstallTimeout = 10 * time.Minute

// InstallTunnelCLI installs the opentunnel CLI through Homebrew — the
// guided-install convenience offered when -remote is requested and the
// CLI is missing (main.go prompts first; this only runs on an explicit
// yes, and never under --yes, which is about exposure consent). Brew's
// output streams to the caller's stderr so progress is visible.
func InstallTunnelCLI() error {
	bin, err := exec.LookPath("brew")
	if err != nil {
		return errors.New("homebrew not found on PATH — install the CLI manually: " +
			"brew install anomalyco/tap/opentunnel (or: curl -fsSL https://opentunnel.xyz/install | sh)")
	}
	ctx, cancel := context.WithTimeout(context.Background(), tunnelCLIInstallTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, bin, "install", "anomalyco/tap/opentunnel")
	cmd.Stdout = os.Stderr
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("brew install anomalyco/tap/opentunnel: %w", err)
	}
	if _, err := exec.LookPath("opentunnel"); err != nil {
		return errors.New("brew install succeeded but opentunnel is still not on PATH — " +
			"open a new shell or check your PATH, then run h3 studio -remote again")
	}
	return nil
}

// ParseTunnelURL extracts the public https URL from `opentunnel route
// add` output. The CLI prints a confirmation line and then the URL, e.g.
//
//	Added route 21992cc9713e5fc5 → 127.0.0.1:3000
//	https://21992cc9713e5fc5.<id>.opentunnel.xyz
//
// Custom relays (OPENTUNNEL_API) live under other domains, so the scan
// is domain-agnostic: the first https:// token wins.
func ParseTunnelURL(out string) string {
	for _, line := range strings.Split(out, "\n") {
		for _, field := range strings.Fields(line) {
			field = strings.Trim(field, "\"'")
			if strings.HasPrefix(field, "https://") {
				return strings.TrimRight(field, ".,;)")
			}
		}
	}
	return ""
}

// TunnelHost extracts the hostname from a public tunnel URL (empty on
// garbage input).
func TunnelHost(rawURL string) string {
	idx := strings.Index(rawURL, "://")
	if idx < 0 {
		return ""
	}
	rest := rawURL[idx+3:]
	if slash := strings.IndexAny(rest, "/?#"); slash >= 0 {
		rest = rest[:slash]
	}
	if at := strings.LastIndex(rest, "@"); at >= 0 {
		rest = rest[at+1:]
	}
	if colon := strings.LastIndex(rest, ":"); colon >= 0 {
		// A port, if present, is all digits; otherwise this is not a
		// host:port pair and the value is suspicious — keep it whole.
		if digits := rest[colon+1:]; digits != "" && strings.Trim(digits, "0123456789") == "" {
			rest = rest[:colon]
		}
	}
	return strings.ToLower(rest)
}

// RemoteState is the persisted remote-access setting (sessions/remote.json).
// `accepted` remembers the one-time internet-exposure consent the way
// OpenCode does: once given, later runs skip the prompt even after
// remote access has been turned off and back on. `route` is the name of
// the route the last successful start created — the record of "a public
// route may still exist", used by shutdown and by `-remote=false` to
// tear it down.
type RemoteState struct {
	Enabled  bool
	Accepted bool
	Route    string
}

// LoadRemote reads the persisted remote setting (missing → disabled).
func LoadRemote(sessions string) RemoteState {
	data := readJSONObject(filepath.Join(sessions, "remote.json"))
	enabled, _ := data["enabled"].(bool)
	accepted, _ := data["accepted"].(bool)
	route, _ := data["route"].(string)
	return RemoteState{Enabled: enabled, Accepted: accepted, Route: route}
}

// SaveRemote persists the remote setting.
func SaveRemote(sessions string, state RemoteState) error {
	return writeJSONAtomic(filepath.Join(sessions, "remote.json"),
		map[string]any{"enabled": state.Enabled, "accepted": state.Accepted, "route": state.Route})
}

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
// to a public OpenTunnel URL and returns that URL. The route name is
// random (never a readable name): route names are the only secret in
// route URLs.
func EnsureTunnelRoute(port int) (string, error) {
	bin, err := exec.LookPath("opentunnel")
	if err != nil {
		return "", ErrTunnelCLIMissing
	}
	ctx, cancel := context.WithTimeout(context.Background(), tunnelCommandTimeout)
	defer cancel()
	out, err := exec.CommandContext(ctx, bin, "route", "add", fmt.Sprintf("127.0.0.1:%d", port)).CombinedOutput()
	if err != nil {
		return "", fmt.Errorf("opentunnel route add: %w (%s)", err, strings.TrimSpace(string(out)))
	}
	url := ParseTunnelURL(string(out))
	if url == "" {
		return "", fmt.Errorf("opentunnel route add printed no public URL (%s)", strings.TrimSpace(string(out)))
	}
	return url, nil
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
// remote access has been turned off and back on.
type RemoteState struct {
	Enabled  bool
	Accepted bool
}

// LoadRemote reads the persisted remote setting (missing → disabled).
func LoadRemote(sessions string) RemoteState {
	data := readJSONObject(filepath.Join(sessions, "remote.json"))
	enabled, _ := data["enabled"].(bool)
	accepted, _ := data["accepted"].(bool)
	return RemoteState{Enabled: enabled, Accepted: accepted}
}

// SaveRemote persists the remote setting.
func SaveRemote(sessions string, state RemoteState) error {
	return writeJSONAtomic(filepath.Join(sessions, "remote.json"),
		map[string]any{"enabled": state.Enabled, "accepted": state.Accepted})
}

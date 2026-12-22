package server

// Auth + remote-access tests (auth.go, auth_handlers.go, tunnel.go).
// The existing suite builds apps without a password — auth disabled —
// which is itself the first contract these tests complement: enabling a
// password must not change anything except the gate.

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/fstest"
	"time"
)

func newTestAppAuth(t *testing.T, password string) (*App, *Config) {
	t.Helper()
	root := t.TempDir()
	model := filepath.Join(root, "model")
	for _, dir := range []string{"FL2VA/transformer", "Ref2VA/transformer"} {
		if err := os.MkdirAll(filepath.Join(model, dir), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	_ = os.WriteFile(filepath.Join(model, "FL2VA/transformer/config.json"), []byte("{}"), 0o644)
	_ = os.WriteFile(filepath.Join(model, "Ref2VA/transformer/model.safetensors.index.json"), []byte("{}"), 0o644)
	cfg, err := NewConfig(Options{
		H3: "/usr/bin/true", Model: model, Root: root, Host: "127.0.0.1", Port: 8710,
		Password: password,
		Static:   fstest.MapFS{"index.html": {Data: []byte("<!doctype html>ok")}},
	})
	if err != nil {
		t.Fatal(err)
	}
	events := NewBroker()
	runner := &Runner{cfg: cfg, events: events, logs: NewLogSink(cfg), jobs: map[string]*Job{}}
	return NewApp(cfg, runner, events), cfg
}

func TestAuthDisabledPassesEverything(t *testing.T) {
	app, _ := newTestAppAuth(t, "")
	rec := do(app, http.MethodGet, "/api/config", "", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("no password: GET /api/config = %d, want 200", rec.Code)
	}
}

func TestAuthRejectsAnonymousAndChallenges(t *testing.T) {
	app, _ := newTestAppAuth(t, "secret-pw")

	// API client: 401 + Basic challenge.
	rec := do(app, http.MethodGet, "/api/config", "", nil)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("anonymous API call = %d, want 401", rec.Code)
	}
	if got := rec.Header().Get("WWW-Authenticate"); !strings.Contains(got, `Basic realm="h3 studio"`) {
		t.Errorf("WWW-Authenticate = %q, want the Basic challenge", got)
	}

	// Browser navigation: redirected to the login form.
	rec = do(app, http.MethodGet, "/", "", map[string]string{"Accept": "text/html"})
	if rec.Code != http.StatusFound || rec.Header().Get("Location") != authLoginPath {
		t.Fatalf("anonymous HTML GET = %d → %q, want 302 → %s", rec.Code, rec.Header().Get("Location"), authLoginPath)
	}

	// The login form itself is reachable.
	rec = do(app, http.MethodGet, authLoginPath, "", nil)
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `<form method="post"`) {
		t.Fatalf("login page = %d, want 200 with a form", rec.Code)
	}

	// Basic auth with the fixed username + the password.
	rec = do(app, http.MethodGet, "/api/config", "", map[string]string{
		"Authorization": "Basic " + basicAuth("h3", "secret-pw"),
	})
	if rec.Code != http.StatusOK {
		t.Fatalf("basic auth = %d, want 200", rec.Code)
	}
	rec = do(app, http.MethodGet, "/api/config", "", map[string]string{
		"Authorization": "Basic " + basicAuth("h3", "wrong"),
	})
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("wrong basic password = %d, want 401", rec.Code)
	}
	rec = do(app, http.MethodGet, "/api/config", "", map[string]string{
		"Authorization": "Basic " + basicAuth("opencode", "secret-pw"),
	})
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("wrong basic username = %d, want 401", rec.Code)
	}
}

func basicAuth(user, pass string) string {
	return base64.StdEncoding.EncodeToString([]byte(user + ":" + pass))
}

func TestPairingLinkFlow(t *testing.T) {
	app, cfg := newTestAppAuth(t, "secret-pw")
	code := cfg.Auth().NewPairingCode()
	if code == "" {
		t.Fatal("pairing code empty")
	}

	// The code trades for the session cookie.
	rec := do(app, http.MethodGet, "/auth/connect/"+code, "", nil)
	if rec.Code != http.StatusFound || rec.Header().Get("Location") != "/" {
		t.Fatalf("pairing = %d → %q, want 302 → /", rec.Code, rec.Header().Get("Location"))
	}
	cookies := rec.Result().Cookies()
	if len(cookies) != 1 || cookies[0].Name != authCookieName {
		t.Fatalf("cookies = %+v, want one %s", cookies, authCookieName)
	}
	cookie := cookies[0]
	if !cookie.HttpOnly {
		t.Error("session cookie must be HttpOnly")
	}
	if cookie.SameSite != http.SameSiteLaxMode {
		t.Errorf("SameSite = %v, want Lax", cookie.SameSite)
	}
	if cookie.MaxAge != int(authCookieMaxAge.Seconds()) {
		t.Errorf("MaxAge = %d, want %d", cookie.MaxAge, int(authCookieMaxAge.Seconds()))
	}
	if cookie.Value != cfg.Auth().CookieValue() {
		t.Error("cookie value != derived cookie value")
	}

	// The cookie authenticates.
	rec = do(app, http.MethodGet, "/api/config", "", map[string]string{"Cookie": authCookieName + "=" + cookie.Value})
	if rec.Code != http.StatusOK {
		t.Fatalf("cookie call = %d, want 200", rec.Code)
	}

	// One-time: the burned code is refused.
	rec = do(app, http.MethodGet, "/auth/connect/"+code, "", nil)
	if rec.Code != http.StatusForbidden {
		t.Fatalf("reused pairing code = %d, want 403", rec.Code)
	}
}

func TestPairingMintEndpoint(t *testing.T) {
	app, cfg := newTestAppAuth(t, "secret-pw")

	// Anonymous: the auth gate refuses before the handler runs.
	if rec := do(app, http.MethodPost, "/api/pairing", "{}", jsonHeaders); rec.Code != http.StatusUnauthorized {
		t.Fatalf("anonymous mint = %d, want 401", rec.Code)
	}

	// Sign in with a bootstrap code, then mint on demand.
	bootstrap := cfg.Auth().NewPairingCode()
	rec := do(app, http.MethodGet, "/auth/connect/"+bootstrap, "", nil)
	if rec.Code != http.StatusFound {
		t.Fatalf("bootstrap pairing = %d, want 302", rec.Code)
	}
	cookie := rec.Result().Cookies()[0]
	authed := map[string]string{"Cookie": authCookieName + "=" + cookie.Value, "Content-Type": "application/json"}

	rec = do(app, http.MethodPost, "/api/pairing", "{}", authed)
	if rec.Code != http.StatusOK {
		t.Fatalf("mint = %d %s", rec.Code, rec.Body.String())
	}
	var resp struct {
		Code string `json:"code"`
		Path string `json:"path"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil || resp.Code == "" {
		t.Fatalf("decode mint response: %v (%s)", err, rec.Body.String())
	}
	if resp.Path != "/auth/connect/"+resp.Code {
		t.Errorf("path = %q, want /auth/connect/%s", resp.Path, resp.Code)
	}

	// The minted code trades for a session like any startup code.
	rec = do(app, http.MethodGet, resp.Path, "", nil)
	if rec.Code != http.StatusFound || rec.Header().Get("Location") != "/" {
		t.Fatalf("minted pairing = %d → %q, want 302 → /", rec.Code, rec.Header().Get("Location"))
	}
	// One-time: burning it again is refused.
	if rec := do(app, http.MethodGet, resp.Path, "", nil); rec.Code != http.StatusForbidden {
		t.Fatalf("reused minted code = %d, want 403", rec.Code)
	}
}

func TestPairingMintDisabledWithoutAuth(t *testing.T) {
	app, _ := newTestAppAuth(t, "")
	rec := do(app, http.MethodPost, "/api/pairing", "{}", jsonHeaders)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("mint without auth = %d, want 400", rec.Code)
	}
}

func TestPairingCodeExpires(t *testing.T) {
	app, cfg := newTestAppAuth(t, "secret-pw")
	auth := cfg.Auth()
	base := time.Date(2026, 12, 22, 12, 0, 0, 0, time.UTC)
	now := base
	auth.SetNow(func() time.Time { return now })
	code := auth.NewPairingCode()

	now = base.Add(pairingCodeTTL + time.Second)
	rec := do(app, http.MethodGet, "/auth/connect/"+code, "", nil)
	if rec.Code != http.StatusForbidden {
		t.Fatalf("expired pairing code = %d, want 403", rec.Code)
	}
}

func TestPasswordChangeSignsSessionsOut(t *testing.T) {
	appOld, cfgOld := newTestAppAuth(t, "old-password")
	appNew, cfgNew := newTestAppAuth(t, "new-password")

	oldCookie := cfgOld.Auth().CookieValue()
	if oldCookie == "" || oldCookie == cfgNew.Auth().CookieValue() {
		t.Fatal("cookie derivation did not rotate with the password")
	}

	// The old session's cookie must not authenticate against the new
	// password's server.
	req := httptest.NewRequest(http.MethodGet, "/api/config", nil)
	req.Host = "127.0.0.1:8710"
	req.AddCookie(&http.Cookie{Name: authCookieName, Value: oldCookie})
	rec := httptest.NewRecorder()
	appNew.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("old cookie against new password = %d, want 401", rec.Code)
	}

	// And the new password's own cookie works against the new server.
	req2 := httptest.NewRequest(http.MethodGet, "/api/config", nil)
	req2.Host = "127.0.0.1:8710"
	req2.AddCookie(&http.Cookie{Name: authCookieName, Value: cfgNew.Auth().CookieValue()})
	rec2 := httptest.NewRecorder()
	appNew.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("new cookie against new password = %d, want 200", rec2.Code)
	}
	_ = appOld
}

func TestLoginForm(t *testing.T) {
	app, _ := newTestAppAuth(t, "secret-pw")

	form := map[string]string{"Content-Type": "application/x-www-form-urlencoded"}
	rec := do(app, http.MethodPost, authLoginPath, "password=secret-pw", form)
	if rec.Code != http.StatusFound || rec.Header().Get("Location") != "/" {
		t.Fatalf("correct login = %d → %q, want 302 → /", rec.Code, rec.Header().Get("Location"))
	}
	if len(rec.Result().Cookies()) != 1 {
		t.Fatal("correct login must set the session cookie")
	}

	rec = do(app, http.MethodPost, authLoginPath, "password=wrong", form)
	if rec.Code != http.StatusUnauthorized || !strings.Contains(rec.Body.String(), "wrong password") {
		t.Fatalf("wrong login = %d, want 401 with an error banner", rec.Code)
	}
	if len(rec.Result().Cookies()) != 0 {
		t.Fatal("wrong login must not set a cookie")
	}
}

func TestAuthEndpointsStillHostGuarded(t *testing.T) {
	app, cfg := newTestAppAuth(t, "secret-pw")
	code := cfg.Auth().NewPairingCode()
	rec := do(app, http.MethodGet, "/auth/connect/"+code, "", map[string]string{"Host": "evil.example:8710"})
	if rec.Code != http.StatusForbidden {
		t.Fatalf("rebinding against the pairing endpoint = %d, want 403", rec.Code)
	}
	rec = do(app, http.MethodPost, authLoginPath, "password=secret-pw",
		map[string]string{"Content-Type": "application/x-www-form-urlencoded", "Host": "evil.example:8710"})
	if rec.Code != http.StatusForbidden {
		t.Fatalf("rebinding against the login form = %d, want 403", rec.Code)
	}
}

func TestAuthStatePersistence(t *testing.T) {
	root := t.TempDir()
	sessions := filepath.Join(root, "sessions")

	if got := LoadPassword(sessions); got != "" {
		t.Errorf("LoadPassword on a missing file = %q, want empty", got)
	}
	if err := SavePassword(sessions, "pw-123"); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(filepath.Join(sessions, "auth.json"))
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Errorf("auth.json mode = %v, want 0600", info.Mode().Perm())
	}
	if got := LoadPassword(sessions); got != "pw-123" {
		t.Errorf("LoadPassword = %q, want pw-123", got)
	}

	state := LoadRemote(sessions)
	if state.Enabled || state.Accepted {
		t.Errorf("LoadRemote on a missing file = %+v, want zero", state)
	}
	if err := SaveRemote(sessions, RemoteState{Enabled: true, Accepted: true}); err != nil {
		t.Fatal(err)
	}
	if got := LoadRemote(sessions); got != (RemoteState{Enabled: true, Accepted: true}) {
		t.Errorf("LoadRemote = %+v, want enabled+accepted", got)
	}
}

func TestGeneratePassword(t *testing.T) {
	a, err := GeneratePassword()
	if err != nil {
		t.Fatal(err)
	}
	b, _ := GeneratePassword()
	if a == "" || a == b || len(a) != 48 {
		t.Errorf("GeneratePassword = (%d chars, repeatable=%v), want 48 unique hex chars", len(a), a == b)
	}
}

func TestParseTunnelURL(t *testing.T) {
	cases := map[string]string{
		"Added route 21992cc9713e5fc5 → 127.0.0.1:3000\nhttps://21992cc9713e5fc5.f7a2mx4kq9vn.opentunnel.xyz\n": "https://21992cc9713e5fc5.f7a2mx4kq9vn.opentunnel.xyz",
		"some warning line\nroute updated: \"https://abc.def123.opentunnel.xyz\" done\n":                        "https://abc.def123.opentunnel.xyz",
		// Custom relays (OPENTUNNEL_API) live under other domains.
		"tunnel ready: https://route.tunnel.example.com\n": "https://route.tunnel.example.com",
		"no url here\nerror: something failed\n":           "",
		"":                                                 "",
	}
	for out, want := range cases {
		if got := ParseTunnelURL(out); got != want {
			t.Errorf("ParseTunnelURL(%q) = %q, want %q", out, got, want)
		}
	}
}

func TestParseRouteName(t *testing.T) {
	url := "https://21992cc9713e5fc5.f7a2mx4kq9vn.opentunnel.xyz"
	cases := []struct{ out, publicURL, want string }{
		{"Added route 21992cc9713e5fc5 → 127.0.0.1:3000\n" + url, url, "21992cc9713e5fc5"},
		// A "route add" command echo must not be mistaken for a name;
		// the URL's first label is the fallback.
		{"running: route add 127.0.0.1:8710\ndone\nhttps://abc123.def.opentunnel.xyz",
			"https://abc123.def.opentunnel.xyz", "abc123"},
		{"Added route \"xyz789\" → 127.0.0.1:3000", "", "xyz789"},
		{"something", "https://only.example.com", "only"},
		{"", "", ""},
	}
	for _, c := range cases {
		if got := ParseRouteName(c.out, c.publicURL); got != c.want {
			t.Errorf("ParseRouteName(%q, %q) = %q, want %q", c.out, c.publicURL, got, c.want)
		}
	}
}

func TestRemoteStateRouteRoundTrip(t *testing.T) {
	sessions := t.TempDir()
	state := LoadRemote(sessions)
	if state.Route != "" {
		t.Errorf("LoadRemote on a missing file: Route = %q, want empty", state.Route)
	}
	if err := SaveRemote(sessions, RemoteState{Enabled: true, Accepted: true, Route: "abc123"}); err != nil {
		t.Fatal(err)
	}
	if got := LoadRemote(sessions); got != (RemoteState{Enabled: true, Accepted: true, Route: "abc123"}) {
		t.Errorf("LoadRemote = %+v, want the route preserved", got)
	}
	// Clearing the route (route removed at shutdown) must persist.
	if err := SaveRemote(sessions, RemoteState{Enabled: true, Accepted: true}); err != nil {
		t.Fatal(err)
	}
	if got := LoadRemote(sessions); got.Route != "" {
		t.Errorf("LoadRemote after clearing = %q, want empty", got.Route)
	}
}

func TestInstallTunnelCLIBranches(t *testing.T) {
	fakeBin := func(dir, name string, body string) {
		t.Helper()
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, []byte("#!/bin/sh\n"+body), 0o755); err != nil {
			t.Fatal(err)
		}
	}

	t.Run("happy path: brew exits 0 and opentunnel is on PATH", func(t *testing.T) {
		dir := t.TempDir()
		fakeBin(dir, "brew", "exit 0\n")
		fakeBin(dir, "opentunnel", "exit 0\n")
		t.Setenv("PATH", dir)
		if err := InstallTunnelCLI(); err != nil {
			t.Fatalf("InstallTunnelCLI = %v, want nil", err)
		}
	})

	t.Run("brew fails", func(t *testing.T) {
		dir := t.TempDir()
		fakeBin(dir, "brew", "echo 'simulated brew failure' >&2\nexit 1\n")
		t.Setenv("PATH", dir)
		err := InstallTunnelCLI()
		if err == nil || !strings.Contains(err.Error(), "brew install anomalyco/tap/opentunnel") {
			t.Fatalf("InstallTunnelCLI = %v, want a brew failure error", err)
		}
	})

	t.Run("brew missing", func(t *testing.T) {
		dir := t.TempDir()
		t.Setenv("PATH", dir)
		err := InstallTunnelCLI()
		if err == nil || !strings.Contains(err.Error(), "Homebrew not found") {
			t.Fatalf("InstallTunnelCLI = %v, want a 'Homebrew not found' error", err)
		}
		if !strings.Contains(err.Error(), "brew install anomalyco/tap/opentunnel") {
			t.Errorf("error %q lacks the manual install instructions", err)
		}
	})

	t.Run("brew succeeds but opentunnel still off PATH", func(t *testing.T) {
		dir := t.TempDir()
		fakeBin(dir, "brew", "exit 0\n")
		t.Setenv("PATH", dir)
		err := InstallTunnelCLI()
		if err == nil || !strings.Contains(err.Error(), "still not on PATH") {
			t.Fatalf("InstallTunnelCLI = %v, want a 'still not on PATH' error", err)
		}
	})
}

func TestStopTunnelService(t *testing.T) {
	fake := func(dir, body string) {
		t.Helper()
		path := filepath.Join(dir, "opentunnel")
		if err := os.WriteFile(path, []byte("#!/bin/sh\n"+body), 0o755); err != nil {
			t.Fatal(err)
		}
	}

	t.Run("stops the service", func(t *testing.T) {
		dir := t.TempDir()
		log := filepath.Join(dir, "calls.log")
		fake(dir, "echo \"$@\" >> \""+log+"\"\n")
		t.Setenv("PATH", dir)
		if err := StopTunnelService(); err != nil {
			t.Fatalf("StopTunnelService = %v, want nil", err)
		}
		out, _ := os.ReadFile(log)
		if strings.TrimSpace(string(out)) != "down" {
			t.Errorf("CLI calls = %q, want just 'down'", out)
		}
	})

	t.Run("failure propagates", func(t *testing.T) {
		dir := t.TempDir()
		fake(dir, "echo 'service refused' >&2\nexit 3\n")
		t.Setenv("PATH", dir)
		err := StopTunnelService()
		if err == nil || !strings.Contains(err.Error(), "opentunnel down") {
			t.Fatalf("StopTunnelService = %v, want a failure error", err)
		}
	})

	t.Run("missing CLI", func(t *testing.T) {
		t.Setenv("PATH", t.TempDir())
		if err := StopTunnelService(); !errors.Is(err, ErrTunnelCLIMissing) {
			t.Fatalf("StopTunnelService = %v, want ErrTunnelCLIMissing", err)
		}
	})
}

func TestTunnelHost(t *testing.T) {
	cases := map[string]string{
		"https://21992cc9713e5fc5.f7a2mx4kq9vn.opentunnel.xyz": "21992cc9713e5fc5.f7a2mx4kq9vn.opentunnel.xyz",
		"https://abc.opentunnel.xyz/some/path?x=1":             "abc.opentunnel.xyz",
		"http://abc.opentunnel.xyz:443":                        "abc.opentunnel.xyz",
		"garbage":                                              "",
		"https://[::1]:8443":                                   "[::1]",
	}
	for in, want := range cases {
		if got := TunnelHost(in); got != want {
			t.Errorf("TunnelHost(%q) = %q, want %q", in, got, want)
		}
	}
}

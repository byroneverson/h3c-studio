package server

// The auth surfaces: the one-time pairing link (GET /auth/connect/{code})
// and the password login form (GET/POST /auth/login). Both trade
// credentials for the session cookie; everything else is gated in
// App.ServeHTTP. Cloned from how OpenCode v2 protects its web UI —
// OpenCode additionally renders a QR code for its mobile app; h3 studio
// is browser-only, so the printed link is the whole pairing flow.

import (
	"errors"
	"fmt"
	"html"
	"net/http"
)

// authPairing mints a fresh one-time pairing code for an already
// authenticated browser, so a new device can be signed in without
// restarting the server (and without sharing the password). The route is
// behind the auth gate like every other API, so only a signed-in session
// can mint codes.
func (a *App) authPairing(w http.ResponseWriter, r *http.Request) {
	auth := a.cfg.Auth()
	if !auth.Enabled() {
		writeError(w, http.StatusBadRequest, errors.New("authentication is disabled — anyone who can reach the server is already signed in"))
		return
	}
	code := auth.NewPairingCode()
	writeJSON(w, http.StatusOK, map[string]any{"code": code, "path": authConnectPrefix + code})
}

// authConnect consumes a pairing code and signs the browser in.
func (a *App) authConnect(w http.ResponseWriter, r *http.Request) {
	auth := a.cfg.Auth()
	if !auth.Enabled() {
		http.NotFound(w, r)
		return
	}
	code := r.PathValue("code")
	if !auth.ConsumePairingCode(code) {
		writeJSON(w, http.StatusForbidden, map[string]any{
			"error": "this pairing link is invalid, expired, or already used — start h3 studio to mint a new one",
		})
		return
	}
	auth.setSessionCookie(w)
	http.Redirect(w, r, "/", http.StatusFound)
}

// authLogin serves the login form (GET) and processes it (POST).
func (a *App) authLogin(w http.ResponseWriter, r *http.Request) {
	auth := a.cfg.Auth()
	if !auth.Enabled() {
		http.Redirect(w, r, "/", http.StatusFound)
		return
	}
	if r.Method == http.MethodGet {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		fmt.Fprint(w, loginPage("", false))
		return
	}
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
		return
	}
	if err := r.ParseForm(); err != nil {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.WriteHeader(http.StatusBadRequest)
		fmt.Fprint(w, loginPage("could not read the submitted form", false))
		return
	}
	if !auth.CheckPassword(r.FormValue("password")) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.WriteHeader(http.StatusUnauthorized)
		fmt.Fprint(w, loginPage("wrong password", true))
		return
	}
	auth.setSessionCookie(w)
	http.Redirect(w, r, "/", http.StatusFound)
}

// loginPage is the minimal sign-in form. error != "" renders the error
// banner; retry keeps focus in the password field.
func loginPage(errorText string, retry bool) string {
	focus := ""
	if retry {
		focus = " autofocus"
	}
	banner := ""
	if errorText != "" {
		banner = `<p class="err">` + html.EscapeString(errorText) + `</p>`
	}
	return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>h3 studio — sign in</title>
<style>
  body { font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background: #101014; color: #e8e8ec; display: grid; place-items: center;
         min-height: 100vh; margin: 0; }
  form { background: #1a1a20; border: 1px solid #2c2c34; border-radius: 10px;
         padding: 28px 32px; width: 320px; }
  h1 { font-size: 16px; margin: 0 0 18px; font-weight: 600; }
  input { width: 100%; box-sizing: border-box; padding: 9px 10px; border-radius: 6px;
          border: 1px solid #3a3a44; background: #101014; color: #e8e8ec;
          font: inherit; }
  button { margin-top: 14px; width: 100%; padding: 9px; border: 0; border-radius: 6px;
           background: #4f46e5; color: #fff; font: inherit; font-weight: 600; cursor: pointer; }
  button:hover { background: #6366f1; }
  .err { color: #f87171; margin: 0 0 12px; }
</style>
</head>
<body>
<form method="post" action="` + authLoginPath + `">
  <h1>h3 studio</h1>
  ` + banner + `
  <input type="password" name="password" placeholder="server password"` + focus + ` autocomplete="current-password" required>
  <button type="submit">Sign in</button>
</form>
</body>
</html>`
}

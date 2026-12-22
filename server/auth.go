package server

// Password/session authentication, cloned from how OpenCode v2 protects
// its web UI: a server password (generated or fixed), a one-time pairing
// link that trades for a long-lived session cookie, and Basic auth for
// non-browser HTTP clients. Changing the password rotates the cookie
// derivation, which signs every session out at once.
//
// An empty password disables auth entirely (the pre-auth behavior — the
// test suite and `--dev` rely on it).

import (
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

const (
	// authCookieName is the session cookie the pairing link and the login
	// form set. HttpOnly + SameSite=Lax: the guard's Origin check covers
	// state-changing requests, and Lax keeps the cookie off cross-site
	// POSTs.
	authCookieName = "h3_studio_session"
	// authCookieMaxAge matches OpenCode's 400-day browser cookies.
	authCookieMaxAge = 400 * 24 * time.Hour
	// pairingCodeTTL matches OpenCode's pair links: one-time, 5 minutes.
	pairingCodeTTL = 5 * time.Minute
	// basicAuthUser is the fixed Basic-auth username (OpenCode fixes
	// its username too; only the password is secret).
	basicAuthUser = "h3"

	authLoginPath      = "/auth/login"
	authConnectPrefix  = "/auth/connect/"
	cookieDeriveDomain = "h3-studio session cookie v1"
)

// Auth holds the password-derived state. The zero value is safe:
// Enabled() reports false and everything passes through.
type Auth struct {
	mu        sync.Mutex
	password  string
	cookieMac string // hex HMAC-SHA256(password, domain); rotates with the password
	codes     map[string]time.Time
	ttl       time.Duration    // pairing-code lifetime (pairingCodeTTL by default)
	now       func() time.Time // test hook
}

// NewAuth builds the auth state for a password. An empty password
// disables auth (Enabled() == false).
func NewAuth(password string) *Auth {
	a := &Auth{password: password, codes: map[string]time.Time{}, ttl: pairingCodeTTL, now: time.Now}
	if password != "" {
		mac := hmac.New(sha256.New, []byte(password))
		mac.Write([]byte(cookieDeriveDomain))
		a.cookieMac = hex.EncodeToString(mac.Sum(nil))
	}
	return a
}

// Enabled reports whether a password is set and auth is enforced.
func (a *Auth) Enabled() bool { return a != nil && a.password != "" }

// CookieValue is the session-cookie value for the current password.
// It changes whenever the password changes, which signs every issued
// session out.
func (a *Auth) CookieValue() string {
	if a == nil {
		return ""
	}
	return a.cookieMac
}

// CheckPassword compares a candidate password in constant time.
func (a *Auth) CheckPassword(candidate string) bool {
	if !a.Enabled() {
		return true
	}
	return subtle.ConstantTimeCompare([]byte(candidate), []byte(a.password)) == 1
}

// ValidCookie reports whether the request carries the current cookie.
func (a *Auth) ValidCookie(r *http.Request) bool {
	if !a.Enabled() {
		return true
	}
	cookie, err := r.Cookie(authCookieName)
	if err != nil || cookie.Value == "" {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(cookie.Value), []byte(a.cookieMac)) == 1
}

// ValidBasic reports whether the request carries Basic auth with the
// server password.
func (a *Auth) ValidBasic(r *http.Request) bool {
	if !a.Enabled() {
		return true
	}
	user, pass, ok := r.BasicAuth()
	if !ok || !strings.EqualFold(user, basicAuthUser) {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(pass), []byte(a.password)) == 1
}

// Authenticated reports whether the request presents the session cookie
// or valid Basic credentials.
func (a *Auth) Authenticated(r *http.Request) bool {
	return a.ValidCookie(r) || a.ValidBasic(r)
}

// NewPairingCode mints a one-time pairing code (valid pairingCodeTTL).
// Expired codes are swept on every call.
func (a *Auth) NewPairingCode() string {
	if !a.Enabled() {
		return ""
	}
	buf := make([]byte, 32)
	if _, err := rand.Read(buf); err != nil {
		return ""
	}
	code := hex.EncodeToString(buf)
	a.mu.Lock()
	defer a.mu.Unlock()
	now := a.now()
	for existing, expires := range a.codes {
		if now.After(expires) {
			delete(a.codes, existing)
		}
	}
	a.codes[code] = now.Add(a.ttl)
	return code
}

// ConsumePairingCode validates a pairing code and burns it (one-time).
func (a *Auth) ConsumePairingCode(code string) bool {
	if !a.Enabled() || code == "" {
		return false
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	expires, ok := a.codes[code]
	if !ok {
		return false
	}
	delete(a.codes, code)
	return !a.now().After(expires)
}

// SetPairingTTL overrides the pairing-code lifetime (tests only).
func (a *Auth) SetPairingTTL(ttl time.Duration) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.ttl = ttl
}

// SetNow overrides the auth clock (tests only).
func (a *Auth) SetNow(now func() time.Time) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.now = now
}

// setSessionCookie writes the session cookie on the response.
func (a *Auth) setSessionCookie(w http.ResponseWriter) {
	http.SetCookie(w, &http.Cookie{
		Name:     authCookieName,
		Value:    a.cookieMac,
		Path:     "/",
		MaxAge:   int(authCookieMaxAge.Seconds()),
		HttpOnly: true,
		SameSite: http.SameSiteLaxMode,
	})
}

// authExempt reports whether a path is reachable without a session —
// the pairing endpoint and the login form itself.
func authExempt(path string) bool {
	return path == authLoginPath || strings.HasPrefix(path, authConnectPrefix)
}

// GeneratePassword mints the server password: 24 random bytes, hex.
func GeneratePassword() (string, error) {
	buf := make([]byte, 24)
	if _, err := rand.Read(buf); err != nil {
		return "", err
	}
	return hex.EncodeToString(buf), nil
}

// LoadPassword reads the persisted password (sessions/auth.json, written
// 0600). Missing or malformed files yield "".
func LoadPassword(sessions string) string {
	value, _ := readStringField(filepath.Join(sessions, "auth.json"), "password")
	return value
}

// SavePassword persists the password. The file is chmod 0600 after the
// atomic write (writeJSONAtomic's 0644 is too loose for a secret).
func SavePassword(sessions, password string) error {
	path := filepath.Join(sessions, "auth.json")
	if err := writeJSONAtomic(path, map[string]any{"password": password}); err != nil {
		return err
	}
	return os.Chmod(path, 0o600)
}

// wantsHTMLPage reports whether an unauthenticated request looks like a
// browser navigation (redirect to the login form) rather than an API
// client (answer 401 with a Basic challenge).
func wantsHTMLPage(r *http.Request) bool {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		return false
	}
	accept := r.Header.Get("Accept")
	return strings.Contains(accept, "text/html")
}

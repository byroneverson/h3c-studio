package main

import (
	"bufio"
	"context"
	"embed"
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"
	"unsafe"

	"h3studio/server"
)

//go:embed static
var embeddedStatic embed.FS

func main() {
	// Subcommand: `h3studio shutdown` stops a running server (cancel
	// renders, unload interactive h3.c, kill the shell terminal, exit).
	// Dispatched before flag parsing so the subcommand's own flags stay
	// separate.
	if len(os.Args) > 1 && os.Args[1] == "shutdown" {
		os.Exit(shutdownCommand())
	}

	h3 := flag.String("h3", "", "path to the h3 binary (env H3STUDIO_H3; defaults to the last one used)")
	model := flag.String("model", "", "path to the MiniMax-H3 directory (env H3STUDIO_MODEL; defaults to the last one used)")
	host := flag.String("host", "127.0.0.1", "bind address")
	port := flag.Int("port", 8710, "bind port")
	dev := flag.Bool("dev", false, "serve static/ from disk without caching, for front-end work")
	allowShell := flag.Bool("allow-shell", false, "enable the shell terminal and changing the h3 binary from the browser")
	allowHosts := flag.String("allow-host", "", "comma-separated extra Host names to accept (IP addresses and localhost are always accepted)")
	root := flag.String("root", "", "directory holding sessions/ (default: next to the binary, or the current directory)")
	remote := flag.Bool("remote", false, "expose the server through an opentunnel.xyz route (asks once; remembers the answer; -remote=false turns it off)")
	yes := flag.Bool("yes", false, "accept the internet-exposure prompt without a terminal (required for -remote when non-interactive)")
	flag.Usage = func() {
		fmt.Fprint(os.Stderr, "Usage: h3studio [flags]\n       h3studio shutdown [-root dir] [--full]\n\n")
		fmt.Fprint(os.Stderr, "  shutdown   stop a running studio: cancel renders, unload interactive\n")
		fmt.Fprint(os.Stderr, "             h3.c, kill the shell terminal, exit (the tunnel route and\n")
		fmt.Fprint(os.Stderr, "             public URL survive restarts; -remote=false or --full close them)\n")
		fmt.Fprint(os.Stderr, "  --full     also remove the tunnel route (public URL dies) and stop\n")
		fmt.Fprint(os.Stderr, "             the opentunnel service — everything off, nothing at login\n\n")
		flag.PrintDefaults()
	}
	flag.Parse()

	rootDir := *root
	if rootDir == "" {
		rootDir = discoverRoot()
	}
	h3Path := firstNonEmpty(*h3, os.Getenv("H3STUDIO_H3"), server.SavedPath(rootDir, "h3.json", "h3"))
	modelPath := firstNonEmpty(*model, os.Getenv("H3STUDIO_MODEL"), server.SavedPath(rootDir, "model.json", "model"))
	if h3Path == "" || modelPath == "" {
		fmt.Fprintln(os.Stderr, "h3 studio needs --h3 and --model the first time it runs.")
		flag.Usage()
		os.Exit(2)
	}

	// Server password (OpenCode v2-style auth — see server/auth.go):
	// H3STUDIO_PASSWORD overrides for this run; otherwise the persisted
	// password; otherwise a fresh one, persisted so browser sessions
	// (and their 400-day cookies) survive restarts.
	sessionsDir := filepath.Join(rootDir, "sessions")

	// One server per root: refuse to start on top of a live instance —
	// its pid file would be clobbered and its port is taken anyway.
	if pid, port, running := server.StudioRunning(sessionsDir); running {
		fmt.Fprintf(os.Stderr, "h3 studio is already running (pid %d, port %d) — run `h3studio shutdown` first, or pick another --root/--port\n", pid, port)
		os.Exit(1)
	}

	password := strings.TrimSpace(os.Getenv("H3STUDIO_PASSWORD"))
	if password == "" {
		password = server.LoadPassword(sessionsDir)
	}
	if password == "" {
		generated, err := server.GeneratePassword()
		if err != nil {
			fmt.Fprintln(os.Stderr, "cannot generate a server password:", err)
			os.Exit(1)
		}
		password = generated
		if err := server.SavePassword(sessionsDir, password); err != nil {
			fmt.Fprintln(os.Stderr, "cannot persist the server password:", err)
			os.Exit(1)
		}
	}

	// Remote access via OpenTunnel (server/tunnel.go). The flag wins when
	// explicitly set; otherwise the persisted setting decides.
	remoteWanted := *remote
	remoteFlagSet := false
	flag.Visit(func(f *flag.Flag) {
		if f.Name == "remote" {
			remoteFlagSet = true
		}
	})
	remoteState := server.LoadRemote(sessionsDir)
	if !remoteFlagSet {
		remoteWanted = remoteState.Enabled
	}
	var publicURL string
	var tunnelRoute string
	var extraAllowedHosts []string
	acceptedNow := false
	if remoteWanted {
		if !remoteState.Accepted {
			// OpenCode's one-time exposure consent: asked once, remembered
			// across later runs even after remote access is turned off.
			// Non-interactive runs need --yes.
			switch {
			case *yes:
				acceptedNow = true
			case !stdinIsTerminal():
				fmt.Fprintln(os.Stderr, "refusing to expose the server: -remote needs a terminal, or pass --yes to accept")
				os.Exit(2)
			default:
				fmt.Println("This will expose your h3 studio server to the internet.")
				fmt.Println("Traffic is end-to-end encrypted by the OpenTunnel route, and access")
				fmt.Println("requires your server password. To stay local, run without -remote.")
				fmt.Print("Expose your server to the internet? [y/N] ")
				answer, _ := bufio.NewReader(os.Stdin).ReadString('\n')
				if a := strings.ToLower(strings.TrimSpace(answer)); a == "y" || a == "yes" {
					acceptedNow = true
				} else {
					fmt.Println("not exposed; running locally only")
					remoteWanted = false
				}
			}
		}
		if remoteWanted {
			url, route, err := server.EnsureTunnelRoute(*port)
			if errors.Is(err, server.ErrTunnelCLIMissing) && stdinIsTerminal() {
				// Guided install: offer Homebrew, retry once. --yes is
				// deliberately ignored here — it is about exposure
				// consent, not about installing software.
				fmt.Println("opentunnel CLI not found — install it via Homebrew now? [y/N]")
				answer, _ := bufio.NewReader(os.Stdin).ReadString('\n')
				if a := strings.ToLower(strings.TrimSpace(answer)); a == "y" || a == "yes" {
					fmt.Println("running: brew install anomalyco/tap/opentunnel")
					if ierr := server.InstallTunnelCLI(); ierr != nil {
						fmt.Fprintf(os.Stderr, "install failed: %v\n", ierr)
					} else {
						url, route, err = server.EnsureTunnelRoute(*port)
					}
				}
			}
			if err != nil {
				if remoteFlagSet {
					// An explicit -remote that cannot be honored is an
					// error, not a silent degradation (the
					// ErrTunnelCLIMissing message carries the install
					// instructions).
					fmt.Fprintln(os.Stderr, "error:", err)
					os.Exit(2)
				}
				fmt.Fprintf(os.Stderr, "warning: remote access unavailable — %v\n", err)
				fmt.Fprintln(os.Stderr, "         continuing with local access only (will retry next start)")
			} else {
				publicURL = url
				tunnelRoute = route
				if old := remoteState.Route; old != "" && old != route {
					// Routes persist across restarts for the same target,
					// so this only fires when the target changed (e.g. a
					// new port) — the old route then points at a dead
					// port and is garbage; reap it.
					if err := server.RemoveTunnelRoute(old); err != nil && !errors.Is(err, server.ErrTunnelCLIMissing) {
						fmt.Fprintf(os.Stderr, "warning: could not remove stale tunnel route %s: %v\n", old, err)
					}
				}
				if host := server.TunnelHost(url); host != "" {
					// The visitor's own Host header (the route hostname)
					// reaches the server through the blind TLS tunnel;
					// admit it before listening.
					extraAllowedHosts = append(extraAllowedHosts, host)
				}
			}
		}
	} else if remoteState.Route != "" {
		// Remote access off: actually close the recorded route, not just
		// stop using it — the CLI's background service would otherwise
		// keep forwarding the public URL to this port.
		if err := server.RemoveTunnelRoute(remoteState.Route); err != nil {
			if !errors.Is(err, server.ErrTunnelCLIMissing) {
				fmt.Fprintf(os.Stderr, "warning: could not remove tunnel route %s: %v\n", remoteState.Route, err)
			}
			// CLI gone or removal failed: keep the record so a later run
			// with a working CLI can reap it.
		} else {
			fmt.Println("  tunnel route removed (remote access off)")
			remoteState.Route = ""
		}
	}
	routeForFile := remoteState.Route
	if tunnelRoute != "" {
		routeForFile = tunnelRoute
	}
	if err := server.SaveRemote(sessionsDir,
		server.RemoteState{Enabled: remoteWanted, Accepted: remoteState.Accepted || acceptedNow, Route: routeForFile}); err != nil {
		fmt.Fprintf(os.Stderr, "warning: could not persist the remote setting: %v\n", err)
	}

	static, err := staticFS(rootDir, *dev)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	cfg, err := server.NewConfig(server.Options{
		H3: h3Path, Model: modelPath, Root: rootDir, Host: *host, Port: *port,
		Dev: *dev, AllowShell: *allowShell,
		AllowedHosts: append(strings.Split(*allowHosts, ","), extraAllowedHosts...),
		Password:     password, Static: static,
	})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	if !server.FileExists(cfg.H3()) {
		fmt.Fprintf(os.Stderr, "h3 binary not found: %s\n", cfg.H3())
		os.Exit(1)
	}
	if !server.DirExists(cfg.Model()) {
		fmt.Fprintf(os.Stderr, "model directory not found: %s\n", cfg.Model())
		os.Exit(1)
	}
	// Remember the paths so later runs can omit the flags.
	cfg.SetH3(cfg.H3())
	cfg.SetModel(cfg.Model())

	// Record the running server so `h3studio shutdown` can find it. The
	// shutdown path removes the file; a crash leaves it stale and the
	// shutdown command cleans it up (identity-checked, never signals a
	// recycled pid).
	if err := server.WritePidFile(sessionsDir, *port); err != nil {
		fmt.Fprintf(os.Stderr, "warning: could not write sessions/studio.pid — `h3studio shutdown` will not work: %v\n", err)
	}

	events := server.NewBroker()
	runner := server.NewRunner(cfg, events)
	app := server.NewApp(cfg, runner, events)
	app.StartMemoryMonitor()
	srv := &http.Server{
		Addr:              cfg.Addr(),
		Handler:           app,
		ReadHeaderTimeout: 10 * time.Second,
	}

	// Mint the one-time pairing link (OpenCode's pair flow, minus the QR
	// code — studio is browser-only, so the printed link is the whole
	// pairing surface).
	pairingCode := ""
	if cfg.Auth().Enabled() {
		pairingCode = cfg.Auth().NewPairingCode()
	}

	// Probe the GPU once so the UI can gate the int8 options the hardware
	// cannot run (h3 ignores them pre-apple10 and hard-errors on row FC2
	// without the Metal 4 API family). A failed probe leaves int8 options
	// ungated — h3's own runtime gate is the backstop.
	device := cfg.DetectDevice()

	fmt.Printf("h3 studio  →  http://%s\n", cfg.Addr())
	fmt.Printf("  binary    %s\n", cfg.H3())
	fmt.Printf("  model     %s\n", cfg.Model())
	if device.Known {
		metal4Word, opsWord := "no", "no (needs M5+)"
		if device.Metal4 {
			metal4Word = "yes"
		}
		if device.TensorOps() {
			opsWord = "yes"
		}
		fmt.Printf("  device    %s — GPU family %d, Metal 4 %s (int8 tensor ops: %s)\n",
			device.Name, device.Family, metal4Word, opsWord)
	} else {
		fmt.Println("  device    unknown — h3 info probe failed; int8 options left ungated")
	}
	fmt.Printf("  sessions  %s\n", cfg.Sessions)
	if publicURL != "" {
		fmt.Printf("  remote    %s  (opentunnel route; access needs the password)\n", publicURL)
	}
	if *dev {
		fmt.Println("  static    served from disk (dev)")
	}
	if cfg.FFmpeg == "" || cfg.FFprobe == "" {
		fmt.Println("  warning   ffmpeg/ffprobe not found — frame extraction, thumbnails and the timeline won't work")
	}
	if cfg.Auth().Enabled() {
		fmt.Printf("  password  %s\n", password)
		if publicURL != "" {
			fmt.Printf("  pairing   %s/auth/connect/%s\n", publicURL, pairingCode)
		}
		fmt.Printf("  pairing   http://%s/auth/connect/%s  (one-time, expires in 5 minutes)\n",
			cfg.Addr(), pairingCode)
	} else if ip := net.ParseIP(*host); !(*host == "localhost" || (ip != nil && ip.IsLoopback())) {
		fmt.Println("  warning   no authentication — anyone who can reach this port can run renders")
	}
	if *allowShell {
		fmt.Println("  warning   --allow-shell: the browser can run shell commands in the h3 work directory")
	}

	errCh := make(chan error, 1)
	go func() {
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
		}
	}()
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	select {
	case <-sigCh:
		fmt.Println("\nstopping")
	case err := <-errCh:
		fmt.Fprintln(os.Stderr, err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = srv.Shutdown(ctx)
	runner.Shutdown()
	// The tunnel route deliberately outlives the server: the opentunnel
	// CLI keeps it registered, and re-adding the same target reuses it,
	// so the public URL survives restarts and reboots (the CLI runs as a
	// LaunchAgent). Only -remote=false closes it. While the server is
	// stopped the URL simply does not connect — nothing is exposed, and
	// the auth gate stands between the URL and the server when it is.
	// The pid file goes last: it exists exactly while the server is
	// running, which is what `h3studio shutdown` waits on.
	server.RemovePidFile(sessionsDir)
}

// shutdownCommand implements `h3studio shutdown`: stop the running
// server through its pid file — SIGTERM triggers the server's graceful
// path (cancel queued renders, kill the running one, unload interactive
// h3.c, kill the shell terminal, drain HTTP) — and wait for it to exit.
// The tunnel route is deliberately left in place by default: the
// opentunnel CLI keeps it registered and re-adding the same target
// reuses it, so the public URL survives restarts. `--full` goes all the
// way down: remove the route, disable the persisted remote setting, and
// stop the opentunnel service (no start at login).
func shutdownCommand() int {
	fs := flag.NewFlagSet("shutdown", flag.ExitOnError)
	root := fs.String("root", "", "directory holding sessions/ (default: next to the binary, or the current directory)")
	full := fs.Bool("full", false, "shut everything down: also remove the tunnel route (public URL dies) and stop the opentunnel service")
	fs.Parse(os.Args[2:])
	rootDir := *root
	if rootDir == "" {
		rootDir = discoverRoot()
	}
	sessionsDir := filepath.Join(rootDir, "sessions")

	outcome, err := server.StopRunningServer(sessionsDir)
	if err != nil {
		fmt.Fprintln(os.Stderr, "h3 studio shutdown:", err)
	}
	switch outcome {
	case server.StopStopped:
		fmt.Println("studio stopped")
	case server.StopKilled:
		fmt.Println("studio did not exit on SIGTERM; killed it")
	default:
		fmt.Println("h3 studio is not running")
	}
	if *full {
		fullRemoteShutdown(sessionsDir)
	}
	if err != nil {
		return 1
	}
	return 0
}

// fullRemoteShutdown tears remote access down completely, for
// `shutdown --full`: remove the tunnel route (the public URL stops
// forwarding), clear the route record and disable the persisted remote
// setting (so the next plain start stays local, and -remote won't ask
// for consent again), then stop the opentunnel CLI service (no start at
// login). A no-op when studio never had remote access recorded — the
// CLI service may belong to other uses. Best effort: failures are
// noted, never fatal.
func fullRemoteShutdown(sessionsDir string) {
	state := server.LoadRemote(sessionsDir)
	if !state.Enabled && state.Route == "" {
		return
	}
	route := state.Route
	if route != "" {
		if err := server.RemoveTunnelRoute(route); err != nil {
			if !errors.Is(err, server.ErrTunnelCLIMissing) {
				fmt.Fprintf(os.Stderr, "note: could not remove tunnel route %s: %v\n", route, err)
			}
			// Removal failed: keep the record so a later run with a
			// working CLI can reap it.
		} else {
			fmt.Printf("tunnel route %s removed\n", route)
			route = ""
		}
	}
	_ = server.SaveRemote(sessionsDir, server.RemoteState{
		Enabled: false, Accepted: state.Accepted, Route: route,
	})
	if err := server.StopTunnelService(); err != nil {
		if !errors.Is(err, server.ErrTunnelCLIMissing) {
			fmt.Fprintf(os.Stderr, "note: could not stop the opentunnel service: %v\n", err)
		}
	} else {
		fmt.Println("opentunnel service stopped (no start at login)")
	}
}

// discoverRoot finds the directory that holds sessions/: next to the binary,
// its parent (dist/h3studio), or the current directory.
func discoverRoot() string {
	candidates := []string{}
	if exe, err := os.Executable(); err == nil {
		dir := filepath.Dir(exe)
		candidates = append(candidates, dir, filepath.Dir(dir))
	}
	cwd, err := os.Getwd()
	if err == nil {
		candidates = append(candidates, cwd)
	}
	for _, dir := range candidates {
		if server.DirExists(filepath.Join(dir, "sessions")) || server.FileExists(filepath.Join(dir, "go.mod")) {
			return dir
		}
	}
	if cwd != "" {
		return cwd
	}
	return "."
}

// staticFS serves the embedded UI, or static/ from disk in dev mode.
func staticFS(root string, dev bool) (fs.FS, error) {
	if dev {
		dir := filepath.Join(root, "static")
		if !server.FileExists(filepath.Join(dir, "index.html")) {
			return nil, fmt.Errorf("--dev needs %s/index.html", dir)
		}
		return os.DirFS(dir), nil
	}
	return fs.Sub(embeddedStatic, "static")
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if strings.TrimSpace(v) != "" {
			return strings.TrimSpace(v)
		}
	}
	return ""
}

// stdinIsTerminal reports whether stdin is an interactive terminal (the
// exposure prompt needs one; non-interactive runs must pass --yes).
// A real terminal answers TIOCGWINSZ; /dev/null and pipes do not (the
// plain ModeCharDevice heuristic would misread /dev/null as a terminal).
func stdinIsTerminal() bool {
	var winsize struct{ row, col, xpixel, ypixel uint16 }
	_, _, errno := syscall.Syscall(syscall.SYS_IOCTL, os.Stdin.Fd(),
		uintptr(syscall.TIOCGWINSZ), uintptr(unsafe.Pointer(&winsize)))
	return errno == 0
}

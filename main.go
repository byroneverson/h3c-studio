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
			if url, err := server.EnsureTunnelRoute(*port); err != nil {
				fmt.Fprintf(os.Stderr, "warning: remote access unavailable — %v\n", err)
				fmt.Fprintln(os.Stderr, "         continuing with local access only (will retry next start)")
			} else {
				publicURL = url
				if host := server.TunnelHost(url); host != "" {
					// The visitor's own Host header (the route hostname)
					// reaches the server through the blind TLS tunnel;
					// admit it before listening.
					extraAllowedHosts = append(extraAllowedHosts, host)
				}
			}
		}
	}
	if err := server.SaveRemote(sessionsDir,
		server.RemoteState{Enabled: remoteWanted, Accepted: remoteState.Accepted || acceptedNow}); err != nil {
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

	events := server.NewBroker()
	runner := server.NewRunner(cfg, events)
	srv := &http.Server{
		Addr:              cfg.Addr(),
		Handler:           server.NewApp(cfg, runner, events),
		ReadHeaderTimeout: 10 * time.Second,
	}

	// Mint the one-time pairing link (OpenCode's pair flow, minus the QR
	// code — studio is browser-only, so the printed link is the whole
	// pairing surface).
	pairingCode := ""
	if cfg.Auth().Enabled() {
		pairingCode = cfg.Auth().NewPairingCode()
	}

	fmt.Printf("h3 studio  →  http://%s\n", cfg.Addr())
	fmt.Printf("  binary    %s\n", cfg.H3())
	fmt.Printf("  model     %s\n", cfg.Model())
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

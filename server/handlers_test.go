package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/fstest"
)

func newTestApp(t *testing.T, allowShell bool) (*App, *Config) {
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
		H3: "/usr/bin/true", Model: model, Root: root, Host: "127.0.0.1", Port: 8710, AllowShell: allowShell,
		Static: fstest.MapFS{"index.html": {Data: []byte("<!doctype html>ok")}},
	})
	if err != nil {
		t.Fatal(err)
	}
	events := NewBroker()
	runner := &Runner{cfg: cfg, events: events, logs: NewLogSink(cfg), jobs: map[string]*Job{}} // no queue worker
	return NewApp(cfg, runner, events), cfg
}

func do(app *App, method, target, body string, headers map[string]string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(method, target, strings.NewReader(body))
	req.Host = "127.0.0.1:8710"
	for k, v := range headers {
		if k == "Host" {
			req.Host = v
			continue
		}
		req.Header.Set(k, v)
	}
	rec := httptest.NewRecorder()
	app.ServeHTTP(rec, req)
	return rec
}

var jsonHeaders = map[string]string{"Content-Type": "application/json"}

func TestGuardRejectsCrossSiteAndRebinding(t *testing.T) {
	app, _ := newTestApp(t, true)
	body := `{"session":"s1","command":"touch /tmp/pwned"}`
	cases := []struct {
		name    string
		headers map[string]string
		want    int
	}{
		{"simple text/plain POST", map[string]string{"Content-Type": "text/plain"}, http.StatusUnsupportedMediaType},
		{"no content type", map[string]string{}, http.StatusUnsupportedMediaType},
		{"foreign origin", map[string]string{"Content-Type": "application/json", "Origin": "https://evil.example"}, http.StatusForbidden},
		{"other local port", map[string]string{"Content-Type": "application/json", "Origin": "http://127.0.0.1:9999"}, http.StatusForbidden},
		{"null origin", map[string]string{"Content-Type": "application/json", "Origin": "null"}, http.StatusForbidden},
		{"cross-site fetch metadata", map[string]string{"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"}, http.StatusForbidden},
		{"rebound host", map[string]string{"Content-Type": "application/json", "Host": "evil.example:8710"}, http.StatusForbidden},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if rec := do(app, http.MethodPost, "/api/shell", body, tc.headers); rec.Code != tc.want {
				t.Fatalf("status = %d, want %d: %s", rec.Code, tc.want, rec.Body.String())
			}
		})
	}
	if rec := do(app, http.MethodGet, "/api/config", "", map[string]string{"Host": "evil.example"}); rec.Code != http.StatusForbidden {
		t.Fatalf("GET with rebound Host = %d", rec.Code)
	}
	same := map[string]string{"Content-Type": "application/json", "Origin": "http://127.0.0.1:8710"}
	if rec := do(app, http.MethodPost, "/api/session/save", `{"session":"s1","settings":{}}`, same); rec.Code != http.StatusOK {
		t.Fatalf("same-origin POST = %d: %s", rec.Code, rec.Body.String())
	}
}

func TestShellDisabledByDefault(t *testing.T) {
	app, _ := newTestApp(t, false)
	rec := do(app, http.MethodPost, "/api/shell", `{"session":"s1","command":"echo hi"}`, jsonHeaders)
	if rec.Code != http.StatusForbidden || !strings.Contains(rec.Body.String(), "--allow-shell") {
		t.Fatalf("shell = %d %s", rec.Code, rec.Body.String())
	}
	rec = do(app, http.MethodPost, "/api/h3", `{"h3":"/bin/sh"}`, jsonHeaders)
	if rec.Code != http.StatusForbidden {
		t.Fatalf("/api/h3 = %d %s", rec.Code, rec.Body.String())
	}
}

func TestRenderValidationAndCommand(t *testing.T) {
	app, cfg := newTestApp(t, false)
	inputs, _ := cfg.SessionSubdir("s1", "inputs")
	_ = os.WriteFile(filepath.Join(inputs, "a.png"), []byte("x"), 0o644)

	bad := `{"session_name":"s1","mode":"anchor","first_frame":"../../../etc/passwd","prompt":"x","width":512,"height":512,"frames":22,"steps":4,"layers":50,"reuse":1,"env":{"DYLD_INSERT_LIBRARIES":"/x"}}`
	rec := do(app, http.MethodPost, "/api/render", bad, jsonHeaders)
	if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "invalid file name") || !strings.Contains(rec.Body.String(), "not allowed") {
		t.Fatalf("render bad = %d %s", rec.Code, rec.Body.String())
	}

	good := `{"session_name":"s1","mode":"anchor","first_frame":"a.png","prompt":"it's a shot","width":512,"height":512,"frames":22,"steps":4,"layers":50,"reuse":1,"seed":9}`
	rec = do(app, http.MethodPost, "/api/command", good, jsonHeaders)
	var resp struct {
		Errors  []string `json:"errors"`
		Argv    []string `json:"argv"`
		Display string   `json:"display"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil || rec.Code != http.StatusOK {
		t.Fatalf("command = %d %s", rec.Code, rec.Body.String())
	}
	if len(resp.Errors) != 0 || len(resp.Argv) != 3 || resp.Argv[1] != "--config" ||
		!strings.Contains(resp.Display, "--config") {
		t.Fatalf("command response = %+v", resp)
	}
	// The one-shot interface is a config file; the render's params live there.
	configPath := resp.Argv[2]
	if configPath != filepath.Join(inputs, "h3_active_config.json") {
		t.Fatalf("config path = %q", configPath)
	}
	data, err := os.ReadFile(configPath)
	if err != nil {
		t.Fatal(err)
	}
	var parsed map[string]any
	if err := json.Unmarshal(data, &parsed); err != nil {
		t.Fatal(err)
	}
	if parsed["first-frame"] != filepath.Join(inputs, "a.png") || parsed["prompt"] != "it's a shot" ||
		parsed["seed"] != float64(9) {
		t.Fatalf("config = %v", parsed)
	}
}

func TestLoraPathValidation(t *testing.T) {
	app, cfg := newTestApp(t, false)
	inputs, _ := cfg.SessionSubdir("s1", "inputs")
	_ = os.WriteFile(filepath.Join(inputs, "turbo.safetensors"), []byte("x"), 0o644)
	if err := os.MkdirAll(filepath.Join(inputs, "shards"), 0o755); err != nil {
		t.Fatal(err)
	}

	command := func(extra string) []string {
		body := `{"session_name":"s1","mode":"text","prompt":"x","width":512,"height":512,"frames":22,"steps":4,"layers":50,"reuse":1,` + extra + `}`
		rec := do(app, http.MethodPost, "/api/command", body, jsonHeaders)
		var resp struct {
			Errors []string `json:"errors"`
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil || rec.Code != http.StatusOK {
			t.Fatalf("command = %d %s", rec.Code, rec.Body.String())
		}
		return resp.Errors
	}

	if errs := command(`"loras":[]`); len(errs) != 0 {
		t.Errorf("no LoRAs should be clean: %v", errs)
	}
	if errs := command(`"loras":[{"path":"turbo.safetensors"}]`); len(errs) != 0 {
		t.Errorf("session .safetensors file should be clean: %v", errs)
	}
	if errs := command(`"loras":[{"path":"shards"}]`); len(errs) != 0 {
		t.Errorf("session shard directory should be clean: %v", errs)
	}
	if errs := command(`"loras":[{"path":"` + filepath.Join(inputs, "turbo.safetensors") + `"}]`); len(errs) != 0 {
		t.Errorf("absolute path should be clean: %v", errs)
	}
	if errs := command(`"loras":[{"path":"missing.safetensors"}]`); len(errs) != 1 ||
		!strings.Contains(errs[0], "is not a file") {
		t.Errorf("missing file errors = %v", errs)
	}
	if errs := command(`"loras":[{"path":"missing-dir"}]`); len(errs) != 1 ||
		!strings.Contains(errs[0], "directory of safetensors shards") {
		t.Errorf("missing directory errors = %v", errs)
	}
	if errs := command(`"loras":[{"path":""}]`); len(errs) != 1 ||
		!strings.Contains(errs[0], "empty path") {
		t.Errorf("empty path errors = %v", errs)
	}
	if errs := command(`"lup_loras":[{"path":"missing.safetensors"}]`); len(errs) != 1 ||
		!strings.Contains(errs[0], "lup LoRA 1") {
		t.Errorf("lup lora errors = %v", errs)
	}
}

func TestMediaRangeAndTraversal(t *testing.T) {
	app, cfg := newTestApp(t, false)
	outputs, _ := cfg.SessionSubdir("s1", "outputs")
	_ = os.WriteFile(filepath.Join(outputs, "take.mp4"), []byte("0123456789"), 0o644)
	rec := do(app, http.MethodGet, "/media/s1/outputs/take.mp4", "", map[string]string{"Range": "bytes=2-5"})
	if rec.Code != http.StatusPartialContent || rec.Body.String() != "2345" {
		t.Fatalf("range = %d %q", rec.Code, rec.Body.String())
	}
	for _, target := range []string{"/media/s1/setting.json", "/media/s1/outputs/..%2f..%2fmodel.json", "/sfile/..%2f..%2fetc%2fpasswd"} {
		if rec := do(app, http.MethodGet, target, "", nil); rec.Code == http.StatusOK {
			t.Errorf("%s served: %q", target, rec.Body.String())
		}
	}
}

func TestSessionLifecycleAndDelete(t *testing.T) {
	app, cfg := newTestApp(t, false)
	if rec := do(app, http.MethodPost, "/api/session/activate", `{"session":"Shot A"}`, jsonHeaders); rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"name":"shot-a"`) {
		t.Fatalf("activate = %d %s", rec.Code, rec.Body.String())
	}
	if rec := do(app, http.MethodPost, "/api/session/save", `{"session":"shot-a","settings":{"prompt":"hello","takes":[1,2]}}`, jsonHeaders); rec.Code != http.StatusOK {
		t.Fatalf("save = %d", rec.Code)
	}
	data := readJSONObject(filepath.Join(cfg.Sessions, "shot-a", "setting.json"))
	if data["prompt"] != "hello" || data["takes"] != nil {
		t.Fatalf("saved setting = %v", data)
	}
	if rec := do(app, http.MethodPost, "/api/session/duplicate", `{"session":"shot-a","as":"shot-b"}`, jsonHeaders); rec.Code != http.StatusOK {
		t.Fatalf("duplicate = %d %s", rec.Code, rec.Body.String())
	}
	outputs, _ := cfg.SessionSubdir("shot-b", "outputs")
	previews, _ := cfg.SessionSubdir("shot-b", "previews")
	_ = os.WriteFile(filepath.Join(outputs, "take.mp4"), []byte("x"), 0o644)
	_ = os.MkdirAll(filepath.Join(previews, "job1"), 0o755)
	_ = writeJSONAtomic(filepath.Join(outputs, "take.json"), map[string]any{"preview_dir": "previews/job1"})
	if rec := do(app, http.MethodPost, "/api/delete", `{"session":"shot-b","name":"take.mp4","kind":"output"}`, jsonHeaders); rec.Code != http.StatusOK {
		t.Fatalf("delete = %d %s", rec.Code, rec.Body.String())
	}
	if pathExists(filepath.Join(outputs, "take.json")) || pathExists(filepath.Join(previews, "job1")) {
		t.Fatal("delete left the sidecar or previews behind")
	}
	if rec := do(app, http.MethodPost, "/api/session/delete", `{"session":"shot-b"}`, jsonHeaders); rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"name":"shot-a"`) {
		t.Fatalf("session delete = %d %s", rec.Code, rec.Body.String())
	}
}

func TestUploadSanitizesName(t *testing.T) {
	app, cfg := newTestApp(t, false)
	headers := map[string]string{"X-Filename": "%3Cimg%20src%3Dx%20onerror%3Dalert(1)%3E.png"}
	rec := do(app, http.MethodPost, "/api/upload?session=s1", "pngdata", headers)
	if rec.Code != http.StatusOK {
		t.Fatalf("upload = %d %s", rec.Code, rec.Body.String())
	}
	var resp struct {
		Name string `json:"name"`
	}
	_ = json.Unmarshal(rec.Body.Bytes(), &resp)
	if strings.ContainsAny(resp.Name, "<>= ()") || !FileExists(filepath.Join(cfg.Sessions, "s1", "inputs", resp.Name)) {
		t.Fatalf("uploaded name %q", resp.Name)
	}
	if rec := do(app, http.MethodPost, "/api/upload?session=s1", "x", map[string]string{"X-Filename": "run.sh"}); rec.Code == http.StatusOK {
		t.Fatal("accepted an unsupported file type")
	}
}

func TestLoraUpload(t *testing.T) {
	app, cfg := newTestApp(t, false)
	headers := map[string]string{"X-Filename": "%3Cbad%20name%3E.safetensors"}
	rec := do(app, http.MethodPost, "/api/lora?session=s1", "weightdata", headers)
	if rec.Code != http.StatusOK {
		t.Fatalf("lora upload = %d %s", rec.Code, rec.Body.String())
	}
	var resp struct {
		Path string `json:"path"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode response: %v (%s)", err, rec.Body.String())
	}
	if !strings.HasPrefix(resp.Path, "loras/") || strings.ContainsAny(resp.Path, "<>= ()") {
		t.Fatalf("lora path %q", resp.Path)
	}
	inputs, _ := cfg.SessionSubdir("s1", "inputs")
	if !FileExists(filepath.Join(inputs, resp.Path)) {
		t.Fatalf("uploaded lora missing at %s", resp.Path)
	}
	// The returned relative path must satisfy loraPathErrors as-is.
	body := `{"session_name":"s1","mode":"text","prompt":"x","width":512,"height":512,"frames":22,"steps":4,"layers":50,"reuse":1,"loras":[{"path":"` + resp.Path + `"}]}`
	rec = do(app, http.MethodPost, "/api/command", body, jsonHeaders)
	var cmd struct {
		Errors []string `json:"errors"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &cmd); err != nil || len(cmd.Errors) != 0 {
		t.Fatalf("uploaded lora failed validation: %d %s", rec.Code, rec.Body.String())
	}
	// Only .safetensors uploads are accepted.
	if rec := do(app, http.MethodPost, "/api/lora?session=s1", "x", map[string]string{"X-Filename": "run.sh"}); rec.Code == http.StatusOK {
		t.Fatal("accepted a non-safetensors upload")
	}
	// A duplicate name must not clobber the first upload.
	rec = do(app, http.MethodPost, "/api/lora?session=s1", "otherdata", headers)
	var second struct {
		Path string `json:"path"`
	}
	_ = json.Unmarshal(rec.Body.Bytes(), &second)
	if rec.Code != http.StatusOK || second.Path == "" || second.Path == resp.Path {
		t.Fatalf("duplicate lora upload = %d %s", rec.Code, rec.Body.String())
	}
	if !FileExists(filepath.Join(inputs, resp.Path)) || !FileExists(filepath.Join(inputs, second.Path)) {
		t.Fatal("duplicate upload clobbered the first file")
	}
	// LoRA weights must not appear in the reference library.
	for _, item := range cfg.ListInputs("s1") {
		if strings.HasSuffix(item.Name, ".safetensors") {
			t.Fatalf("lora file %q polluted the inputs library", item.Name)
		}
	}
}

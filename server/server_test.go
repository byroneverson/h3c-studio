package server

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"testing"
)

func newTestConfig(t *testing.T) *Config {
	t.Helper()
	root := t.TempDir()
	cfg, err := NewConfig(Options{H3: "/bin/echo", Model: root, Root: root, Host: "127.0.0.1", Port: 8710, Static: os.DirFS(root)})
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

func TestSafeStem(t *testing.T) {
	cases := map[string]string{
		"My Shot 01":   "my-shot-01",
		"../../etc":    "etc",
		"  ":           "take",
		"..":           "take",
		"a/b\\c":       "a-b-c",
		"UPPER.case_x": "upper.case_x",
	}
	for in, want := range cases {
		if got := safeStem(in); got != want {
			t.Errorf("safeStem(%q) = %q, want %q", in, got, want)
		}
	}
	if got := safeStem(strings.Repeat("x", 80)); len(got) > 48 {
		t.Errorf("safeStem length = %d, want <= 48", len(got))
	}
}

func TestSnapFrames(t *testing.T) {
	for in, want := range map[int]int{0: 5, 5: 5, 6: 22, 22: 22, 124: 124, 125: 141, 10000: 362} {
		if got := snapFrames(in); got != want {
			t.Errorf("snapFrames(%d) = %d, want %d", in, got, want)
		}
	}
}

func validParams() RenderParams {
	p := RenderParams{
		Session: "s", Prompt: "a shot", Width: 512, Height: 512, Frames: 22, Steps: 4, Layers: 50, Reuse: 1,
		Seed: 7, Mode: "text", DevZeroCopyWeights: "0",
	}
	p.normalize()
	return p
}

func TestValidate(t *testing.T) {
	caps := ModelCaps{HasFL2VA: true, HasRef2VA: true}
	exists := func(name string) bool { return name == "a.png" || name == "clip.mp4" || name == "voice.wav" }
	if errs := validParams().Validate(caps, exists); len(errs) != 0 {
		t.Fatalf("valid params rejected: %v", errs)
	}
	dur := func(v float64) *float64 { return &v }
	cases := []struct {
		name   string
		mutate func(*RenderParams)
		caps   ModelCaps
		want   string
	}{
		{"grid", func(p *RenderParams) { p.Width = 500 }, caps, "multiples of 32"},
		{"ceiling", func(p *RenderParams) { p.Width, p.Height = 1024, 1024 }, caps, "ceiling"},
		{"prompt", func(p *RenderParams) { p.Prompt = " " }, caps, "Write a prompt"},
		{"no fl2va", func(p *RenderParams) {}, ModelCaps{}, "FL2VA"},
		{"no ref2va", func(p *RenderParams) { p.Mode = "ref"; p.Refs = []Ref{{Name: "a.png", Kind: "image"}} }, ModelCaps{HasFL2VA: true}, "Ref2VA"},
		{"missing input", func(p *RenderParams) { p.Mode = "anchor"; p.FirstFrame = "nope.png" }, caps, "not in this session's inputs"},
		{"traversal", func(p *RenderParams) { p.Mode = "anchor"; p.FirstFrame = "../outputs/x.png" }, caps, "invalid file name"},
		{"anchor empty", func(p *RenderParams) { p.Mode = "anchor" }, caps, "first or last frame"},
		{"ref empty", func(p *RenderParams) { p.Mode = "ref" }, caps, "at least one reference"},
		{"audio alone", func(p *RenderParams) {
			p.Mode = "ref"
			p.Refs = []Ref{{Name: "voice.wav", Kind: "audio", Duration: dur(5)}}
		}, caps, "must accompany"},
		{"video too long", func(p *RenderParams) {
			p.Mode = "ref"
			p.Refs = []Ref{{Name: "clip.mp4", Kind: "video", Duration: dur(20)}}
		}, caps, "between 2 and 15"},
		{"replace needs audio", func(p *RenderParams) {
			p.Mode = "ref"
			p.Refs = []Ref{{Name: "clip.mp4", Kind: "video", Mode: "replace", Duration: dur(5)}}
		}, caps, "Replacement audio"},
		{"text enc", func(p *RenderParams) { p.TextEncSize = "16b" }, caps, "Text encoder"},
		{"lup scale", func(p *RenderParams) { p.LupEnabled, p.LupScale = true, 9 }, caps, "upscaler scale"},
		{"lup denoise", func(p *RenderParams) { p.LupEnabled, p.LupDenoise = true, 1.5 }, caps, "upscaler denoise"},
		{"lup steps", func(p *RenderParams) { p.LupEnabled, p.LupSteps = true, 1 }, caps, "upscaler steps"},
		{"env key", func(p *RenderParams) { p.Env = map[string]string{"DYLD_INSERT_LIBRARIES": "/tmp/x.dylib"} }, caps, "not allowed"},
		{"env value", func(p *RenderParams) { p.Env = map[string]string{"H3_X": "a\nb"} }, caps, "invalid value"},
		{"steps", func(p *RenderParams) { p.Steps = 1 }, caps, "Steps"},
		{"core reuse high", func(p *RenderParams) { p.CoreReuse = 7 }, caps, "between 1 and 6"},
		{"core reuse conflict", func(p *RenderParams) { p.CoreReuse, p.Reuse = 2, 2 }, caps, "cannot be combined"},
		{"int8 bf16 mlp", func(p *RenderParams) {
			off := false
			p.UseInt8RowFC2, p.UseInt8Mlp = true, &off
		}, caps, "BF16 MLP"},
		{"dev zero copy", func(p *RenderParams) { p.DevZeroCopyWeights = "yes" }, caps, "dev_zero_copy_weights"},
		{"dev prefetch range", func(p *RenderParams) { n := 9; p.DevQwenPrefetch = &n }, caps, "dev_qwen_prefetch"},
		{"dev prefetch depth range", func(p *RenderParams) { n := 7; p.DevQwenPrefetchDepth = &n }, caps, "dev_qwen_prefetch_depth"},
		{"text enc 8b missing", func(p *RenderParams) { p.TextEncSize = "8b" }, caps, "8b text encoder"},
		{"text enc 4b missing", func(p *RenderParams) { p.TextEncSize = "4b" }, caps, "4b text encoder"},
		{"lora count", func(p *RenderParams) {
			p.Loras = make([]Lora, 9)
			for i := range p.Loras {
				p.Loras[i] = Lora{Path: "a.safetensors"}
			}
		}, caps, "At most 8 LoRAs"},
		{"lup lora count", func(p *RenderParams) {
			p.LupLoras = make([]Lora, 9)
		}, caps, "At most 8 latent upscaler LoRAs"},
		{"lora strength", func(p *RenderParams) {
			p.Loras = []Lora{{Path: "a.safetensors", Strength: -0.5}}
		}, caps, "negative strength"},
		{"preview mode", func(p *RenderParams) { p.PreviewMode = "bogus" }, caps, "raw or estimate"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := validParams()
			tc.mutate(&p)
			errs := p.Validate(tc.caps, exists)
			if !strings.Contains(strings.Join(errs, "\n"), tc.want) {
				t.Fatalf("errors %q do not mention %q", errs, tc.want)
			}
		})
	}
	// A present adapter directory makes 8b/4b selectable.
	capsEnc := ModelCaps{HasFL2VA: true, HasRef2VA: true, HasTextEnc8B: true, HasTextEnc4B: true}
	for _, size := range []string{"8b", "4b"} {
		p := validParams()
		p.TextEncSize = size
		if errs := p.Validate(capsEnc, exists); len(errs) != 0 {
			t.Errorf("%s with adapters present rejected: %v", size, errs)
		}
	}
	// lup + sparse is a supported combination (the engine rebuilds the
	// sparse pass for the hi-res layout at the lup transition).
	capsVeda := ModelCaps{HasFL2VA: true, HasRef2VA: true, HasVeda: true}
	for _, method := range []string{"sol", "veda"} {
		p := validParams()
		p.LupEnabled, p.Sparse = true, method
		if method == "sol" {
			p.SolMinTokens = 100 // small geometry would otherwise stay dense
		} else {
			p.VedaSparsity = 0.9 // normalize() only snaps it for sparse=veda
		}
		if errs := p.Validate(capsVeda, exists); len(errs) != 0 {
			t.Errorf("lup + %s rejected: %v", method, errs)
		}
	}
}

func TestNormalizeDropsOtherModesConditioning(t *testing.T) {
	raw := map[string]any{"mode": "anchor", "first_frame": "a.png", "refs": []any{map[string]any{"name": "b.png", "kind": "image"}}, "frames": 30}
	p, err := decodeParams(raw)
	if err != nil {
		t.Fatal(err)
	}
	if p.Refs != nil || p.FirstFrame != "a.png" || p.Frames != 39 || p.RunMode != "oneshot" {
		t.Fatalf("normalize: %+v", p)
	}
}

func TestBuildOneShotArgs(t *testing.T) {
	inputs := t.TempDir()
	p := validParams()
	p.Mode = "ref"
	p.Refs = []Ref{
		{Name: "a.png", Kind: "image"},
		{Name: "clip.mp4", Kind: "video", Mode: "replace", PairedAudio: "voice.wav"},
		{Name: "quiet.mp4", Kind: "video", Mode: "silent"},
		{Name: "voice.wav", Kind: "audio"},
	}
	p.RenderWidth, p.RenderHeight = 384, 384
	p.TokenReduction = true
	p.UseInt8RowFC2 = true
	p.Loras = []Lora{{Path: "rel/turbo.safetensors", Strength: 0.7}}
	p.LupLoras = []Lora{{Path: "/abs/hires.safetensors", Strength: 1}}
	p.LupEnabled = true
	got := BuildOneShotArgs(p, "/m", inputs, "/out/take.mp4", "", "")
	if len(got) != 2 || got[0] != "--config" {
		t.Fatalf("BuildOneShotArgs = %q, want [--config path]", got)
	}
	if got[1] != filepath.Join(inputs, "h3_active_config.json") {
		t.Fatalf("config path = %q", got[1])
	}
	var cfg map[string]any
	data, err := os.ReadFile(got[1])
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatal(err)
	}
	number := func(key string) float64 {
		v, ok := cfg[key].(float64)
		if !ok {
			t.Fatalf("config %s = %v, want a number", key, cfg[key])
		}
		return v
	}
	if cfg["model-dir"] != "/m" || cfg["prompt"] != "a shot" || cfg["output"] != "/out/take.mp4" {
		t.Fatalf("config basics = %v", cfg)
	}
	if number("width") != 512 || number("height") != 512 ||
		number("render-width") != 384 || number("render-height") != 384 ||
		number("frames") != 22 || number("steps") != 4 || number("layers") != 50 ||
		number("seed") != 7 {
		t.Fatalf("config geometry = %v", cfg)
	}
	if cfg["token-reduction"] != true || cfg["use-int8-row-fc2"] != true ||
		cfg["lup-enabled"] != true || cfg["profile"] != true ||
		cfg["show"] != true || cfg["preview-mode"] != "estimate" {
		t.Fatalf("config toggles = %v", cfg)
	}
	// The dev knobs and the affirmative int8 keys: validParams carries
	// dev-zero-copy-weights "0"; nil int8 pointers and unset dev
	// tuners must be omitted entirely (engine defaults apply).
	if cfg["dev-zero-copy-weights"] != "0" {
		t.Errorf("dev-zero-copy-weights = %v", cfg["dev-zero-copy-weights"])
	}
	for _, key := range []string{
		"use-int8-mlp", "use-int8-qkv", "use-int8-attention-out",
		"use-int8-head-major-attention-out", "use-int8-fused-inputs",
		"use-int8-fused-qkv-rope", "use-int8-vector-qkv-rms",
		"use-int8-cached-scales", "use-int8-fc1-known-k",
		"use-int8-128t-quantizer", "dev-qwen-prefetch",
		"dev-qwen-prefetch-depth", "dev-ffmpeg", "dev-ffprobe",
		"use-slower-bf16-mlp", "use-bf16-enc", "use-bf16-dec",
	} {
		if _, has := cfg[key]; has {
			t.Errorf("config should omit %q: %v", key, cfg[key])
		}
	}
	mlpOff := false
	depth := 4
	bf16Off := false
	p.UseInt8Mlp = &mlpOff
	p.DevQwenPrefetchDepth = &depth
	p.UseBf16Enc = &bf16Off
	got = BuildOneShotArgs(p, "/m", inputs, "/out/take.mp4", "/usr/bin/ffmpeg", "/usr/bin/ffprobe")
	data, err = os.ReadFile(got[1])
	if err != nil {
		t.Fatal(err)
	}
	cfg = nil
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatal(err)
	}
	if cfg["use-int8-mlp"] != false {
		t.Errorf("use-int8-mlp = %v, want explicit false", cfg["use-int8-mlp"])
	}
	if number("dev-qwen-prefetch-depth") != 4 {
		t.Errorf("dev-qwen-prefetch-depth = %v", cfg["dev-qwen-prefetch-depth"])
	}
	// An explicit false must survive omitempty (only nil drops the key);
	// the untouched decoder flag stays omitted (engine default on).
	if cfg["use-bf16-enc"] != false {
		t.Errorf("use-bf16-enc = %v, want explicit false", cfg["use-bf16-enc"])
	}
	if _, has := cfg["use-bf16-dec"]; has {
		t.Errorf("use-bf16-dec should stay omitted: %v", cfg)
	}
	if cfg["dev-ffmpeg"] != "/usr/bin/ffmpeg" || cfg["dev-ffprobe"] != "/usr/bin/ffprobe" {
		t.Errorf("tool passthrough = %v", cfg)
	}
	if _, has := cfg["use-int8-qkv"]; has {
		t.Errorf("use-int8-qkv should stay omitted: %v", cfg)
	}
	refs, ok := cfg["references"].([]any)
	if !ok || len(refs) != 4 {
		t.Fatalf("references = %v", cfg["references"])
	}
	ref0 := refs[0].(map[string]any)
	if ref0["type"] != "image" || ref0["path"] != filepath.Join(inputs, "a.png") {
		t.Fatalf("reference 0 = %v", ref0)
	}
	ref1 := refs[1].(map[string]any)
	if ref1["type"] != "video-audio" || ref1["audio-path"] != filepath.Join(inputs, "voice.wav") {
		t.Fatalf("reference 1 = %v", ref1)
	}
	ref2 := refs[2].(map[string]any)
	if ref2["type"] != "video" || ref2["audio"] != false {
		t.Fatalf("reference 2 = %v", ref2)
	}
	loras, ok := cfg["loras"].([]any)
	if !ok || len(loras) != 1 {
		t.Fatalf("loras = %v", cfg["loras"])
	}
	lora0 := loras[0].(map[string]any)
	if lora0["path"] != filepath.Join(inputs, "rel/turbo.safetensors") || lora0["strength"] != 0.7 {
		t.Fatalf("lora 0 = %v", lora0)
	}
	lupLoras, ok := cfg["lup-loras"].([]any)
	if !ok || len(lupLoras) != 1 {
		t.Fatalf("lup-loras = %v", cfg["lup-loras"])
	}
	if lupLoras[0].(map[string]any)["path"] != "/abs/hires.safetensors" {
		t.Fatalf("lup lora 0 = %v", lupLoras[0])
	}

	off := false
	p = validParams()
	p.Mode, p.FirstFrame, p.LastFrame = "anchor", "f.png", "l.png"
	p.Preview = &off
	p.SSDStreaming, p.UseInt8RowFC2, p.CoreReuse = true, true, 4
	got = BuildOneShotArgs(p, "/m", inputs, "/o.mp4", "", "")
	data, err = os.ReadFile(got[1])
	if err != nil {
		t.Fatal(err)
	}
	cfg = nil
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatal(err)
	}
	if cfg["first-frame"] != filepath.Join(inputs, "f.png") ||
		cfg["last-frame"] != filepath.Join(inputs, "l.png") {
		t.Fatalf("anchors = %v", cfg)
	}
	if cfg["core-reuse"] != float64(4) || cfg["ssd-streaming"] != true {
		t.Fatalf("reuse/ssd = %v", cfg)
	}
	if _, has := cfg["use-int8-row-fc2"]; has {
		t.Errorf("SSD streaming should suppress int8 row FC2: %v", cfg)
	}
	if _, has := cfg["show"]; has {
		t.Errorf("preview off should not set show: %v", cfg)
	}
	if _, has := cfg["preview-mode"]; has {
		t.Errorf("preview off should not set preview-mode: %v", cfg)
	}
}

func TestBuildInteractiveLaunchArgsOmitsPrompt(t *testing.T) {
	p := validParams()
	p.Prompt = "a shot"
	inputs := t.TempDir()
	got := BuildInteractiveLaunchArgs(p, "/m", inputs, "", "")
	if len(got) != 2 || got[0] != "--config" {
		t.Fatalf("BuildInteractiveLaunchArgs = %q, want [--config path]", got)
	}
	// The config path must be absolute: h3 runs with its own working dir.
	if got[1] != filepath.Join(inputs, "h3_active_config.json") {
		t.Fatalf("config path = %q, want %q", got[1], filepath.Join(inputs, "h3_active_config.json"))
	}
	if p.Prompt != "a shot" {
		t.Fatalf("BuildInteractiveLaunchArgs mutated caller prompt: %q", p.Prompt)
	}
	data, err := os.ReadFile(got[1])
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatal(err)
	}
	// h3's main only starts the REPL for a prompt-less launch config.
	if _, has := cfg["prompt"]; has {
		t.Errorf("interactive launch config must omit prompt: %v", cfg["prompt"])
	}
	// Non-REPL launch knobs must still be seeded.
	if cfg["model-dir"] != "/m" || cfg["frames"] != float64(22) || cfg["steps"] != float64(4) {
		t.Errorf("interactive launch config basics = %v", cfg)
	}
}

func TestBuildInteractiveCommands(t *testing.T) {
	p := validParams()
	p.Mode = "ref"
	p.Refs = []Ref{{Name: "a.png", Kind: "image"}}
	p.Prompt = "line one\n\nline two"
	got := BuildInteractiveCommands(p, "/in", "/work")
	if got[0] != "!output /work" {
		t.Fatalf("first command = %q", got[0])
	}
	if last := got[len(got)-1]; last != "line one line two" {
		t.Fatalf("prompt not flattened: %q", last)
	}
	joined := strings.Join(got, "\n")
	for _, want := range []string{"!size 512x512", "!frames 22", "!seed 7", "!show on", "!render-size native", "!refs free", "!ref-image /in/a.png"} {
		if !strings.Contains(joined, want) {
			t.Errorf("commands missing %q:\n%s", want, joined)
		}
	}
	// The engine only understands "free", never "clear".
	for _, unwanted := range []string{"!refs clear", "!first clear", "!last clear"} {
		if strings.Contains(joined, unwanted) {
			t.Errorf("commands contain %q:\n%s", unwanted, joined)
		}
	}
	// A resident session carries state between renders, so every knob is
	// set explicitly even at defaults.
	for _, want := range []string{"!first free", "!last free", "!text-enc 32b",
		"!f16-dit off", "!reference-rope off", "!lora free", "!lup-lora free", "!lup off",
		"!reuse 1", "!core-reuse 1", "!preview-mode estimate",
		"!use-bf16-enc on", "!use-bf16-dec on"} {
		if !strings.Contains(joined, want) {
			t.Errorf("commands missing %q:\n%s", want, joined)
		}
	}
	if strings.Contains(joined, "!lup-scale") {
		t.Errorf("disabled lup should not set lup parameters:\n%s", joined)
	}
}

func TestBuildInteractiveCommandsBf16Toggles(t *testing.T) {
	p := validParams()
	off := false
	p.UseBf16Enc = &off
	joined := strings.Join(BuildInteractiveCommands(p, "/in", "/work"), "\n")
	if !strings.Contains(joined, "!use-bf16-enc off") {
		t.Errorf("commands missing explicit encoder off:\n%s", joined)
	}
	if strings.Contains(joined, "!use-bf16-enc on") {
		t.Errorf("encoder emitted as on despite explicit off:\n%s", joined)
	}
	// nil means the engine default (on) — a resident session must be told
	// so explicitly rather than inherit a previous render's flip.
	if !strings.Contains(joined, "!use-bf16-dec on") {
		t.Errorf("nil decoder flag should emit the engine default (on):\n%s", joined)
	}
}

func TestBuildInteractiveCommandsRefKinds(t *testing.T) {
	p := validParams()
	p.Mode = "ref"
	p.Refs = []Ref{
		{Name: "a.png", Kind: "image"},
		{Name: "clip.mp4", Kind: "video"},
		{Name: "quiet.mp4", Kind: "video", Mode: "silent"},
		{Name: "voice.wav", Kind: "audio"},
		{Name: "clip2.mp4", Kind: "video", Mode: "replace", PairedAudio: "alt.wav"},
	}
	got := BuildInteractiveCommands(p, "/in", "/work")
	joined := strings.Join(got, "\n") + "\n"
	for _, want := range []string{
		"!ref-image /in/a.png\n",
		"!ref-video /in/clip.mp4\n",
		"!ref-video /in/quiet.mp4 silent\n",
		"!ref-audio /in/voice.wav\n",
		"!ref-video-audio /in/clip2.mp4 /in/alt.wav\n",
	} {
		if !strings.Contains(joined, want) {
			t.Errorf("commands missing %q:\n%s", want, joined)
		}
	}
}

func TestPreviewModePlumbing(t *testing.T) {
	p := validParams()
	p.PreviewMode = "raw"
	joined := strings.Join(BuildInteractiveCommands(p, "/in", "/work"), "\n")
	if !strings.Contains(joined, "!preview-mode raw") {
		t.Errorf("interactive commands missing raw preview mode:\n%s", joined)
	}
	inputs := t.TempDir()
	got := BuildOneShotArgs(p, "/m", inputs, "/out/take.mp4", "", "")
	data, err := os.ReadFile(got[1])
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatal(err)
	}
	if cfg["preview-mode"] != "raw" {
		t.Errorf("config preview-mode = %v, want raw", cfg["preview-mode"])
	}
}

func TestBuildInteractiveCommandsFeatures(t *testing.T) {
	p := validParams()
	p.TextEncSize = "8b"
	p.UseF16Dit = true
	p.Loras = []Lora{
		{Path: "rel/turbo.safetensors", Strength: 0.5},
		{Path: "/abs/extra.safetensors", Strength: 1},
	}
	p.LupLoras = []Lora{{Path: "hires.safetensors", Strength: 0.25}}
	p.LupEnabled = true
	p.LupScale, p.LupDenoise = 2, 0.6
	p.LupSteps, p.LupShift, p.LupStartOffset = 4, 8, 0.4
	got := BuildInteractiveCommands(p, "/in", "/work")
	joined := strings.Join(got, "\n")
	for _, want := range []string{
		"!text-enc 8b", "!f16-dit on",
		"!lora free",
		"!lora-add /in/rel/turbo.safetensors 0.5",
		"!lora-add /abs/extra.safetensors 1",
		"!lup-lora free",
		"!lup-lora-add /in/hires.safetensors 0.25",
		"!lup on",
		"!lup-scale 2", "!lup-denoise 0.6", "!lup-steps 4",
		"!lup-shift 8", "!lup-start-offset 0.4",
	} {
		if !strings.Contains(joined, want) {
			t.Errorf("commands missing %q:\n%s", want, joined)
		}
	}
	// The reset commands must precede the adds, or a resident session
	// accumulates stale LoRAs.
	loraFree := strings.Index(joined, "!lora free")
	loraAdd := strings.Index(joined, "!lora-add")
	lupFree := strings.Index(joined, "!lup-lora free")
	lupAdd := strings.Index(joined, "!lup-lora-add")
	if loraFree < 0 || loraAdd < loraFree || lupFree < 0 || lupAdd < lupFree {
		t.Errorf("LoRA resets do not precede their adds:\n%s", joined)
	}
}

func TestBuildInteractiveCommandsSsdInt8Order(t *testing.T) {
	// The engine rejects !ssd-streaming on while int8 row FC2 is on, so a
	// resident session's stale int8 state must be cleared first.
	p := validParams()
	p.SSDStreaming, p.UseInt8RowFC2 = true, true
	got := BuildInteractiveCommands(p, "/in", "/work")
	joined := strings.Join(got, "\n")
	int8Clear := strings.Index(joined, "!use-int8-row-fc2 off")
	ssdOn := strings.Index(joined, "!ssd-streaming on")
	if int8Clear < 0 || ssdOn < 0 || int8Clear > ssdOn {
		t.Errorf("int8-off does not precede ssd-on:\n%s", joined)
	}
	// With SSD on, the intended int8 value is off in both places.
	if strings.Contains(joined, "!use-int8-row-fc2 on") {
		t.Errorf("SSD render should never enable int8 row FC2:\n%s", joined)
	}
}

func TestRowFC2ForcedOffOnPreTensorOpsGPU(t *testing.T) {
	// A known pre-apple10 host ignores h3's int8 surface, and row FC2 is
	// rejected outright on GPUs without the Metal 4 API family — studio
	// must not send it on either route, whatever the form says.
	p := validParams()
	p.UseInt8RowFC2 = true
	p.NoTensorOpsGPU = true
	inputs := t.TempDir()
	args := BuildOneShotArgs(p, "/m", inputs, "/out/take.mp4", "", "")
	data, err := os.ReadFile(args[1])
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatal(err)
	}
	if _, has := cfg["use-int8-row-fc2"]; has {
		t.Errorf("pre-M5 one-shot config should omit use-int8-row-fc2: %v", cfg)
	}
	joined := strings.Join(BuildInteractiveCommands(p, "/in", "/work"), "\n")
	if !strings.Contains(joined, "!use-int8-row-fc2 off") || strings.Contains(joined, "!use-int8-row-fc2 on") {
		t.Errorf("pre-M5 REPL should force int8 row FC2 off:\n%s", joined)
	}
}

func contains(haystack []string, needle string) bool {
	for _, s := range haystack {
		if s == needle {
			return true
		}
	}
	return false
}

func TestEnvFor(t *testing.T) {
	p := validParams()
	p.Env = map[string]string{"PATH": "/evil", "H3_TEST_VAR": "1"}
	env := envFor(p)
	if contains(env, "PATH=/evil") || !contains(env, "H3_TEST_VAR=1") || !contains(env, "KITTY_WINDOW_ID=1") {
		t.Fatalf("envFor = %q", env)
	}
}

func TestShellQuote(t *testing.T) {
	if got := displayCommand([]string{"H3_X=a b"}, []string{"h3", "-p", "it's"}); got != `H3_X='a b' h3 -p 'it'\''s'` {
		t.Fatalf("displayCommand = %s", got)
	}
}

func TestMediaPathStaysInsideSession(t *testing.T) {
	cfg := newTestConfig(t)
	good, err := cfg.MediaPath("s1", "inputs/a.png")
	if err != nil || good != filepath.Join(cfg.Sessions, "s1", "inputs", "a.png") {
		t.Fatalf("MediaPath good = %q, %v", good, err)
	}
	for _, rel := range []string{"../../etc/passwd", "secrets/x", "inputs/../../../x", "inputs/.thumbs/x.jpg", "setting.json", "inputs", "../s2/inputs/a.png"} {
		if abs, err := cfg.MediaPath("s1", rel); err == nil {
			t.Errorf("MediaPath(%q) accepted: %q", rel, abs)
		}
	}
	if dir, err := cfg.SessionDir("../../etc"); err != nil || filepath.Dir(dir) != cfg.Sessions {
		t.Errorf("SessionDir escaped: %q %v", dir, err)
	}
	if _, err := cfg.InputPath("s1", "../x.png"); err == nil {
		t.Error("InputPath accepted a path")
	}
	for _, rel := range []string{"../x", "s1/../../x", ".hidden/x"} {
		if abs, err := cfg.ResolveSessionsPath(rel); err == nil && !strings.HasPrefix(abs, cfg.Sessions) {
			t.Errorf("ResolveSessionsPath(%q) escaped: %q", rel, abs)
		}
	}
}

func TestHostAllowed(t *testing.T) {
	cfg := newTestConfig(t)
	for host, want := range map[string]bool{
		"127.0.0.1:8710": true, "localhost:8710": true, "[::1]:8710": true, "192.168.1.5:8710": true,
		"evil.example:8710": false, "": false,
	} {
		if got := cfg.hostAllowed(host); got != want {
			t.Errorf("hostAllowed(%q) = %v, want %v", host, got, want)
		}
	}
}

func TestWriteJSONAtomicConcurrent(t *testing.T) {
	path := filepath.Join(t.TempDir(), "setting.json")
	var wg sync.WaitGroup
	for i := 0; i < 20; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			if err := writeJSONAtomic(path, map[string]any{"i": i, "pad": strings.Repeat("x", 4096)}); err != nil {
				t.Error(err)
			}
		}(i)
	}
	wg.Wait()
	if data := readJSONObject(path); data["pad"] == nil {
		t.Fatal("file did not parse after concurrent writes")
	}
	entries, _ := os.ReadDir(filepath.Dir(path))
	if len(entries) != 1 {
		t.Fatalf("temp files left behind: %d entries", len(entries))
	}
}

func kittyLine(rgb []byte, w, h int) string {
	b := base64.StdEncoding.EncodeToString(rgb)
	parts := []string{b[:8], b[8:16], b[16:]}
	var line strings.Builder
	for i, part := range parts {
		attrs := "m=1"
		if i == 0 {
			attrs = "a=T,f=24,t=d,s=" + itoa(w) + ",v=" + itoa(h) + ",w=8,h=4,m=1"
		} else if i == len(parts)-1 {
			attrs = "m=0"
		}
		line.WriteString("\033_G" + attrs + ";" + part + "\033\\")
	}
	return line.String()
}

func itoa(v int) string { return strconv.Itoa(v) }

func TestPreviewParser(t *testing.T) {
	rgb := make([]byte, 4*2*3)
	for i := range rgb {
		rgb[i] = byte(i)
	}
	for _, status := range []string{
		"h3: denoise preview 3/8, video frame 5/22 via kitty",
		"h3: preview 3/8, frame 5/22",
	} {
		state := newH3PreviewState()
		if _, ok := state.feed(status); ok {
			t.Fatal("status line produced a frame")
		}
		frame, ok := state.feed(kittyLine(rgb, 4, 2))
		if !ok {
			t.Fatalf("no frame after %q", status)
		}
		if frame.Width != 4 || frame.Height != 2 || frame.Step != 3 || frame.Total != 8 || frame.FrameIndex != 5 || frame.FrameTotal != 22 {
			t.Fatalf("frame = %+v", frame)
		}
		path := filepath.Join(t.TempDir(), previewFileName(frame))
		if filepath.Base(path) != "s003of008-f005of022.png" {
			t.Fatalf("preview name = %s", filepath.Base(path))
		}
		if err := writePreviewPNG(path, frame); err != nil {
			t.Fatal(err)
		}
		if _, ok := state.feed("unrelated line"); ok {
			t.Fatal("state not reset")
		}
	}
	if text, kitty := kittyPayload("prefix \033_Ga=T;xx\033\\"); !kitty || text != "prefix" {
		t.Fatalf("kittyPayload = %q %v", text, kitty)
	}
}

func TestPrunePreviews(t *testing.T) {
	dir := t.TempDir()
	names := []string{"s001of002-f000of003.png", "s001of002-f001of003.png", "s001of002-f002of003.png",
		"s002of002-f000of003.png", "s002of002-f001of003.png", "s002of002-f002of003.png"}
	for _, name := range names {
		if err := os.WriteFile(filepath.Join(dir, name), nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	kept := prunePreviews(dir)
	want := []string{"s001of002-f001of003.png", "s002of002-f000of003.png", "s002of002-f001of003.png", "s002of002-f002of003.png"}
	if !reflect.DeepEqual(kept, want) {
		t.Fatalf("kept %q, want %q", kept, want)
	}
}

func TestLineSplitter(t *testing.T) {
	type event struct {
		line      string
		overwrite bool
	}
	var emitted []event
	var committed []string
	s := &lineSplitter{
		emit:   func(line string, overwrite bool) { emitted = append(emitted, event{line, overwrite}) },
		commit: func(line string) { committed = append(committed, line) },
	}
	// h3's progress format: "\r%-25s %4d/%-4d" repeated, "\n" when a phase ends.
	stream := "Seed: 7\n\rdenoise      0/3   \rdenoise      1/3   \rdenoise      3/3   \n\rFFmpeg   0/22\rFFmpeg  22/22\nDone -> x.mp4 [1.0s]\n"
	for i := 0; i < len(stream); i += 5 { // feed in awkward chunks
		end := min(i+5, len(stream))
		s.feed([]byte(stream[i:end]))
	}
	s.close()
	wantEmitted := []event{
		{"Seed: 7", false}, {"denoise      0/3", false}, {"denoise      1/3", true}, {"denoise      3/3", true},
		{"FFmpeg   0/22", false}, {"FFmpeg  22/22", true}, {"Done -> x.mp4 [1.0s]", false},
	}
	if !reflect.DeepEqual(emitted, wantEmitted) {
		t.Fatalf("emitted %#v", emitted)
	}
	wantCommitted := []string{"Seed: 7", "denoise      3/3", "FFmpeg  22/22", "Done -> x.mp4 [1.0s]"}
	if !reflect.DeepEqual(committed, wantCommitted) {
		t.Fatalf("committed %q", committed)
	}
}

func TestProgressAndStages(t *testing.T) {
	phase, n, total, ok := parseProgress("denoise                      3/8   ")
	if !ok || phase != "denoise" || n != 3 || total != 8 || stageFor(phase) != "denoise" {
		t.Fatalf("parseProgress = %q %d %d %v", phase, n, total, ok)
	}
	if _, _, _, ok := parseProgress("h3: preview 3/8"); ok {
		t.Fatal("h3 diagnostic parsed as progress")
	}
	for phase, stage := range map[string]string{"text encoder": "encode", "load transformer core": "load", "video VAE load": "decode", "FFmpeg": "mp4"} {
		if got := stageFor(phase); got != stage {
			t.Errorf("stageFor(%q) = %q, want %q", phase, got, stage)
		}
	}
	row, ok := parseProfile("h3 profile: H3 DiT  GPU Euler denoise wall=  335.518s wait= 1.0s")
	if !ok || row.Component != "H3 DiT" || row.Stage != "GPU Euler denoise" || row.Wall != 335.518 {
		t.Fatalf("parseProfile = %+v %v", row, ok)
	}
}

func TestFailureHints(t *testing.T) {
	cases := map[string]string{
		"h3: command buffer failed: kIOGPUCommandBufferCallbackErrorImpactingInteractivity": "watchdog",
		"h3: out of memory allocating attention":                                            "memory",
		"h3: cannot open /m/FL2VA/transformer/config.json":                                  "Model dialog",
	}
	for line, want := range cases {
		if hint := hintFor([]string{"FFmpeg   0/22", line}); !strings.Contains(hint, want) {
			t.Errorf("hintFor(%q) = %q, want mention of %q", line, hint, want)
		}
	}
	if hint := hintFor([]string{"FFmpeg  22/22"}); hint != "" {
		t.Errorf("progress line produced a hint: %q", hint)
	}
	if got := lastMeaningfulLine([]string{"denoise  8/8", "h3: bad thing", "h3 profile: x  y wall= 1s"}); got != "h3: bad thing" {
		t.Errorf("lastMeaningfulLine = %q", got)
	}
}

func TestMP4Finalized(t *testing.T) {
	dir := t.TempDir()
	box := func(kind string, size int) []byte {
		b := make([]byte, size)
		binary.BigEndian.PutUint32(b, uint32(size))
		copy(b[4:], kind)
		return b
	}
	complete := append(append(box("ftyp", 16), box("mdat", 64)...), box("moov", 32)...)
	partial := append(box("ftyp", 16), box("mdat", 64)[:40]...)
	noMoov := append(box("ftyp", 16), box("mdat", 64)...)
	for name, data := range map[string][]byte{"complete.mp4": complete, "partial.mp4": partial, "nomoov.mp4": noMoov} {
		if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if !mp4Finalized(filepath.Join(dir, "complete.mp4")) || mp4Finalized(filepath.Join(dir, "partial.mp4")) || mp4Finalized(filepath.Join(dir, "nomoov.mp4")) {
		t.Fatal("mp4Finalized misclassified a file")
	}
}

func TestEstimate(t *testing.T) {
	cfg := newTestConfig(t)
	outputs, _ := cfg.SessionSubdir("s1", "outputs")
	p := validParams()
	write := func(name string, params RenderParams, duration float64) {
		raw, _ := jsonRoundTrip(params)
		_ = writeJSONAtomic(filepath.Join(outputs, name), map[string]any{"state": "done", "duration_s": duration, "params": raw})
	}
	write("a.json", p, 100)
	write("b.json", p, 120)
	bigger := p
	bigger.Steps = 8
	write("c.json", bigger, 400)
	if seconds, samples, exact := cfg.Estimate("s1", p); seconds != 110 || samples != 2 || !exact {
		t.Fatalf("exact estimate = %v %d %v", seconds, samples, exact)
	}
	other := p
	other.Steps = 16
	if seconds, samples, exact := cfg.Estimate("s1", other); exact || samples != 3 || seconds <= 400 {
		t.Fatalf("scaled estimate = %v %d %v", seconds, samples, exact)
	}
}

func TestStaleConfigDoesNotOverrideFlags(t *testing.T) {
	root := t.TempDir()
	_ = os.MkdirAll(filepath.Join(root, "sessions"), 0o755)
	_ = writeJSONAtomic(filepath.Join(root, "sessions", "model.json"), map[string]any{"model": "/old/model"})
	cfg, err := NewConfig(Options{H3: "/bin/echo", Model: root, Root: root})
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Model() != root {
		t.Fatalf("model = %q, want the flag value %q", cfg.Model(), root)
	}
	if SavedPath(root, "model.json", "model") != "/old/model" {
		t.Fatal("SavedPath did not read the remembered value")
	}
}

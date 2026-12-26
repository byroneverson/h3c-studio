package server

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

var (
	legalFrames = func() []int {
		frames := make([]int, 0, 22)
		for n := 0; n < 22; n++ {
			frames = append(frames, 5+17*n)
		}
		return frames
	}()
	maxPixels = 768 * 1344

	envKeyRE = regexp.MustCompile(`^H3_[A-Z0-9_]{1,64}$`)
)

// Ref is one ordered reference from the UI.
type Ref struct {
	ID          string   `json:"id,omitempty"`
	Name        string   `json:"name"`
	Kind        string   `json:"kind"` // "image", "video", "audio"
	Mode        string   `json:"mode,omitempty"`
	PairedAudio string   `json:"pairedAudio,omitempty"`
	Duration    *float64 `json:"duration,omitempty"`
}

// Lora represents an individual dynamic LoRA weight directory and its application strength.
type Lora struct {
	Path     string  `json:"path"`
	Strength float32 `json:"strength"`
}

// RenderParams is the render request the UI sends (and setting.json stores).
type RenderParams struct {
	Session        string `json:"session_name"`
	Label          string `json:"label"`
	Mode           string `json:"mode"` // "ref" | "anchor" | "text"
	Prompt         string `json:"prompt"`
	Width          int    `json:"width"`
	Height         int    `json:"height"`
	RenderWidth    int    `json:"render_width"`
	RenderHeight   int    `json:"render_height"`
	Frames         int    `json:"frames"`
	Steps          int    `json:"steps"`
	Layers         int    `json:"layers"`
	Reuse          int    `json:"reuse"`
	CoreReuse      int    `json:"core_reuse"`
	Seed           int64  `json:"seed"`
	TokenReduction bool   `json:"token_reduction"`
	SSDStreaming   bool   `json:"ssd_streaming"`
	UseInt8RowFC2  bool   `json:"use_int8_row_fc2"`
	// NoTensorOpsGPU is set server-side (json:"-": never from a client)
	// when the startup probe identified a known pre-apple10 GPU: h3
	// ignores every int8 route there, and row FC2 — whose only effect is
	// inside the tensor-op int8 MLP, and which h3 rejects outright on
	// GPUs without the Metal 4 API family — must not be requested.
	NoTensorOpsGPU        bool     `json:"-"`
	Sparse                string   `json:"sparse"` // "off", "sol" or "veda"
	SolTau                float32  `json:"sol_tau"`
	SolMinTokens          int      `json:"sol_min_tokens"`
	SolStartFraction      *float32 `json:"sol_start_fraction"` // nil: the engine default
	VedaSparsity          float32  `json:"veda_sparsity"`
	VedaReferenceSparsity float32  `json:"veda_reference_sparsity"`
	TextEncSize           string   `json:"text_enc_size"`
	UseF16Dit             bool     `json:"use_f16_dit"`
	Loras                 []Lora   `json:"loras"`
	LupLoras              []Lora   `json:"lup_loras"`
	LupEnabled            bool     `json:"lup_enabled"`
	LupScale              float32  `json:"lup_scale"`
	LupDenoise            float32  `json:"lup_denoise"`
	LupSteps              int      `json:"lup_steps"`
	LupShift              int      `json:"lup_shift"`
	LupStartOffset        float32  `json:"lup_start_offset"`
	ReferenceImageSize    bool     `json:"reference_image_size"` // true for "max", false for "match"
	UseReferenceRope      bool     `json:"use_reference_rope"`
	// The affirmative int8 route keys (h3.c use-int8-*). nil = the
	// engine default (on wherever the hardware allows); false opts
	// one route back to its slower variant. They replaced the old
	// inverted use_slower_* fields when h3.c flipped the defaults.
	UseInt8Mlp                   *bool `json:"use_int8_mlp"`
	UseInt8Qkv                   *bool `json:"use_int8_qkv"`
	UseInt8AttentionOut          *bool `json:"use_int8_attention_out"`
	UseInt8HeadMajorAttentionOut *bool `json:"use_int8_head_major_attention_out"`
	UseInt8FusedInputs           *bool `json:"use_int8_fused_inputs"`
	UseInt8FusedQkvRope          *bool `json:"use_int8_fused_qkv_rope"`
	UseInt8VectorQkvRms          *bool `json:"use_int8_vector_qkv_rms"`
	UseInt8CachedScales          *bool `json:"use_int8_cached_scales"`
	UseInt8Fc1KnownK             *bool `json:"use_int8_fc1_known_k"`
	UseInt8128tQuantizer         *bool `json:"use_int8_128t_quantizer"`
	// Development knobs that used to be H3_* env vars (zero-copy
	// weight mapping, Qwen prefetch tuning); now config keys
	// (dev-zero-copy-weights, dev-qwen-prefetch[-depth]).
	DevZeroCopyWeights   string `json:"dev_zero_copy_weights"` // "", "0", "1" or "transformer"
	DevQwenPrefetch      *int   `json:"dev_qwen_prefetch"`     // nil: engine default
	DevQwenPrefetchDepth *int   `json:"dev_qwen_prefetch_depth"`
	// VAE bf16 routes: the video VAE encoder and decoder run bf16
	// weights (f32 reductions) by default; uncheck to force the f32
	// route for A/B debugging. nil means the engine default (on).
	UseBf16Enc       *bool  `json:"use_bf16_enc"`
	UseBf16Dec       *bool  `json:"use_bf16_dec"`
	RunMode          string `json:"run_mode"`
	Preview          *bool  `json:"preview"`
	PreviewAllFrames bool   `json:"previewAllFrames"`
	// PreviewMode is the engine's "preview-mode": "estimate" (default,
	// reconstructs the clean sample) or "raw" (literal noisy sample).
	PreviewMode string            `json:"preview_mode"`
	Refs        []Ref             `json:"refs"`
	FirstFrame  string            `json:"first_frame"`
	LastFrame   string            `json:"last_frame"`
	Env         map[string]string `json:"env"`
}

// H3Config matches the C/Objective-C JSON configuration structure exactly.
type H3Config struct {
	ModelDir              string        `json:"model-dir,omitempty"`
	Prompt                string        `json:"prompt,omitempty"`
	Output                string        `json:"output,omitempty"`
	Width                 int           `json:"width,omitempty"`
	Height                int           `json:"height,omitempty"`
	RenderWidth           int           `json:"render-width,omitempty"`
	RenderHeight          int           `json:"render-height,omitempty"`
	Frames                int           `json:"frames,omitempty"`
	Steps                 int           `json:"steps,omitempty"`
	Reuse                 int           `json:"reuse,omitempty"`
	Layers                int           `json:"layers,omitempty"`
	CoreReuse             int           `json:"core-reuse,omitempty"`
	Seed                  int64         `json:"seed,omitempty"`
	FirstFrame            string        `json:"first-frame,omitempty"`
	LastFrame             string        `json:"last-frame,omitempty"`
	ReferenceImageSize    string        `json:"ref-image-size,omitempty"`
	References            []H3RefConfig `json:"references,omitempty"`
	Show                  bool          `json:"show,omitempty"`
	PreviewFrames         int           `json:"preview-frames,omitempty"`
	PreviewMode           string        `json:"preview-mode,omitempty"`
	TokenReduction        bool          `json:"token-reduction,omitempty"`
	SSDStreaming          bool          `json:"ssd-streaming,omitempty"`
	UseInt8RowFC2         bool          `json:"use-int8-row-fc2,omitempty"`
	Sparse                string        `json:"sparse,omitempty"`
	SolTau                float32       `json:"sol-tau"`
	SolMinTokens          int           `json:"sol-min-tokens"`
	SolStartFraction      float32       `json:"sol-start-fraction"`
	VedaSparsity          float32       `json:"veda-sparsity,omitempty"`
	VedaReferenceSparsity float32       `json:"veda-reference-sparsity,omitempty"`
	TextEncSize           string        `json:"text-enc-size,omitempty"`
	UseF16Dit             bool          `json:"use-f16-dit,omitempty"`
	Loras                 []Lora        `json:"loras,omitempty"`
	LupLoras              []Lora        `json:"lup-loras,omitempty"`
	LupEnabled            bool          `json:"lup-enabled,omitempty"`
	LupScale              float32       `json:"lup-scale,omitempty"`
	LupDenoise            float32       `json:"lup-denoise,omitempty"`
	LupSteps              int           `json:"lup-steps,omitempty"`
	LupShift              int           `json:"lup-shift,omitempty"`
	LupStartOffset        float32       `json:"lup-start-offset,omitempty"`
	UseReferenceRope      bool          `json:"use-reference-rope,omitempty"`
	// Affirmative int8 keys (h3.c use-int8-*); a nil pointer omits the
	// key and lets the engine default (on) apply, so an explicit false
	// is the only way to darken a route.
	UseInt8Mlp                   *bool `json:"use-int8-mlp,omitempty"`
	UseInt8Qkv                   *bool `json:"use-int8-qkv,omitempty"`
	UseInt8AttentionOut          *bool `json:"use-int8-attention-out,omitempty"`
	UseInt8HeadMajorAttentionOut *bool `json:"use-int8-head-major-attention-out,omitempty"`
	UseInt8FusedInputs           *bool `json:"use-int8-fused-inputs,omitempty"`
	UseInt8FusedQkvRope          *bool `json:"use-int8-fused-qkv-rope,omitempty"`
	UseInt8VectorQkvRms          *bool `json:"use-int8-vector-qkv-rms,omitempty"`
	UseInt8CachedScales          *bool `json:"use-int8-cached-scales,omitempty"`
	UseInt8Fc1KnownK             *bool `json:"use-int8-fc1-known-k,omitempty"`
	UseInt8128tQuantizer         *bool `json:"use-int8-128t-quantizer,omitempty"`
	// Dev knobs (h3.c dev-* keys); empty/nil omits.
	DevZeroCopyWeights   string `json:"dev-zero-copy-weights,omitempty"`
	DevQwenPrefetch      *int   `json:"dev-qwen-prefetch,omitempty"`
	DevQwenPrefetchDepth *int   `json:"dev-qwen-prefetch-depth,omitempty"`
	// The bf16 VAE route toggles (h3.c use-bf16-enc / use-bf16-dec);
	// nil omits (engine default on).
	UseBf16Enc *bool `json:"use-bf16-enc,omitempty"`
	UseBf16Dec *bool `json:"use-bf16-dec,omitempty"`
	// Resolved ffmpeg/ffprobe paths, passed through so h3 uses the same
	// binaries the studio resolved (h3 reads these as dev-ffmpeg /
	// dev-ffprobe; the H3_FFMPEG/H3_FFPROBE env route is gone there).
	DevFfmpeg  string `json:"dev-ffmpeg,omitempty"`
	DevFfprobe string `json:"dev-ffprobe,omitempty"`
	Profile    bool   `json:"profile,omitempty"`
}

type H3RefConfig struct {
	Type      string `json:"type"`
	Path      string `json:"path"`
	AudioPath string `json:"audio-path,omitempty"`
	Audio     *bool  `json:"audio,omitempty"`
}

// decodeParams decodes a raw request object into typed params.
func decodeParams(raw map[string]any) (RenderParams, error) {
	var p RenderParams
	data, err := json.Marshal(raw)
	if err != nil {
		return p, err
	}
	if err := json.Unmarshal(data, &p); err != nil {
		return p, fmt.Errorf("bad render parameters: %w", err)
	}
	p.normalize()
	return p, nil
}

func (p *RenderParams) normalize() {
	p.Frames = snapFrames(p.Frames)
	if p.Reuse == 0 {
		p.Reuse = 1
	}
	if p.CoreReuse <= 0 {
		p.CoreReuse = 1 // engine default
	}
	if p.Steps == 0 {
		p.Steps = 4
	}
	if p.Layers == 0 {
		p.Layers = 50
	}
	p.Sparse = strings.ToLower(strings.TrimSpace(p.Sparse))
	switch p.Sparse {
	case "", "off":
		p.Sparse = "off"
	case "sol":
	case "veda":
	}
	if p.SolTau <= 0 {
		p.SolTau = 1.3
	}
	if p.SolMinTokens <= 0 {
		p.SolMinTokens = 12288
	}
	if p.SolStartFraction == nil {
		start := float32(0.2)
		p.SolStartFraction = &start
	}
	if p.Sparse == "veda" && p.VedaSparsity <= 0 {
		p.VedaSparsity = 0.9
	}
	p.TextEncSize = strings.ToLower(strings.TrimSpace(p.TextEncSize))
	if p.TextEncSize == "" {
		p.TextEncSize = "32b"
	}
	/* Zero lup values mean "unset" (the config JSON's omitempty drops them
	 * and the engine applies its own defaults). Snap them to the documented
	 * engine defaults here so the one-shot config, the REPL commands, and
	 * the estimate cache all agree on one value per knob. */
	if p.LupScale <= 0 {
		p.LupScale = 1.0
	}
	if p.LupDenoise <= 0 {
		p.LupDenoise = 0.75
	}
	if p.LupSteps < 2 {
		p.LupSteps = 3
	}
	if p.LupShift < 1 {
		p.LupShift = 6
	}
	if p.LupStartOffset <= 0 {
		p.LupStartOffset = 0.5
	}
	if p.RunMode != "interactive" {
		p.RunMode = "oneshot"
	}
	if p.PreviewMode == "" {
		p.PreviewMode = "estimate"
	}
	switch {
	case p.Mode == "ref" || p.Mode == "anchor" || p.Mode == "text":
	case len(p.Refs) > 0:
		p.Mode = "ref"
	case p.FirstFrame != "" || p.LastFrame != "":
		p.Mode = "anchor"
	default:
		p.Mode = "text"
	}
	if p.Mode != "ref" {
		p.Refs = nil
	}
	if p.Mode != "anchor" {
		p.FirstFrame, p.LastFrame = "", ""
	}
	for i := range p.Refs {
		if p.Refs[i].Kind == "video" && p.Refs[i].Mode == "" {
			p.Refs[i].Mode = "keep"
		}
	}
}

func (p RenderParams) PreviewOn() bool { return p.Preview == nil || *p.Preview }

func snapFrames(requested int) int {
	for _, frame := range legalFrames {
		if frame >= requested {
			return frame
		}
	}
	return legalFrames[len(legalFrames)-1]
}

// ModelCaps is what the configured checkpoint can run.
type ModelCaps struct {
	HasFL2VA     bool
	HasRef2VA    bool
	HasVeda      bool
	HasTextEnc8B bool
	HasTextEnc4B bool
}

// Validate returns human-readable problems with a render request.
func (p RenderParams) Validate(caps ModelCaps, exists func(string) bool) []string {
	errs := []string{}
	add := func(format string, args ...any) { errs = append(errs, fmt.Sprintf(format, args...)) }
	w, h := p.Width, p.Height
	if w%32 != 0 || h%32 != 0 {
		add("Width and height must be multiples of 32.")
	}
	if w < 32 || h < 32 {
		add("Width and height must be at least 32.")
	}
	if w*h > maxPixels {
		add("%dx%d is %s pixels; the ceiling is %s.", w, h, comma(w*h), comma(maxPixels))
	}
	if (p.RenderWidth == 0) != (p.RenderHeight == 0) || p.RenderWidth < 0 || p.RenderHeight < 0 ||
		p.RenderWidth%32 != 0 || p.RenderHeight%32 != 0 {
		add("Internal render size must be a pair of multiples of 32.")
	}
	if strings.TrimSpace(p.Prompt) == "" {
		add("Write a prompt.")
	}
	if p.Steps < 2 || p.Steps > 1000 {
		add("Steps must be between 2 and 1000.")
	}
	if p.Layers < 35 || p.Layers > 50 {
		add("Layers must be between 35 and 50.")
	}
	if p.Reuse < 1 || p.Reuse > 3 {
		add("Reuse must be 1, 2 or 3.")
	}
	/* Engine ranges (h3_valid_config): core reuse [1, 6] and it cannot be
	 * combined with denoiser reuse; int8 row FC2 cannot be combined with
	 * the BF16 MLP (the int8 MLP route explicitly darkened). */
	if p.CoreReuse < 1 || p.CoreReuse > 6 {
		add("Core reuse must be between 1 and 6.")
	}
	if p.CoreReuse > 1 && p.Reuse > 1 {
		add("Core reuse and denoiser reuse cannot be combined.")
	}
	if p.UseInt8RowFC2 && p.UseInt8Mlp != nil && !*p.UseInt8Mlp {
		add("int8 row FC2 cannot be combined with the BF16 MLP.")
	}
	switch p.TextEncSize {
	case "32b":
	case "8b":
		if !caps.HasTextEnc8B {
			add("The model directory is missing the 8b text encoder adapter (FL2VA/text_encoder_8b/adapter or Ref2VA/text_encoder_8b/adapter).")
		}
	case "4b":
		if !caps.HasTextEnc4B {
			add("The model directory is missing the 4b text encoder adapter (FL2VA/text_encoder_4b/adapter or Ref2VA/text_encoder_4b/adapter).")
		}
	default:
		add("Text encoder size must be 32b, 8b or 4b.")
	}
	if p.LupEnabled {
		if p.LupScale < 1 || p.LupScale > 4 {
			add("Latent upscaler scale must be in [1, 4].")
		}
		if p.LupDenoise <= 0 || p.LupDenoise > 1 {
			add("Latent upscaler denoise must be in (0, 1].")
		}
		if p.LupSteps < 2 || p.LupSteps > 1000 {
			add("Latent upscaler steps must be in [2, 1000].")
		}
		if p.LupShift < 1 || p.LupShift > 64 {
			add("Latent upscaler shift must be in [1, 64].")
		}
		if p.LupStartOffset < 0 || p.LupStartOffset >= 1 {
			add("Latent upscaler start offset must be in [0, 1).")
		}
	}
	/* lup + Veda/Sol is a supported combination: the engine rebuilds the
	 * sparse pass for the hi-res layout at the lup transition (P9). */
	if len(p.Loras) > 8 {
		add("At most 8 LoRAs.")
	}
	if len(p.LupLoras) > 8 {
		add("At most 8 latent upscaler LoRAs.")
	}
	for i, lora := range p.Loras {
		if lora.Strength < 0 {
			add("LoRA %d has a negative strength.", i+1)
		}
	}
	for i, lora := range p.LupLoras {
		if lora.Strength < 0 {
			add("Latent upscaler LoRA %d has a negative strength.", i+1)
		}
	}
	switch p.PreviewMode {
	case "estimate", "raw":
	default:
		add("Preview mode must be raw or estimate.")
	}
	if !caps.HasFL2VA {
		add("The model directory has no FL2VA/ pipeline, which every render needs.")
	}
	switch p.Sparse {
	case "sol":
		if p.SolTau <= 0 {
			add("Sol's routing threshold must be positive.")
		}
		if p.SolStartFraction != nil &&
			(*p.SolStartFraction < 0 || *p.SolStartFraction >= 1) {
			add("Sol's dense-start fraction must be in [0, 1).")
		}
		if p.TokenReduction {
			add("Sol-Attn sparse attention cannot be combined with token reduction.")
		}
	case "veda":
		if p.TokenReduction {
			add("Veda sparse attention cannot be combined with token reduction.")
		}
		if p.VedaSparsity <= 0 || p.VedaSparsity > 0.99 {
			add("Veda sparsity must be in (0, 0.99].")
		}
		if p.VedaReferenceSparsity < 0 || p.VedaReferenceSparsity > 0.99 {
			add("Veda reference sparsity must be in [0, 0.99].")
		}
		if !caps.HasVeda {
			add("Veda sparse attention needs the predictor bundle under the model directory's veda/ folder, which it doesn't have.")
		}
	case "off":
	default:
		add("Sparse attention must be off, sol or veda.")
	}

	checkInput := func(label, name string) {
		if name == "" {
			return
		}
		if name != filepath.Base(name) || strings.HasPrefix(name, ".") {
			add("%s has an invalid file name.", label)
		} else if exists != nil && !exists(name) {
			add("%s %s is not in this session's inputs.", label, name)
		}
	}

	images, videos, audio := 0, 0, 0
	audioDuration := 0.0
	for _, ref := range p.Refs {
		switch ref.Kind {
		case "image":
			images++
		case "video":
			videos++
			if ref.Mode == "replace" {
				if ref.PairedAudio == "" {
					add("Replacement audio is required for videos in replace mode.")
				}
				checkInput("Replacement audio", ref.PairedAudio)
			}
		case "audio":
			audio++
			if ref.Duration != nil {
				audioDuration += *ref.Duration
			}
		default:
			add("Each reference must be an image, video or audio file.")
			continue
		}
		checkInput("Reference", ref.Name)
		if (ref.Kind == "video" || ref.Kind == "audio") && ref.Duration != nil && *ref.Duration != 0 &&
			(*ref.Duration < 2 || *ref.Duration > 15) {
			add("%s must be between 2 and 15 seconds.", ref.Name)
		}
	}
	switch p.Mode {
	case "ref":
		if len(p.Refs) == 0 {
			add("Reference mode needs at least one reference.")
		}
		if len(p.Refs) > 0 && !caps.HasRef2VA {
			add("References need the Ref2VA pipeline, which the model directory doesn't have.")
		}
	case "anchor":
		if p.FirstFrame == "" && p.LastFrame == "" {
			add("Set a first or last frame, or switch to Prompt mode.")
		}
	}
	checkInput("First frame", p.FirstFrame)
	checkInput("Last frame", p.LastFrame)
	if audio > 0 && images == 0 && videos == 0 {
		add("A standalone audio reference must accompany an image or video.")
	}
	if images > 9 {
		add("At most 9 image references.")
	}
	if videos > 3 {
		add("At most 3 video references.")
	}
	if audio > 3 {
		add("At most 3 audio references.")
	}
	/* The engine hard-caps total reference audio at 15s ("ordered reference
	 * audio exceeds 15 seconds in total"); surface it here rather than
	 * letting the render fail late. There is no engine video-duration cap,
	 * so video refs carry no combined limit. */
	if audioDuration > 15 {
		add("Combined audio reference duration is %.1fs; the limit is 15s.", audioDuration)
	}
	/* The dev knobs replaced H3_* env vars; validate them here the way
	 * the env values were bounded. The engine clamps out-of-range
	 * prefetch numbers itself, but a config error is a louder failure. */
	if p.DevZeroCopyWeights != "" &&
		p.DevZeroCopyWeights != "0" && p.DevZeroCopyWeights != "1" &&
		p.DevZeroCopyWeights != "transformer" {
		add("dev_zero_copy_weights must be \"0\", \"1\" or \"transformer\".")
	}
	if p.DevQwenPrefetch != nil &&
		(*p.DevQwenPrefetch < 0 || *p.DevQwenPrefetch > 8) {
		add("dev_qwen_prefetch must be between 0 (off) and 8 workers.")
	}
	if p.DevQwenPrefetchDepth != nil &&
		(*p.DevQwenPrefetchDepth < 0 || *p.DevQwenPrefetchDepth > 6) {
		add("dev_qwen_prefetch_depth must be between 1 and 6.")
	}
	for key, value := range p.Env {
		if !envKeyRE.MatchString(key) {
			add("Environment variable %q is not allowed (only H3_* variables).", key)
		} else if len(value) > 256 || strings.ContainsAny(value, "\x00\n\r") {
			add("Environment variable %s has an invalid value.", key)
		}
	}
	return errs
}

// resolveLoraPath makes a LoRA path absolute against the session inputs
// directory (relative paths are session-relative, like references).
func resolveLoraPath(inputs, path string) string {
	if filepath.IsAbs(path) {
		return path
	}
	return filepath.Join(inputs, path)
}

// writeConfigJson serializes the RenderParams into our h3 JSON config format.
func writeConfigJson(p RenderParams, model, inputs, output, ffmpeg, ffprobe string) string {
	cfg := H3Config{
		ModelDir:       model,
		Prompt:         p.Prompt,
		Output:         output,
		Width:          p.Width,
		Height:         p.Height,
		RenderWidth:    p.RenderWidth,
		RenderHeight:   p.RenderHeight,
		Frames:         p.Frames,
		Steps:          p.Steps,
		Reuse:          p.Reuse,
		Layers:         p.Layers,
		CoreReuse:      p.CoreReuse,
		Seed:           p.Seed,
		TokenReduction: p.TokenReduction,
		SSDStreaming:   p.SSDStreaming,
		// The engine treats SSD streaming + int8 row FC2 as mutually
		// exclusive (the REPL refuses the combination); mirror that here.
		// Row FC2 is also dropped on known pre-apple10 hosts, where the
		// engine ignores the int8 surface and would reject the flag
		// outright on GPUs without the Metal 4 API family.
		UseInt8RowFC2:         p.UseInt8RowFC2 && !p.SSDStreaming && !p.NoTensorOpsGPU,
		Sparse:                p.Sparse,
		SolTau:                p.SolTau,
		SolMinTokens:          p.SolMinTokens,
		VedaSparsity:          p.VedaSparsity,
		VedaReferenceSparsity: p.VedaReferenceSparsity,
		TextEncSize:           p.TextEncSize,
		UseF16Dit:             p.UseF16Dit,
		LupEnabled:            p.LupEnabled,
		LupScale:              p.LupScale,
		LupDenoise:            p.LupDenoise,
		LupSteps:              p.LupSteps,
		LupShift:              p.LupShift,
		LupStartOffset:        p.LupStartOffset,
		UseReferenceRope:      p.UseReferenceRope,
		// Affirmative int8 keys pass through as pointers: nil omits the
		// key (engine default on), an explicit false darkens one route.
		UseInt8Mlp:                   p.UseInt8Mlp,
		UseInt8Qkv:                   p.UseInt8Qkv,
		UseInt8AttentionOut:          p.UseInt8AttentionOut,
		UseInt8HeadMajorAttentionOut: p.UseInt8HeadMajorAttentionOut,
		UseInt8FusedInputs:           p.UseInt8FusedInputs,
		UseInt8FusedQkvRope:          p.UseInt8FusedQkvRope,
		UseInt8VectorQkvRms:          p.UseInt8VectorQkvRms,
		UseInt8CachedScales:          p.UseInt8CachedScales,
		UseInt8Fc1KnownK:             p.UseInt8Fc1KnownK,
		UseInt8128tQuantizer:         p.UseInt8128tQuantizer,
		DevZeroCopyWeights:           p.DevZeroCopyWeights,
		DevQwenPrefetch:              p.DevQwenPrefetch,
		DevQwenPrefetchDepth:         p.DevQwenPrefetchDepth,
		UseBf16Enc:                   p.UseBf16Enc,
		UseBf16Dec:                   p.UseBf16Dec,
		DevFfmpeg:                    ffmpeg,
		DevFfprobe:                   ffprobe,
		Profile:                      true,
	}
	if p.SolStartFraction != nil {
		cfg.SolStartFraction = *p.SolStartFraction
	}

	// Map the LoRA sets (relative paths are session-input relative).
	for _, lora := range p.Loras {
		cfg.Loras = append(cfg.Loras, Lora{
			Path:     resolveLoraPath(inputs, lora.Path),
			Strength: lora.Strength,
		})
	}
	for _, lora := range p.LupLoras {
		cfg.LupLoras = append(cfg.LupLoras, Lora{
			Path:     resolveLoraPath(inputs, lora.Path),
			Strength: lora.Strength,
		})
	}

	if p.ReferenceImageSize {
		cfg.ReferenceImageSize = "max"
	} else {
		cfg.ReferenceImageSize = "match"
	}

	if p.PreviewOn() {
		cfg.Show = true
		cfg.PreviewMode = p.PreviewMode
		if p.PreviewAllFrames {
			cfg.PreviewFrames = 999
		}
	}

	if p.FirstFrame != "" {
		cfg.FirstFrame = filepath.Join(inputs, p.FirstFrame)
	}
	if p.LastFrame != "" {
		cfg.LastFrame = filepath.Join(inputs, p.LastFrame)
	}

	for _, ref := range p.Refs {
		path := filepath.Join(inputs, ref.Name)
		refCfg := H3RefConfig{Path: path}

		switch {
		case ref.Kind == "image":
			refCfg.Type = "image"
		case ref.Kind == "audio":
			refCfg.Type = "audio"
		case ref.Mode == "silent":
			refCfg.Type = "video"
			falseVal := false
			refCfg.Audio = &falseVal
		case ref.Mode == "replace" && ref.PairedAudio != "":
			refCfg.Type = "video-audio"
			refCfg.AudioPath = filepath.Join(inputs, ref.PairedAudio)
		default:
			refCfg.Type = "video"
		}
		cfg.References = append(cfg.References, refCfg)
	}

	data, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return ""
	}

	configPath := filepath.Join(inputs, "h3_active_config.json")
	if err := os.WriteFile(configPath, data, 0644); err != nil {
		return ""
	}

	return configPath
}

// BuildOneShotArgs returns ["--config", configPath] for a one-shot render.
// ffmpeg/ffprobe are the studio-resolved tool paths, passed to h3 as the
// dev-ffmpeg/dev-ffprobe config keys.
func BuildOneShotArgs(p RenderParams, model, inputs, output, ffmpeg, ffprobe string) []string {
	configPath := writeConfigJson(p, model, inputs, output, ffmpeg, ffprobe)
	return []string{"--config", configPath}
}

// BuildInteractiveLaunchArgs returns ["--config", configPath] to start a resident REPL session.
func BuildInteractiveLaunchArgs(p RenderParams, model, inputs, ffmpeg, ffprobe string) []string {
	// h3's main takes the one-shot branch whenever the launch config
	// carries a prompt; the REPL only starts on a prompt-less config.
	// The prompt is sent per render as the final BuildInteractiveCommands
	// line (or typed at h3>), so omit it from the launch config.
	launch := p
	launch.Prompt = ""
	// Write the launch config inside the session's inputs dir (absolute
	// path): h3 runs with its own working directory (the binary's dir),
	// so a cwd-relative config path is not resolvable there.
	configPath := writeConfigJson(launch, model, inputs, "outputs/h3.mp4", ffmpeg, ffprobe)
	return []string{"--config", configPath}
}

// envFor returns the allowlisted environment entries for a render.
func envFor(p RenderParams) []string {
	env := []string{}
	for key, value := range p.Env {
		if envKeyRE.MatchString(key) && value != "" {
			env = append(env, key+"="+value)
		}
	}
	if p.PreviewOn() {
		env = append(env, "KITTY_WINDOW_ID=1")
	}
	return env
}

// BuildInteractiveCommands returns the REPL commands that configure one
// render, ending with the prompt itself. outputs is where h3 should write.
func BuildInteractiveCommands(p RenderParams, inputs, outputs string) []string {
	commands := []string{
		"!output " + outputs,
		fmt.Sprintf("!size %dx%d", p.Width, p.Height),
		fmt.Sprintf("!frames %d", p.Frames),
		fmt.Sprintf("!steps %d", p.Steps),
		fmt.Sprintf("!layers %d", p.Layers),
	}
	/* Both reuse knobs are always set: the engine only forbids core-reuse
	 * and denoiser-reuse being > 1 together (Validate rejects that), so
	 * emitting both cannot conflict, and skipping either would let a
	 * resident session inherit the previous render's value. */
	commands = append(commands,
		fmt.Sprintf("!reuse %d", p.Reuse),
		fmt.Sprintf("!core-reuse %d", p.CoreReuse),
		fmt.Sprintf("!seed %d", p.Seed))
	if p.PreviewOn() {
		commands = append(commands, "!show on", "!preview-mode "+p.PreviewMode)
	} else {
		commands = append(commands, "!show off")
	}
	if p.RenderWidth != 0 && p.RenderHeight != 0 {
		commands = append(commands, fmt.Sprintf("!render-size %dx%d", p.RenderWidth, p.RenderHeight))
	} else {
		commands = append(commands, "!render-size native")
	}
	/* The engine rejects !ssd-streaming on while int8 row FC2 is on, so a
	 * previous render's int8 state must be cleared before enabling SSD
	 * streaming (the toggle below then re-asserts the intended value). */
	if p.SSDStreaming {
		commands = append(commands, "!use-int8-row-fc2 off")
	}
	commands = append(commands,
		"!token-reduction "+onOff(p.TokenReduction),
		"!ssd-streaming "+onOff(p.SSDStreaming),
		"!use-int8-row-fc2 "+onOff(p.UseInt8RowFC2 && !p.SSDStreaming && !p.NoTensorOpsGPU),
		"!sparse "+p.Sparse,
	)
	if p.Sparse == "veda" {
		commands = append(commands,
			"!veda-sparsity "+fmt.Sprintf("%g", p.VedaSparsity))
	} else if p.Sparse == "sol" && p.SolStartFraction != nil {
		commands = append(commands,
			"!sol-tau "+fmt.Sprintf("%g", p.SolTau),
			fmt.Sprintf("!sol-min-tokens %d", p.SolMinTokens),
			"!sol-start-fraction "+fmt.Sprintf("%g", *p.SolStartFraction))
	}
	/* A resident REPL carries config state between renders, so every knob
	 * that has a REPL command is set explicitly on every render — never
	 * rely on the launch config or a previous render's values. (The
	 * use-int8-* route toggles and the remaining dev-* knobs have no
	 * REPL commands; they stay launch-config-only by design.) */
	commands = append(commands,
		"!text-enc "+p.TextEncSize,
		"!f16-dit "+onOff(p.UseF16Dit),
		"!reference-rope "+onOff(p.UseReferenceRope),
		/* nil means the engine default (on) — say so explicitly rather
		 * than let a resident session inherit a stale flip. */
		"!use-bf16-enc "+onOff(p.UseBf16Enc == nil || *p.UseBf16Enc),
		"!use-bf16-dec "+onOff(p.UseBf16Dec == nil || *p.UseBf16Dec),
	)
	/* Reset both LoRA sets before re-adding, so a render without LoRAs
	 * never inherits the previous render's set. */
	commands = append(commands, "!lora free")
	for _, lora := range p.Loras {
		commands = append(commands, fmt.Sprintf("!lora-add %s %g",
			resolveLoraPath(inputs, lora.Path), lora.Strength))
	}
	commands = append(commands, "!lup-lora free")
	for _, lora := range p.LupLoras {
		commands = append(commands, fmt.Sprintf("!lup-lora-add %s %g",
			resolveLoraPath(inputs, lora.Path), lora.Strength))
	}
	commands = append(commands, "!lup "+onOff(p.LupEnabled))
	if p.LupEnabled {
		commands = append(commands,
			"!lup-scale "+fmt.Sprintf("%g", p.LupScale),
			"!lup-denoise "+fmt.Sprintf("%g", p.LupDenoise),
			fmt.Sprintf("!lup-steps %d", p.LupSteps),
			fmt.Sprintf("!lup-shift %d", p.LupShift),
			"!lup-start-offset "+fmt.Sprintf("%g", p.LupStartOffset))
	}
	commands = append(commands,
		"!refs free",
		"!first free",
		"!last free",
	)
	for _, ref := range p.Refs {
		path := filepath.Join(inputs, ref.Name)
		switch {
		case ref.Kind == "image":
			commands = append(commands, "!ref-image "+path)
		case ref.Kind == "audio":
			commands = append(commands, "!ref-audio "+path)
		case ref.Mode == "silent":
			commands = append(commands, "!ref-video "+path+" silent")
		case ref.Mode == "replace" && ref.PairedAudio != "":
			commands = append(commands, "!ref-video-audio "+path+
				" "+filepath.Join(inputs, ref.PairedAudio))
		default:
			commands = append(commands, "!ref-video "+path)
		}
	}
	if p.FirstFrame != "" {
		commands = append(commands, "!first "+filepath.Join(inputs, p.FirstFrame))
	}
	if p.LastFrame != "" {
		commands = append(commands, "!last "+filepath.Join(inputs, p.LastFrame))
	}
	return append(commands, flattenLine(p.Prompt))
}

// flattenLine joins a multi-line prompt into one REPL line: h3 reads stdin a
// line at a time and treats a blank line as "repeat the last command".
func flattenLine(text string) string { return strings.Join(strings.Fields(text), " ") }

func onOff(v bool) string {
	if v {
		return "on"
	}
	return "off"
}

var shellSafeRE = regexp.MustCompile(`^[A-Za-z0-9_./:=@+,-]+$`)

func shellQuote(arg string) string {
	if shellSafeRE.MatchString(arg) {
		return arg
	}
	return "'" + strings.ReplaceAll(arg, "'", `'\''`) + "'"
}

// displayCommand renders env + argv as a copy-pasteable shell line.
func displayCommand(env []string, argv []string) string {
	parts := make([]string, 0, len(env)+len(argv))
	for _, entry := range env {
		key, value, _ := strings.Cut(entry, "=")
		parts = append(parts, key+"="+shellQuote(value))
	}
	for _, arg := range argv {
		parts = append(parts, shellQuote(arg))
	}
	return strings.Join(parts, " ")
}

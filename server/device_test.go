package server

import (
	"os"
	"path/filepath"
	"testing"
)

const m1Banner = `h3-metal 0.1.0-dev
Device: Apple M1 Max (applegpu_g13s)
  Apple GPU family      7
  Metal 4               yes`

const m5Banner = `h3-metal 0.1.0-dev
Device: Apple M5 Max (applegpu_g15p)
  Apple GPU family      10
  Metal 4               yes`

func writeFakeH3(t *testing.T, banner string, fail bool) string {
	t.Helper()
	script := "#!/bin/sh\ncat <<'BANNER'\n" + banner + "\nBANNER\n"
	if fail {
		script += "exit 1\n"
	}
	path := filepath.Join(t.TempDir(), "fakeh3")
	if err := os.WriteFile(path, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestDetectDevice(t *testing.T) {
	model := t.TempDir()
	cases := []struct {
		name  string
		h3    string
		model string
		want  DeviceInfo
	}{
		{
			// The M1 Max reports the Metal 4 API family but predates
			// tensor ops: gating must key off the family, not Metal 4.
			name:  "M1 Max has Metal 4 but no tensor ops",
			h3:    writeFakeH3(t, m1Banner, false),
			model: model,
			want:  DeviceInfo{Name: "Apple M1 Max", Family: 7, Metal4: true, Known: true},
		},
		{
			name:  "M5 Max runs tensor ops",
			h3:    writeFakeH3(t, m5Banner, false),
			model: model,
			want:  DeviceInfo{Name: "Apple M5 Max", Family: 10, Metal4: true, Known: true},
		},
		{name: "h3 failure is unknown", h3: writeFakeH3(t, m5Banner, true), model: model, want: DeviceInfo{}},
		{name: "missing model is unknown", h3: writeFakeH3(t, m5Banner, false), model: "", want: DeviceInfo{}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := &Config{h3: tc.h3, model: tc.model}
			dev := cfg.DetectDevice()
			if dev != tc.want {
				t.Errorf("DetectDevice = %+v, want %+v", dev, tc.want)
			}
			if cfg.Device() != dev {
				t.Error("DetectDevice did not cache the result")
			}
			if got := dev.TensorOps(); got != (tc.want.Known && tc.want.Family >= 10) {
				t.Errorf("TensorOps() = %v, want %v", got, tc.want.Known && tc.want.Family >= 10)
			}
		})
	}
}

func TestDefaultSessionSettingsRowFC2DefaultsOn(t *testing.T) {
	// Row FC2 defaults on regardless of the probed device: h3 ignores it
	// where the hardware cannot run it, and the server drops it on known
	// pre-M5 hosts — the fresh-session form keeps the engine's preferred
	// state instead of guessing from hardware.
	if defaultSessionSettings("s1")["use_int8_row_fc2"] != true {
		t.Error("row FC2 should default on")
	}
}

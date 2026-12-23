package server

import (
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// DeviceInfo is the GPU capability snapshot probed from h3 at startup.
// Known=false means the probe could not establish the device's
// capabilities; callers must then leave the int8 options ungated — h3's
// own runtime gate (tensor-ops compile + policy) stays the arbiter and
// silently ignores int8 routes the hardware cannot run.
type DeviceInfo struct {
	Name   string `json:"name"`   // e.g. "Apple M1 Max"
	Family int    `json:"family"` // Apple GPU family: M1=7 … M5=10+
	Metal4 bool   `json:"metal4"` // Metal 4 API family available
	Known  bool   `json:"known"`
}

// TensorOps reports whether the GPU is in the apple10 family (M5 and
// later), where h3's int8 tensor-op routes actually run. An M1 Max
// reports the Metal 4 API family but is *not* apple10 — its int8 flags
// are ignored by h3 — so gating keys off the family, not the Metal 4 bit.
func (d DeviceInfo) TensorOps() bool { return d.Known && d.Family >= 10 }

var (
	h3DeviceInfoRE   = regexp.MustCompile(`(?m)^Device: (.+?) \(`)
	h3DeviceFamilyRE = regexp.MustCompile(`(?m)^\s*Apple GPU family\s+(\d+)\s*$`)
	h3DeviceMetal4RE = regexp.MustCompile(`(?m)^\s*Metal 4\s+(yes|no)\s*$`)
)

// DetectDevice probes h3's device banner (config key "info": a
// header-only checkpoint inventory, ~60 ms) and caches the result on the
// Config. Any failure yields Known=false instead of an error: startup
// must not depend on the probe, and an unknown device leaves int8
// options alone.
func (c *Config) DetectDevice() DeviceInfo {
	dev := c.probeDevice()
	c.device = dev
	return dev
}

// Device returns the startup device snapshot. DetectDevice sets it once
// before the server starts, so reads need no locking.
func (c *Config) Device() DeviceInfo { return c.device }

func (c *Config) probeDevice() DeviceInfo {
	h3, model := c.H3(), c.Model()
	if h3 == "" || model == "" || !FileExists(h3) || !DirExists(model) {
		return DeviceInfo{}
	}
	f, err := os.CreateTemp("", "h3studio-device-*.json")
	if err != nil {
		return DeviceInfo{}
	}
	tmp := f.Name()
	defer os.Remove(tmp)
	if err := json.NewEncoder(f).Encode(map[string]any{"info": true, "model-dir": model}); err != nil {
		f.Close()
		return DeviceInfo{}
	}
	if err := f.Close(); err != nil {
		return DeviceInfo{}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, h3, "--config", tmp).Output()
	if err != nil {
		return DeviceInfo{}
	}
	text := string(out)
	fam := h3DeviceFamilyRE.FindStringSubmatch(text)
	if fam == nil {
		return DeviceInfo{}
	}
	family, convErr := strconv.Atoi(fam[1])
	if convErr != nil {
		return DeviceInfo{}
	}
	dev := DeviceInfo{Family: family, Known: true}
	if name := h3DeviceInfoRE.FindStringSubmatch(text); name != nil {
		dev.Name = strings.TrimSpace(name[1])
	}
	if m4 := h3DeviceMetal4RE.FindStringSubmatch(text); m4 != nil {
		dev.Metal4 = m4[1] == "yes"
	}
	return dev
}

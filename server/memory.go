package server

// Memory monitor: samples macOS memory state on a ticker and fans the
// samples out to SSE subscribers as "memory" events. The header widget
// shows available/total at a glance; the tooltip carries the full
// breakdown (free, inactive, active, wired, compressor, swap). The
// monitor is best effort — a failed sample keeps the previous one and
// emits nothing, so it can never interfere with a render.

import (
	"context"
	"fmt"
	"os/exec"
	"regexp"
	"runtime"
	"strconv"
	"sync"
	"time"
)

// MemoryStats is one sample of system memory. Every field is a byte
// count except Level and At. Available is the number that matters
// before a render: the memory the system can hand out without
// pressure (free + inactive).
type MemoryStats struct {
	Total      uint64 `json:"total"`
	Free       uint64 `json:"free"`
	Inactive   uint64 `json:"inactive"`
	Active     uint64 `json:"active"`
	Wired      uint64 `json:"wired"`
	Compressed uint64 `json:"compressed"` // pages the compressor occupies
	SwapTotal  uint64 `json:"swapTotal"`
	SwapUsed   uint64 `json:"swapUsed"`
	Available  uint64 `json:"available"` // free + inactive
	Level      string `json:"level"`     // "ok" | "tight" | "critical"
	At         int64  `json:"at"`        // unix seconds at sample time
}

// memoryLevel maps the available fraction of total to a pressure level.
// The thresholds are deliberately coarse — this is a glanceable widget,
// not a scheduler. Compressor pressure shows up in the fraction
// indirectly: compressed pages are neither free nor inactive.
func memoryLevel(total, available uint64) string {
	if total == 0 {
		return "ok"
	}
	frac := float64(available) / float64(total)
	switch {
	case frac >= 0.15:
		return "ok"
	case frac >= 0.05:
		return "tight"
	default:
		return "critical"
	}
}

var (
	memPageSizeRE   = regexp.MustCompile(`page size of (\d+) bytes`)
	memPagesRE      = regexp.MustCompile(`(?m)^Pages ([a-z][a-z -]*?):\s+(\d+)\.`)
	memSizeRE       = regexp.MustCompile(`hw\.memsize:\s+(\d+)`)
	memSwapTotalRE  = regexp.MustCompile(`total\s*=\s*([\d.]+)M`)
	memSwapUsedRE   = regexp.MustCompile(`used\s*=\s*([\d.]+)M`)
	memCorePageKeys = []string{"free", "inactive", "active", "wired down"}
)

// parseMemoryText turns the raw output of `vm_stat` and
// `sysctl hw.memsize vm.swapusage` into one sample. The page size and
// hw.memsize are required; the swap fields are optional (a machine with
// no swap configured simply reports zeros).
func parseMemoryText(vmStatText, sysctlText string) (MemoryStats, error) {
	var stats MemoryStats
	pageSize := uint64(0)
	if m := memPageSizeRE.FindStringSubmatch(vmStatText); m != nil {
		pageSize, _ = strconv.ParseUint(m[1], 10, 64)
	}
	if pageSize == 0 {
		return stats, fmt.Errorf("vm_stat: no page size")
	}
	pages := map[string]uint64{}
	for _, m := range memPagesRE.FindAllStringSubmatch(vmStatText, -1) {
		pages[m[1]], _ = strconv.ParseUint(m[2], 10, 64)
	}
	for _, k := range memCorePageKeys {
		if _, ok := pages[k]; !ok {
			return stats, fmt.Errorf("vm_stat: missing %q", k)
		}
	}
	m := memSizeRE.FindStringSubmatch(sysctlText)
	if m == nil {
		return stats, fmt.Errorf("sysctl: no hw.memsize")
	}
	total, err := strconv.ParseUint(m[1], 10, 64)
	if err != nil || total == 0 {
		return stats, fmt.Errorf("sysctl: bad hw.memsize %q", m[1])
	}
	stats.Total = total
	stats.Free = pages["free"] * pageSize
	stats.Inactive = pages["inactive"] * pageSize
	stats.Active = pages["active"] * pageSize
	stats.Wired = pages["wired down"] * pageSize
	// "occupied by compressor" is the physical footprint the compressor
	// holds; older macOS printed the logical "Pages compressed:" instead.
	if v, ok := pages["occupied by compressor"]; ok {
		stats.Compressed = v * pageSize
	} else {
		stats.Compressed = pages["compressed"] * pageSize
	}
	stats.Available = stats.Free + stats.Inactive
	if stats.Available > stats.Total {
		stats.Available = stats.Total
	}
	if m := memSwapTotalRE.FindStringSubmatch(sysctlText); m != nil {
		stats.SwapTotal = mebibytes(m[1])
	}
	if m := memSwapUsedRE.FindStringSubmatch(sysctlText); m != nil {
		stats.SwapUsed = mebibytes(m[1])
	}
	stats.Level = memoryLevel(stats.Total, stats.Available)
	stats.At = time.Now().Unix()
	return stats, nil
}

// mebibytes converts the "M" values sysctl's swapusage prints (macOS
// MiB, two decimal places) to bytes.
func mebibytes(s string) uint64 {
	f, err := strconv.ParseFloat(s, 64)
	if err != nil || f <= 0 {
		return 0
	}
	return uint64(f * (1 << 20))
}

// sampleMacOSMemory runs the two read-only system commands and parses
// them. Both are quick; the context bounds a wedged launch.
func sampleMacOSMemory() (MemoryStats, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	vmStat, err := exec.CommandContext(ctx, "vm_stat").Output()
	if err != nil {
		return MemoryStats{}, fmt.Errorf("vm_stat: %w", err)
	}
	sysctl, err := exec.CommandContext(ctx, "sysctl", "hw.memsize", "vm.swapusage").Output()
	if err != nil {
		return MemoryStats{}, fmt.Errorf("sysctl: %w", err)
	}
	return parseMemoryText(string(vmStat), string(sysctl))
}

// MemorySampler samples system memory on a ticker and emits "memory"
// events. Start is a no-op off darwin (the hello snapshot stays zero
// and the widget stays hidden); the parsers themselves are pure and
// tested on any platform.
type MemorySampler struct {
	broker *Broker
	run    func() (MemoryStats, error)

	mu   sync.Mutex
	last MemoryStats
}

const memorySampleInterval = 2 * time.Second

func NewMemorySampler(broker *Broker) *MemorySampler {
	return &MemorySampler{broker: broker, run: sampleMacOSMemory}
}

// Start launches the sampling loop (first sample immediately, then
// every memorySampleInterval).
func (s *MemorySampler) Start() {
	if runtime.GOOS != "darwin" {
		return
	}
	go func() {
		s.tick()
		t := time.NewTicker(memorySampleInterval)
		defer t.Stop()
		for range t.C {
			s.tick()
		}
	}()
}

func (s *MemorySampler) tick() {
	stats, err := s.run()
	if err != nil {
		return
	}
	s.mu.Lock()
	s.last = stats
	s.mu.Unlock()
	if s.broker != nil {
		s.broker.Emit("memory", stats)
	}
}

// Snapshot returns the most recent sample (zero-valued until the first
// successful one).
func (s *MemorySampler) Snapshot() MemoryStats {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.last
}

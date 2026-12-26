package server

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

// Fixtures are verbatim output from an M1 Max (64 GiB, 16 KiB pages).
const testVMStat = `Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                    92344.
Pages active:                                 974958.
Pages inactive:                              1124629.
Pages speculative:                             16681.
Pages throttled:                                   0.
Pages wired down:                            1870701.
Pages purgeable:                              10924.
"Translation faults":                      944903593.
Pages copy-on-write:                        49235646.
Pages zero filled:                          1075869950.
Pages reactivated:                           11908192.
Pages purged:                               175855491.
File-backed pages:                           1372951.
Anonymous pages:                             743317.
Pages stored in compressor:                   157205.
Pages occupied by compressor:                 58568.
Decompressions:                            623977637.
Compressions:                                692591816.
Pageins:                                   193648322.
Pageouts:                                   10815.
Swapins:                                   259561378.
Swapouts:                                   272887788.
`

const testSysctl = `hw.memsize: 68719476736
vm.swapusage: total = 2048.00M  used = 500.25M  free = 1547.75M  (encrypted)
`

func TestParseMemoryText(t *testing.T) {
	got, err := parseMemoryText(testVMStat, testSysctl)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	const ps = uint64(16384)
	checks := []struct {
		name string
		got  uint64
		want uint64
	}{
		{"total", got.Total, 68719476736},
		{"free", got.Free, 92344 * ps},
		{"inactive", got.Inactive, 1124629 * ps},
		{"active", got.Active, 974958 * ps},
		{"wired", got.Wired, 1870701 * ps},
		{"compressed", got.Compressed, 58568 * ps},
		{"available", got.Available, (92344 + 1124629) * ps},
		{"swapTotal", got.SwapTotal, uint64(2048.00 * (1 << 20))},
		{"swapUsed", got.SwapUsed, uint64(500.25 * (1 << 20))},
	}
	for _, c := range checks {
		if c.got != c.want {
			t.Errorf("%s = %d, want %d", c.name, c.got, c.want)
		}
	}
	// (92344 + 1124629) / 4194304 pages ≈ 29% available → ok.
	if got.Level != "ok" {
		t.Errorf("level = %q, want ok", got.Level)
	}
	if got.At <= 0 {
		t.Errorf("At = %d, want a unix timestamp", got.At)
	}
}

func TestParseMemoryTextLegacyCompressor(t *testing.T) {
	// Older macOS printed the logical "Pages compressed:" instead of
	// "Pages occupied by compressor:" — the fallback must pick it up.
	text := strings.Replace(testVMStat, "Pages occupied by compressor:                 58568.\n", "", 1)
	text = strings.Replace(text, "Pages stored in compressor:                   157205.\n",
		"Pages stored in compressor:                   157205.\nPages compressed:                            43210.\n", 1)
	got, err := parseMemoryText(text, testSysctl)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if want := uint64(43210 * 16384); got.Compressed != want {
		t.Errorf("compressed = %d, want %d (legacy fallback)", got.Compressed, want)
	}
}

func TestParseMemoryTextErrors(t *testing.T) {
	cases := []struct {
		name           string
		vmStat, sysctl string
	}{
		{"no page size", "Pages free: 1.\n", testSysctl},
		{"no memsize", testVMStat, "vm.swapusage: total = 0.00M"},
		{"missing core keys", "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 1.\n", testSysctl},
		{"empty", "", ""},
	}
	for _, c := range cases {
		if _, err := parseMemoryText(c.vmStat, c.sysctl); err == nil {
			t.Errorf("%s: expected an error", c.name)
		}
	}
}

func TestParseMemoryTextNoSwap(t *testing.T) {
	got, err := parseMemoryText(testVMStat, "hw.memsize: 68719476736\n")
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if got.SwapTotal != 0 || got.SwapUsed != 0 {
		t.Errorf("swap = %d/%d, want zeros when swapusage is absent", got.SwapTotal, got.SwapUsed)
	}
}

func TestMemoryLevel(t *testing.T) {
	cases := []struct {
		total, available uint64
		want             string
	}{
		{1000, 1000, "ok"},
		{1000, 150, "ok"}, // exactly 15% → ok
		{1000, 149, "tight"},
		{1000, 50, "tight"}, // exactly 5% → tight
		{1000, 49, "critical"},
		{1000, 0, "critical"},
		{0, 0, "ok"}, // unknown total must not scare
	}
	for _, c := range cases {
		if got := memoryLevel(c.total, c.available); got != c.want {
			t.Errorf("memoryLevel(%d, %d) = %q, want %q", c.total, c.available, got, c.want)
		}
	}
}

func TestMebibytes(t *testing.T) {
	cases := []struct {
		in   string
		want uint64
	}{
		{"2048.00", 2048 * (1 << 20)},
		{"500.25", 524550144},
		{"0.00", 0},
		{"", 0},
		{"garbage", 0},
		{"-5", 0},
	}
	for _, c := range cases {
		if got := mebibytes(c.in); got != c.want {
			t.Errorf("mebibytes(%q) = %d, want %d", c.in, got, c.want)
		}
	}
}

func TestMemorySamplerEmit(t *testing.T) {
	broker := NewBroker()
	ch := broker.Subscribe()
	defer broker.Unsubscribe(ch)

	want := MemoryStats{Total: 68719476736, Available: 20 << 30, Level: "ok", At: 1}
	s := &MemorySampler{broker: broker, run: func() (MemoryStats, error) { return want, nil }}
	s.tick()

	if got := s.Snapshot(); got != want {
		t.Errorf("snapshot = %+v, want %+v", got, want)
	}
	select {
	case msg := <-ch:
		var env struct {
			Kind    string      `json:"kind"`
			Payload MemoryStats `json:"payload"`
		}
		if err := json.Unmarshal(msg, &env); err != nil {
			t.Fatalf("unmarshal event: %v", err)
		}
		if env.Kind != "memory" {
			t.Errorf("kind = %q, want memory", env.Kind)
		}
		if env.Payload != want {
			t.Errorf("event payload = %+v, want %+v", env.Payload, want)
		}
	default:
		t.Error("no memory event on the broker")
	}
}

func TestMemorySamplerKeepsLastOnError(t *testing.T) {
	broker := NewBroker()
	ch := broker.Subscribe()
	defer broker.Unsubscribe(ch)

	good := MemoryStats{Total: 100, Available: 50, Level: "ok", At: 1}
	fail := false
	s := &MemorySampler{broker: broker, run: func() (MemoryStats, error) {
		if fail {
			return MemoryStats{}, errors.New("sample failed")
		}
		return good, nil
	}}
	s.tick()
	fail = true
	s.tick() // must not clobber the last good sample

	if got := s.Snapshot(); got != good {
		t.Errorf("snapshot after error = %+v, want the last good sample %+v", got, good)
	}
	// Exactly one event was emitted (the good one).
	select {
	case msg := <-ch:
		if !strings.Contains(string(msg), `"kind":"memory"`) {
			t.Errorf("unexpected event: %s", msg)
		}
	default:
		t.Error("no memory event on the broker")
	}
	if n := len(ch); n != 0 {
		t.Errorf("unexpected extra events: %d", n)
	}
}

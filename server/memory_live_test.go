package server

// Live verification of the real sampleMacOSMemory path (vm_stat +
// sysctl exec → parse) against the host the tests run on. Skipped off
// darwin (CI runs on ubuntu, which has neither command). Catches output
// format drift on macOS updates; never fails on a healthy Mac.

import (
	"runtime"
	"testing"
	"time"
)

func TestLiveSample(t *testing.T) {
	if runtime.GOOS != "darwin" {
		t.Skip("vm_stat/sysctl are macOS-only")
	}
	start := time.Now()
	stats, err := sampleMacOSMemory()
	if err != nil {
		t.Fatalf("sampleMacOSMemory: %v", err)
	}
	t.Logf("sampled in %v", time.Since(start))
	t.Logf("total      %d bytes (%.1f GiB)", stats.Total, float64(stats.Total)/(1<<30))
	t.Logf("free       %.2f GiB", float64(stats.Free)/(1<<30))
	t.Logf("inactive   %.2f GiB", float64(stats.Inactive)/(1<<30))
	t.Logf("active     %.2f GiB", float64(stats.Active)/(1<<30))
	t.Logf("wired      %.2f GiB", float64(stats.Wired)/(1<<30))
	t.Logf("compressed %.2f GiB", float64(stats.Compressed)/(1<<30))
	t.Logf("available  %.2f GiB (%s)", float64(stats.Available)/(1<<30), stats.Level)
	t.Logf("swap       %.2f/%.2f GiB", float64(stats.SwapUsed)/(1<<30), float64(stats.SwapTotal)/(1<<30))
	if stats.Total == 0 || stats.Available == 0 || stats.Level == "" {
		t.Fatalf("implausible sample: %+v", stats)
	}
}

// Command ojas-worker hosts ojas-gusset-engine inside an isolated gusset/ipc
// worker subprocess. Launch it via ipc.Supervisor / ojas.EnableIsolatedWorkers.
package main

import (
	"fmt"
	"os"
	"strconv"
	"time"

	ojas "github.com/bharathvbcr/ojas/go"
)

func main() {
	opts := ojas.WorkerOptions{
		ModelRoot: os.Getenv(ojas.EnvModelRoot),
	}
	if s := os.Getenv("OJAS_WORKER_POOL_SIZE"); s != "" {
		if n, err := strconv.Atoi(s); err == nil && n > 0 {
			opts.PoolSize = n
		}
	}
	if s := os.Getenv("OJAS_WORKER_BUFFER_BUDGET"); s != "" {
		if n, err := strconv.ParseInt(s, 10, 64); err == nil {
			opts.BufferBudget = n
		}
	}
	if s := os.Getenv("OJAS_WORKER_TELEMETRY_MS"); s != "" {
		if ms, err := strconv.Atoi(s); err == nil && ms > 0 {
			opts.TelemetryInterval = time.Duration(ms) * time.Millisecond
		}
	}
	if err := ojas.ServeWorker(opts); err != nil {
		fmt.Fprintln(os.Stderr, "ojas-worker:", err)
		os.Exit(1)
	}
}

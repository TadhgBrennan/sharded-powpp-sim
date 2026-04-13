package main

import (
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
)

const RefHashRate = 1_000_000.0

type FunnelLevel struct {
	Slots      int `json:"slots"`
	Difficulty int `json:"difficulty"`
}

type RunConfig struct {
	Label       string        `json:"label"`
	TotalMiners int           `json:"total_miners"`
	NumShards   int           `json:"num_shards"`
	TxPerBlock  int           `json:"tx_per_block"`
	NumRuns     int           `json:"num_runs"`
	Funnel      []FunnelLevel `json:"funnel"`
	MetaFunnel  []FunnelLevel `json:"meta_funnel"`
}

func buildFunnel(minerCount int) []FunnelLevel {
	cp1 := minerCount / 2
	cp2 := cp1 / 2
	cp3 := max(cp2/2, 2)
	if cp3 > cp2 {
		cp3 = cp2
	}
	if cp1 < 2 {
		cp1 = 2
	}
	if cp2 < 2 {
		cp2 = 2
	}
	if cp3 < 2 {
		cp3 = 2
	}
	if cp3 > cp2 {
		cp3 = cp2
	}
	if cp2 > cp1 {
		cp2 = cp1
	}
	return []FunnelLevel{
		{Slots: cp1, Difficulty: 1},
		{Slots: cp2, Difficulty: 2},
		{Slots: cp3, Difficulty: 3},
		{Slots: 1, Difficulty: 4},
	}
}

func buildMetaFunnel(numShards int) []FunnelLevel {
	if numShards <= 1 {
		return nil
	}
	cp1 := (numShards + 1) / 2
	cp2 := max((numShards+3)/4, 1)
	return []FunnelLevel{
		{Slots: cp1, Difficulty: 1},
		{Slots: cp2, Difficulty: 1},
		{Slots: 1, Difficulty: 2},
	}
}

func MakeConfig(totalMiners, numShards, txPerBlock, numRuns int) RunConfig {
	minersPerShard := totalMiners / numShards
	label := fmt.Sprintf("%dm_%ds", totalMiners, numShards)
	return RunConfig{
		Label:       label,
		TotalMiners: totalMiners,
		NumShards:   numShards,
		TxPerBlock:  txPerBlock,
		NumRuns:     numRuns,
		Funnel:      buildFunnel(minersPerShard),
		MetaFunnel:  buildMetaFunnel(numShards),
	}
}

func hashesToMs(hashes uint64) float64 { return float64(hashes) / RefHashRate * 1000.0 }

func solvePuzzle(difficulty int) uint64 {
	prefix := make([]byte, 16)
	rand.Read(prefix)
	buf := make([]byte, 24)
	copy(buf[:16], prefix)
	var nonce uint64
	for {
		binary.LittleEndian.PutUint64(buf[16:], nonce)
		h := sha256.Sum256(buf)
		match := true
		for i := 0; i < difficulty; i++ {
			byteIdx := i / 2
			var nibble byte
			if i%2 == 0 {
				nibble = h[byteIdx] >> 4
			} else {
				nibble = h[byteIdx] & 0x0F
			}
			if nibble != 0 {
				match = false
				break
			}
		}
		if match {
			return nonce + 1
		}
		nonce++
	}
}

type minerSolution struct {
	MinerID int
	Hashes  uint64
}

type FunnelResult struct {
	TotalHashes uint64  `json:"total_hashes"`
	LatencyMs   float64 `json:"latency_ms"`
	WinnerID    int     `json:"winner_id"`
	CPHashes    [4]uint64
}

func runFunnel(minerCount int, funnel []FunnelLevel) FunnelResult {
	activeMiners := make([]int, minerCount)
	for i := range activeMiners {
		activeMiners[i] = i
	}

	var totalHashes uint64
	var totalLatencyMs float64
	var cpHashes [4]uint64

	for lvlIdx, level := range funnel {
		solutions := make([]minerSolution, len(activeMiners))
		for i, mid := range activeMiners {
			solutions[i] = minerSolution{MinerID: mid, Hashes: solvePuzzle(level.Difficulty)}
		}
		sort.Slice(solutions, func(i, j int) bool { return solutions[i].Hashes < solutions[j].Hashes })

		var levelHashes uint64
		for _, s := range solutions {
			levelHashes += s.Hashes
		}
		totalHashes += levelHashes
		if lvlIdx < 4 {
			cpHashes[lvlIdx] = levelHashes
		}

		cutoffIdx := level.Slots - 1
		if cutoffIdx >= len(solutions) {
			cutoffIdx = len(solutions) - 1
		}
		totalLatencyMs += hashesToMs(solutions[cutoffIdx].Hashes)

		nextActive := make([]int, 0, level.Slots)
		for i := 0; i < level.Slots && i < len(solutions); i++ {
			nextActive = append(nextActive, solutions[i].MinerID)
		}
		activeMiners = nextActive
	}

	winner := -1
	if len(activeMiners) > 0 {
		winner = activeMiners[0]
	}
	return FunnelResult{TotalHashes: totalHashes, LatencyMs: totalLatencyMs, WinnerID: winner, CPHashes: cpHashes}
}

func mineControllerBlock() (uint64, float64) {
	h := solvePuzzle(3)
	return h, hashesToMs(h)
}

type CycleResult struct {
	Label            string    `json:"label"`
	RunID            int       `json:"run_id"`
	NumShards        int       `json:"num_shards"`
	TotalMiners      int       `json:"total_miners"`
	CycleLatencyMs   float64   `json:"cycle_latency_ms"`
	TotalHashes      uint64    `json:"total_hashes"`
	BlocksProduced   int       `json:"blocks_produced"`
	TxConfirmed      int       `json:"tx_confirmed"`
	HashesCP1        uint64    `json:"hashes_cp1"`
	HashesCP2        uint64    `json:"hashes_cp2"`
	HashesCP3        uint64    `json:"hashes_cp3"`
	HashesFinal      uint64    `json:"hashes_final"`
	ShardLatenciesMs []float64 `json:"shard_latencies_ms,omitempty"`
	ShardMinMs       float64   `json:"shard_min_ms,omitempty"`
	ShardMaxMs       float64   `json:"shard_max_ms,omitempty"`
	ShardMeanMs      float64   `json:"shard_mean_ms,omitempty"`
	Phase1LatencyMs  float64   `json:"phase1_latency_ms,omitempty"`
	Phase2LatencyMs  float64   `json:"phase2_latency_ms,omitempty"`
	Phase2Hashes     uint64    `json:"phase2_hashes,omitempty"`
	ControllerHashes uint64    `json:"controller_hashes,omitempty"`
	ControllerMs     float64   `json:"controller_ms,omitempty"`
}

func runCycle(cfg RunConfig, runID int) CycleResult {
	if cfg.NumShards == 1 {
		return runV1Cycle(cfg, runID)
	}
	return runV2Cycle(cfg, runID)
}

func runV1Cycle(cfg RunConfig, runID int) CycleResult {
	fr := runFunnel(cfg.TotalMiners, cfg.Funnel)
	return CycleResult{
		Label: cfg.Label, RunID: runID, NumShards: 1, TotalMiners: cfg.TotalMiners,
		CycleLatencyMs: fr.LatencyMs, TotalHashes: fr.TotalHashes,
		BlocksProduced: 1, TxConfirmed: cfg.TxPerBlock,
		HashesCP1: fr.CPHashes[0], HashesCP2: fr.CPHashes[1],
		HashesCP3: fr.CPHashes[2], HashesFinal: fr.CPHashes[3],
	}
}

func runV2Cycle(cfg RunConfig, runID int) CycleResult {
	minersPerShard := cfg.TotalMiners / cfg.NumShards
	shardResults := make([]FunnelResult, cfg.NumShards)
	for s := 0; s < cfg.NumShards; s++ {
		shardResults[s] = runFunnel(minersPerShard, cfg.Funnel)
	}

	shardLats := make([]float64, cfg.NumShards)
	var totalHashes uint64
	var h1, h2, h3, hf uint64
	p1Lat, shardMin, shardSum := 0.0, math.MaxFloat64, 0.0

	for i, sr := range shardResults {
		shardLats[i] = sr.LatencyMs
		totalHashes += sr.TotalHashes
		shardSum += sr.LatencyMs
		if sr.LatencyMs > p1Lat {
			p1Lat = sr.LatencyMs
		}
		if sr.LatencyMs < shardMin {
			shardMin = sr.LatencyMs
		}
		h1 += sr.CPHashes[0]
		h2 += sr.CPHashes[1]
		h3 += sr.CPHashes[2]
		hf += sr.CPHashes[3]
	}

	var p2Hashes uint64
	var p2Ms float64
	if len(cfg.MetaFunnel) > 0 {
		mr := runFunnel(cfg.NumShards, cfg.MetaFunnel)
		p2Hashes = mr.TotalHashes
		p2Ms = mr.LatencyMs
	}
	ctrlH, ctrlMs := mineControllerBlock()
	p2Hashes += ctrlH
	p2Ms += ctrlMs
	totalHashes += p2Hashes

	return CycleResult{
		Label: cfg.Label, RunID: runID, NumShards: cfg.NumShards, TotalMiners: cfg.TotalMiners,
		CycleLatencyMs: p1Lat + p2Ms, TotalHashes: totalHashes,
		BlocksProduced: cfg.NumShards, TxConfirmed: cfg.NumShards * cfg.TxPerBlock,
		HashesCP1: h1, HashesCP2: h2, HashesCP3: h3, HashesFinal: hf,
		ShardLatenciesMs: shardLats, ShardMinMs: shardMin, ShardMaxMs: p1Lat,
		ShardMeanMs:     shardSum / float64(cfg.NumShards),
		Phase1LatencyMs: p1Lat, Phase2LatencyMs: p2Ms,
		Phase2Hashes: p2Hashes, ControllerHashes: ctrlH, ControllerMs: ctrlMs,
	}
}

func meanf(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	s := 0.0
	for _, x := range xs {
		s += x
	}
	return s / float64(len(xs))
}
func stddev(xs []float64) float64 {
	if len(xs) < 2 {
		return 0
	}
	m := meanf(xs)
	ss := 0.0
	for _, x := range xs {
		d := x - m
		ss += d * d
	}
	return math.Sqrt(ss / float64(len(xs)-1))
}

func main() {
	outDir := "../results"
	if len(os.Args) > 1 {
		outDir = os.Args[1]
	}
	os.MkdirAll(outDir, 0755)

	txPerBlock := 500
	numRuns := 50

	minerCounts := []int{100, 200, 300, 500, 750, 1000}
	shardCounts := []int{1, 2, 3, 5, 10, 15, 20}

	type experiment struct {
		totalMiners int
		numShards   int
	}
	var experiments []experiment
	for _, miners := range minerCounts {
		for _, shards := range shardCounts {
			adjusted := miners - (miners % shards)
			if adjusted < shards*2 {
				continue
			}
			experiments = append(experiments, experiment{adjusted, shards})
		}
	}

	allResults := make([]CycleResult, 0)

	fmt.Println("================================================================")
	fmt.Println("  SHARDED PoW++ SIMULATION — 2D GRID")
	fmt.Println("================================================================")
	fmt.Printf("  Runs per config:    %d\n", numRuns)
	fmt.Printf("  Tx per block:       %d\n", txPerBlock)
	fmt.Printf("  Miner counts:       %v\n", minerCounts)
	fmt.Printf("  Shard counts:       %v\n", shardCounts)
	fmt.Printf("  Configurations:     %d\n", len(experiments))
	fmt.Printf("  Latency model:      hash-based @ %.0f H/s\n", RefHashRate)
	fmt.Println("================================================================")

	for expIdx, exp := range experiments {
		cfg := MakeConfig(exp.totalMiners, exp.numShards, txPerBlock, numRuns)
		mps := exp.totalMiners / exp.numShards

		fmt.Printf("── %d/%d: %s (%d miners, %d shards, %d/shard) ──\n",
			expIdx+1, len(experiments), cfg.Label, exp.totalMiners, exp.numShards, mps)
		fmt.Printf("   Funnel: %d", mps)
		for _, lv := range cfg.Funnel {
			fmt.Printf("→%d(d%d)", lv.Slots, lv.Difficulty)
		}
		if exp.numShards > 1 {
			fmt.Printf("  Meta: %d", exp.numShards)
			for _, lv := range cfg.MetaFunnel {
				fmt.Printf("→%d(d%d)", lv.Slots, lv.Difficulty)
			}
			fmt.Printf("→ctrl(d3)")
		}
		fmt.Println()

		for i := 0; i < numRuns; i++ {
			r := runCycle(cfg, i)
			allResults = append(allResults, r)
			if (i+1)%10 == 0 || i == 0 {
				fmt.Printf("  run %2d/%d: lat=%8.2fms hashes=%10d hpt=%.0f\n",
					i+1, numRuns, r.CycleLatencyMs, r.TotalHashes,
					float64(r.TotalHashes)/float64(r.TxConfirmed))
			}
		}
		fmt.Println()
	}

	outPath := outDir + "/results.json"
	f, _ := os.Create(outPath)
	defer f.Close()
	enc := json.NewEncoder(f)
	enc.SetIndent("", "  ")
	enc.Encode(allResults)
	fmt.Printf("Results saved to %s\n", outPath)

	fmt.Println("\n================================================================")
	fmt.Println("  SUMMARY")
	fmt.Println("================================================================")

	grouped := make(map[string][]CycleResult)
	for _, r := range allResults {
		grouped[r.Label] = append(grouped[r.Label], r)
	}

	fmt.Printf("\n  %-12s %8s %8s %10s %10s %8s\n",
		"Config", "Lat(ms)", "±", "TPS", "Hashes/tx", "Phase2%")
	fmt.Println("  " + fmt.Sprintf("%s", "------------------------------------------------------------------------"))

	for _, exp := range experiments {
		cfg := MakeConfig(exp.totalMiners, exp.numShards, txPerBlock, numRuns)
		runs := grouped[cfg.Label]
		if len(runs) == 0 {
			continue
		}

		var lats, tps, hpt, p2pct []float64
		for _, r := range runs {
			lats = append(lats, r.CycleLatencyMs)
			if r.CycleLatencyMs > 0 {
				tps = append(tps, float64(r.TxConfirmed)/(r.CycleLatencyMs/1000.0))
				hpt = append(hpt, float64(r.TotalHashes)/float64(r.TxConfirmed))
			}
			if r.NumShards > 1 && r.CycleLatencyMs > 0 {
				p2pct = append(p2pct, r.Phase2LatencyMs/r.CycleLatencyMs*100)
			}
		}

		p2str := "  -"
		if len(p2pct) > 0 {
			p2str = fmt.Sprintf("%5.1f%%", meanf(p2pct))
		}
		fmt.Printf("  %-12s %8.1f %8.1f %10.0f %10.0f %8s\n",
			cfg.Label, meanf(lats), stddev(lats), meanf(tps), meanf(hpt), p2str)
	}

	fmt.Println("\n================================================================")
}

package batchgens_test

import (
	"testing"

	"github.com/sahandsafizadeh/qeep/model/batchgens"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestSimple(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("NewSimple(5 records, BatchSize=1, no shuffle) | iterating all 5 batches | returns Count=5 and each record individually in order", func(t *testing.T) {
			ix := [][]float64{
				{0, 1},
				{1, 2},
				{2, 3},
				{3, 4},
				{4, 5},
			}
			iy := [][]float64{
				{1, 0},
				{0, 1},
				{1, 0},
				{0, 1},
				{1, 0},
			}
			hs := []struct{ x, y [][]float64 }{
				{x: [][]float64{{0, 1}}, y: [][]float64{{1, 0}}},
				{x: [][]float64{{1, 2}}, y: [][]float64{{0, 1}}},
				{x: [][]float64{{2, 3}}, y: [][]float64{{1, 0}}},
				{x: [][]float64{{3, 4}}, y: [][]float64{{0, 1}}},
				{x: [][]float64{{4, 5}}, y: [][]float64{{1, 0}}},
			}

			c, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 1,
				Shuffle:   false,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			if cnt := c.Count(); cnt != len(hs) {
				t.Fatalf("expected batch generator's count value to be (%d): got (%d)", len(hs), cnt)
			}
			if !c.HasNext() {
				t.Fatal("expected batch generator to have next batch")
			}
			for _, h := range hs {
				assertNextBatch(t, c, h.x, h.y, dev)
			}
			if c.HasNext() {
				t.Fatal("expected batch generator not to have next batch")
			}
		})

		t.Run("NewSimple(5 records, BatchSize=2, no shuffle) | iterating all 3 batches | returns Count=3, pairs of records and remainder of 1", func(t *testing.T) {
			ix := [][]float64{
				{0, 1},
				{1, 2},
				{2, 3},
				{3, 4},
				{4, 5},
			}
			iy := [][]float64{
				{1, 0},
				{0, 1},
				{1, 0},
				{0, 1},
				{1, 0},
			}
			hs := []struct{ x, y [][]float64 }{
				{x: [][]float64{{0, 1}, {1, 2}}, y: [][]float64{{1, 0}, {0, 1}}},
				{x: [][]float64{{2, 3}, {3, 4}}, y: [][]float64{{1, 0}, {0, 1}}},
				{x: [][]float64{{4, 5}}, y: [][]float64{{1, 0}}},
			}

			c, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 2,
				Shuffle:   false,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			if cnt := c.Count(); cnt != len(hs) {
				t.Fatalf("expected batch generator's count value to be (%d): got (%d)", len(hs), cnt)
			}
			if !c.HasNext() {
				t.Fatal("expected batch generator to have next batch")
			}
			for _, h := range hs {
				assertNextBatch(t, c, h.x, h.y, dev)
			}
			if c.HasNext() {
				t.Fatal("expected batch generator not to have next batch")
			}
		})

		t.Run("NewSimple(5 records, BatchSize=3, no shuffle) | iterating all 2 batches | returns Count=2, first batch of 3 and remainder of 2", func(t *testing.T) {
			ix := [][]float64{
				{0, 1},
				{1, 2},
				{2, 3},
				{3, 4},
				{4, 5},
			}
			iy := [][]float64{
				{1, 0},
				{0, 1},
				{1, 0},
				{0, 1},
				{1, 0},
			}
			hs := []struct{ x, y [][]float64 }{
				{x: [][]float64{{0, 1}, {1, 2}, {2, 3}}, y: [][]float64{{1, 0}, {0, 1}, {1, 0}}},
				{x: [][]float64{{3, 4}, {4, 5}}, y: [][]float64{{0, 1}, {1, 0}}},
			}

			c, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 3,
				Shuffle:   false,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			if cnt := c.Count(); cnt != len(hs) {
				t.Fatalf("expected batch generator's count value to be (%d): got (%d)", len(hs), cnt)
			}
			if !c.HasNext() {
				t.Fatal("expected batch generator to have next batch")
			}
			for _, h := range hs {
				assertNextBatch(t, c, h.x, h.y, dev)
			}
			if c.HasNext() {
				t.Fatal("expected batch generator not to have next batch")
			}
		})

		t.Run("NewSimple(5 records, BatchSize=4, no shuffle) | iterating all 2 batches | returns Count=2, first batch of 4 and remainder of 1", func(t *testing.T) {
			ix := [][]float64{
				{0, 1},
				{1, 2},
				{2, 3},
				{3, 4},
				{4, 5},
			}
			iy := [][]float64{
				{1, 0},
				{0, 1},
				{1, 0},
				{0, 1},
				{1, 0},
			}
			hs := []struct{ x, y [][]float64 }{
				{x: [][]float64{{0, 1}, {1, 2}, {2, 3}, {3, 4}}, y: [][]float64{{1, 0}, {0, 1}, {1, 0}, {0, 1}}},
				{x: [][]float64{{4, 5}}, y: [][]float64{{1, 0}}},
			}

			c, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 4,
				Shuffle:   false,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			if cnt := c.Count(); cnt != len(hs) {
				t.Fatalf("expected batch generator's count value to be (%d): got (%d)", len(hs), cnt)
			}
			if !c.HasNext() {
				t.Fatal("expected batch generator to have next batch")
			}
			for _, h := range hs {
				assertNextBatch(t, c, h.x, h.y, dev)
			}
			if c.HasNext() {
				t.Fatal("expected batch generator not to have next batch")
			}
		})

		t.Run("NewSimple(5 records, BatchSize=5, no shuffle) | iterating 1 batch | returns Count=1 and all 5 records in single batch", func(t *testing.T) {
			ix := [][]float64{
				{0, 1},
				{1, 2},
				{2, 3},
				{3, 4},
				{4, 5},
			}
			iy := [][]float64{
				{1, 0},
				{0, 1},
				{1, 0},
				{0, 1},
				{1, 0},
			}
			hs := []struct{ x, y [][]float64 }{
				{x: [][]float64{{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}}, y: [][]float64{{1, 0}, {0, 1}, {1, 0}, {0, 1}, {1, 0}}},
			}

			c, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 5,
				Shuffle:   false,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			if cnt := c.Count(); cnt != len(hs) {
				t.Fatalf("expected batch generator's count value to be (%d): got (%d)", len(hs), cnt)
			}
			if !c.HasNext() {
				t.Fatal("expected batch generator to have next batch")
			}
			for _, h := range hs {
				assertNextBatch(t, c, h.x, h.y, dev)
			}
			if c.HasNext() {
				t.Fatal("expected batch generator not to have next batch")
			}
		})

		t.Run("NewSimple(5 records, BatchSize=6 exceeds data size, no shuffle) | iterating 1 batch | returns Count=1 and all 5 records in single batch", func(t *testing.T) {
			ix := [][]float64{
				{0, 1},
				{1, 2},
				{2, 3},
				{3, 4},
				{4, 5},
			}
			iy := [][]float64{
				{1, 0},
				{0, 1},
				{1, 0},
				{0, 1},
				{1, 0},
			}
			hs := []struct{ x, y [][]float64 }{
				{x: [][]float64{{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}}, y: [][]float64{{1, 0}, {0, 1}, {1, 0}, {0, 1}, {1, 0}}},
			}

			c, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 6,
				Shuffle:   false,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			if cnt := c.Count(); cnt != len(hs) {
				t.Fatalf("expected batch generator's count value to be (%d): got (%d)", len(hs), cnt)
			}
			if !c.HasNext() {
				t.Fatal("expected batch generator to have next batch")
			}
			for _, h := range hs {
				assertNextBatch(t, c, h.x, h.y, dev)
			}
			if c.HasNext() {
				t.Fatal("expected batch generator not to have next batch")
			}
		})

		t.Run("NewSimple(5 records, BatchSize=5, shuffle=true) | NextBatch then Reset then NextBatch | returns HasNext=true and next batch after Reset", func(t *testing.T) {
			ix := [][]float64{
				{0, 1},
				{1, 2},
				{2, 3},
				{3, 4},
				{4, 5},
			}
			iy := [][]float64{
				{1, 0},
				{0, 1},
				{1, 0},
				{0, 1},
				{1, 0},
			}

			c, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 5,
				Shuffle:   true,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			if _, _, err = c.NextBatch(); err != nil {
				t.Fatal(err)
			}
			if c.HasNext() {
				t.Fatal("expected batch generator not to have next batch")
			}

			c.Reset()

			if !c.HasNext() {
				t.Fatal("expected batch generator to have next batch")
			}
			if _, _, err = c.NextBatch(); err != nil {
				t.Fatal(err)
			}
		})

		t.Run("NewSimple(5 records, BatchSize=5, default Device) | iterating 1 batch | returns all 5 records in single batch on CPU", func(t *testing.T) {
			ix := [][]float64{
				{0, 1},
				{1, 2},
				{2, 3},
				{3, 4},
				{4, 5},
			}
			iy := [][]float64{
				{1, 0},
				{0, 1},
				{1, 0},
				{0, 1},
				{1, 0},
			}
			hs := []struct{ x, y [][]float64 }{
				{x: [][]float64{{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}}, y: [][]float64{{1, 0}, {0, 1}, {1, 0}, {0, 1}, {1, 0}}},
			}

			c, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 5,
				Shuffle:   false,
			})
			if err != nil {
				t.Fatal(err)
			}

			for _, h := range hs {
				assertNextBatch(t, c, h.x, h.y, tensor.CPU)
			}
		})

		// ============================== side effects ==============================

		t.Run("NewSimple(5 records, conf{BatchSize=2}) | conf.BatchSize=5 then iterating all 3 batches | returns same batches as before config change", func(t *testing.T) {
			ix := [][]float64{
				{0, 1},
				{1, 2},
				{2, 3},
				{3, 4},
				{4, 5},
			}
			iy := [][]float64{
				{1, 0},
				{0, 1},
				{1, 0},
				{0, 1},
				{1, 0},
			}
			hs := []struct{ x, y [][]float64 }{
				{x: [][]float64{{0, 1}, {1, 2}}, y: [][]float64{{1, 0}, {0, 1}}},
				{x: [][]float64{{2, 3}, {3, 4}}, y: [][]float64{{1, 0}, {0, 1}}},
				{x: [][]float64{{4, 5}}, y: [][]float64{{1, 0}}},
			}

			conf := &batchgens.SimpleConfig{
				BatchSize: 2,
				Shuffle:   false,
				Device:    dev,
			}

			c, err := batchgens.NewSimple(ix, iy, conf)
			if err != nil {
				t.Fatal(err)
			}

			conf.BatchSize = 5

			if cnt := c.Count(); cnt != len(hs) {
				t.Fatalf("expected batch generator's count value to be (%d): got (%d)", len(hs), cnt)
			}
			if !c.HasNext() {
				t.Fatal("expected batch generator to have next batch")
			}
			for _, h := range hs {
				assertNextBatch(t, c, h.x, h.y, dev)
			}
			if c.HasNext() {
				t.Fatal("expected batch generator not to have next batch")
			}
		})

		t.Run("NewSimple(5 records, conf{Shuffle=false}) | conf.Shuffle=true then Reset and iterating all 5 batches | returns records in original order", func(t *testing.T) {
			ix := [][]float64{
				{0, 1},
				{1, 2},
				{2, 3},
				{3, 4},
				{4, 5},
			}
			iy := [][]float64{
				{1, 0},
				{0, 1},
				{1, 0},
				{0, 1},
				{1, 0},
			}
			hs := []struct{ x, y [][]float64 }{
				{x: [][]float64{{0, 1}}, y: [][]float64{{1, 0}}},
				{x: [][]float64{{1, 2}}, y: [][]float64{{0, 1}}},
				{x: [][]float64{{2, 3}}, y: [][]float64{{1, 0}}},
				{x: [][]float64{{3, 4}}, y: [][]float64{{0, 1}}},
				{x: [][]float64{{4, 5}}, y: [][]float64{{1, 0}}},
			}

			conf := &batchgens.SimpleConfig{
				BatchSize: 1,
				Shuffle:   false,
				Device:    dev,
			}

			c, err := batchgens.NewSimple(ix, iy, conf)
			if err != nil {
				t.Fatal(err)
			}

			conf.Shuffle = true
			c.Reset()

			if cnt := c.Count(); cnt != len(hs) {
				t.Fatalf("expected batch generator's count value to be (%d): got (%d)", len(hs), cnt)
			}
			if !c.HasNext() {
				t.Fatal("expected batch generator to have next batch")
			}
			for _, h := range hs {
				assertNextBatch(t, c, h.x, h.y, dev)
			}
			if c.HasNext() {
				t.Fatal("expected batch generator not to have next batch")
			}
		})

		t.Run("NewSimple(5 records, BatchSize=1) | first, middle and last records of x changed then iterating all 5 batches | returns original records", func(t *testing.T) {
			ix := [][]float64{
				{0, 1},
				{1, 2},
				{2, 3},
				{3, 4},
				{4, 5},
			}
			iy := [][]float64{
				{1, 0},
				{0, 1},
				{1, 0},
				{0, 1},
				{1, 0},
			}
			hs := []struct{ x, y [][]float64 }{
				{x: [][]float64{{0, 1}}, y: [][]float64{{1, 0}}},
				{x: [][]float64{{1, 2}}, y: [][]float64{{0, 1}}},
				{x: [][]float64{{2, 3}}, y: [][]float64{{1, 0}}},
				{x: [][]float64{{3, 4}}, y: [][]float64{{0, 1}}},
				{x: [][]float64{{4, 5}}, y: [][]float64{{1, 0}}},
			}

			conf := &batchgens.SimpleConfig{
				BatchSize: 1,
				Shuffle:   false,
				Device:    dev,
			}

			c, err := batchgens.NewSimple(ix, iy, conf)
			if err != nil {
				t.Fatal(err)
			}

			ix[0][0] = 0.1
			ix[2][0] = 2.1
			ix[4][1] = 5.1

			if cnt := c.Count(); cnt != len(hs) {
				t.Fatalf("expected batch generator's count value to be (%d): got (%d)", len(hs), cnt)
			}
			if !c.HasNext() {
				t.Fatal("expected batch generator to have next batch")
			}
			for _, h := range hs {
				assertNextBatch(t, c, h.x, h.y, dev)
			}
			if c.HasNext() {
				t.Fatal("expected batch generator not to have next batch")
			}
		})

		t.Run("NewSimple(5 records, BatchSize=1) | first, middle and last records of y changed then iterating all 5 batches | returns original records", func(t *testing.T) {
			ix := [][]float64{
				{0, 1},
				{1, 2},
				{2, 3},
				{3, 4},
				{4, 5},
			}
			iy := [][]float64{
				{1, 0},
				{0, 1},
				{1, 0},
				{0, 1},
				{1, 0},
			}
			hs := []struct{ x, y [][]float64 }{
				{x: [][]float64{{0, 1}}, y: [][]float64{{1, 0}}},
				{x: [][]float64{{1, 2}}, y: [][]float64{{0, 1}}},
				{x: [][]float64{{2, 3}}, y: [][]float64{{1, 0}}},
				{x: [][]float64{{3, 4}}, y: [][]float64{{0, 1}}},
				{x: [][]float64{{4, 5}}, y: [][]float64{{1, 0}}},
			}

			conf := &batchgens.SimpleConfig{
				BatchSize: 1,
				Shuffle:   false,
				Device:    dev,
			}

			c, err := batchgens.NewSimple(ix, iy, conf)
			if err != nil {
				t.Fatal(err)
			}

			iy[0][0] = 0.9
			iy[2][0] = 0.9
			iy[4][0] = 0.9

			if cnt := c.Count(); cnt != len(hs) {
				t.Fatalf("expected batch generator's count value to be (%d): got (%d)", len(hs), cnt)
			}
			if !c.HasNext() {
				t.Fatal("expected batch generator to have next batch")
			}
			for _, h := range hs {
				assertNextBatch(t, c, h.x, h.y, dev)
			}
			if c.HasNext() {
				t.Fatal("expected batch generator not to have next batch")
			}
		})

		// ============================== extra functionalities ==============================

		t.Run("NewSimple(2^20 records, BatchSize=2^16, no shuffle) | iterating all 16 batches | returns each of 16 batches in order", func(t *testing.T) {
			const (
				n = 1 << 20
				b = 1 << 16
			)

			ix := make([][]float64, n)
			iy := make([][]float64, n)
			for i := range n {
				ix[i] = []float64{float64(i)}
				iy[i] = []float64{float64(n - i)}
			}

			c, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: b,
				Shuffle:   false,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			for from := 0; from < n; from += b {
				if !c.HasNext() {
					t.Fatal("expected batch generator to have next batch")
				}
				assertNextBatch(t, c, ix[from:from+b], iy[from:from+b], dev)
			}
		})

		// ============================== validations ==============================

		t.Run("NewSimple with nil config | returns error: config not to be nil", func(t *testing.T) {
			ix := [][]float64{
				{1},
			}
			iy := [][]float64{
				{0},
			}

			_, err := batchgens.NewSimple(ix, iy, nil)
			if err == nil {
				t.Fatal("expected error because of nil input config")
			} else if err.Error() != "Simple config data validation failed: expected config not to be nil" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewSimple with BatchSize=0 | returns error: BatchSize not positive", func(t *testing.T) {
			ix := [][]float64{
				{1},
			}
			iy := [][]float64{
				{0},
			}

			_, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{BatchSize: 0})
			if err == nil {
				t.Fatal("expected error because of non-positive 'BatchSize'")
			} else if err.Error() != "Simple config data validation failed: expected 'BatchSize' to be positive: got (0)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewSimple with BatchSize=-1 | returns error: BatchSize not positive", func(t *testing.T) {
			ix := [][]float64{
				{1},
			}
			iy := [][]float64{
				{0},
			}

			_, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{BatchSize: -1})
			if err == nil {
				t.Fatal("expected error because of non-positive 'BatchSize'")
			} else if err.Error() != "Simple config data validation failed: expected 'BatchSize' to be positive: got (-1)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewSimple with empty x | returns error: x and y must have at least one record along dimension 0", func(t *testing.T) {
			ix := [][]float64{}
			iy := [][]float64{
				{0},
			}

			_, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{BatchSize: 2})
			if err == nil {
				t.Fatal("expected error because of input slices not having at least one record along dimension (0)")
			} else if err.Error() != "Simple input data validation failed: expected input slices 'x' and 'y' to have at least one record along dimension (0)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewSimple with empty y | returns error: x and y must have at least one record along dimension 0", func(t *testing.T) {
			ix := [][]float64{
				{1},
			}
			iy := [][]float64{}

			_, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{BatchSize: 2})
			if err == nil {
				t.Fatal("expected error because of input slices not having at least one record along dimension (0)")
			} else if err.Error() != "Simple input data validation failed: expected input slices 'x' and 'y' to have at least one record along dimension (0)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewSimple with x having 2 records and y having 1 | returns error: record count mismatch along dimension 0", func(t *testing.T) {
			ix := [][]float64{
				{1},
				{1},
			}
			iy := [][]float64{
				{0},
			}

			_, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{BatchSize: 2})
			if err == nil {
				t.Fatal("expected error because of input slices not having the same number of records along dimension (0)")
			} else if err.Error() != "Simple input data validation failed: expected input slices 'x' and 'y' to have the same number of records along dimension (0): (2) != (1)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewSimple with x having empty row at position 1 | returns error: no records along dimension 1 at that position", func(t *testing.T) {
			ix := [][]float64{
				{1},
				{},
			}
			iy := [][]float64{
				{0},
				{0},
			}

			_, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{BatchSize: 2})
			if err == nil {
				t.Fatal("expected error because of input slices not having at least one record along dimension (1)")
			} else if err.Error() != "Simple input data validation failed: expected input slices 'x' and 'y' to have at least one record along dimension (1): got none at position (1)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewSimple with y having empty row at position 0 | returns error: no records along dimension 1 at that position", func(t *testing.T) {
			ix := [][]float64{
				{1},
				{1},
			}
			iy := [][]float64{
				{},
				{0},
			}

			_, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{BatchSize: 2})
			if err == nil {
				t.Fatal("expected error because of input slices not having at least one record along dimension (1)")
			} else if err.Error() != "Simple input data validation failed: expected input slices 'x' and 'y' to have at least one record along dimension (1): got none at position (0)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewSimple with x rows of inconsistent length | returns error: x rows must have equal length along dimension 1", func(t *testing.T) {
			ix := [][]float64{
				{1},
				{1},
				{1, 1},
			}
			iy := [][]float64{
				{0},
				{0},
				{0},
			}

			_, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{BatchSize: 2})
			if err == nil {
				t.Fatal("expected error because of input slice 'x' not having equal length along every record in dimension (1)")
			} else if err.Error() != "Simple input data validation failed: expected input slice 'x' to have equal length along every record in dimension (1): (2) != (1) at position (2)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewSimple with y rows of inconsistent length | returns error: y rows must have equal length along dimension 1", func(t *testing.T) {
			ix := [][]float64{
				{1},
				{1},
				{1},
			}
			iy := [][]float64{
				{0},
				{0},
				{0, 0},
			}

			_, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{BatchSize: 2})
			if err == nil {
				t.Fatal("expected error because of input slice 'y' not having equal length along every record in dimension (1)")
			} else if err.Error() != "Simple input data validation failed: expected input slice 'y' to have equal length along every record in dimension (1): (2) != (1) at position (2)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewSimple batchgen after exhaustion | NextBatch() | returns error: next batch does not exist", func(t *testing.T) {
			ix := [][]float64{
				{1},
			}
			iy := [][]float64{
				{0},
			}

			c, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 1,
				Shuffle:   true,
			})
			if err != nil {
				t.Fatal(err)
			}

			_, _, err = c.NextBatch()
			if err != nil {
				t.Fatal(err)
			}

			_, _, err = c.NextBatch()
			if err == nil {
				t.Fatal("expected error because of non-existing next batch")
			} else if err.Error() != "Simple state validation failed: expected next batch to exist" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewSimple batchgen with invalid device | NextBatch() | returns error: invalid input device", func(t *testing.T) {
			ix := [][]float64{
				{1},
			}
			iy := [][]float64{
				{0},
			}

			c, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 1,
				Device:    tensor.Device(99),
			})
			if err != nil {
				t.Fatal(err)
			}

			_, _, err = c.NextBatch()
			if err == nil {
				t.Fatal("expected error because of invalid input device")
			} else if err.Error() != "Simple batch fetching failed: Of tensor config data validation failed: invalid input device" {
				t.Fatal("unexpected error message returned")
			}
		})
	})

	tensor.RunTestLogicCrossDevice(func(d1 tensor.Device, d2 tensor.Device) {

		// ============================== side effects ==============================

		t.Run("NewSimple(5 records, conf{Device: d1}) | conf.Device=d2 then iterating all 5 batches | returns batches on d1", func(t *testing.T) {
			ix := [][]float64{
				{0, 1},
				{1, 2},
				{2, 3},
				{3, 4},
				{4, 5},
			}
			iy := [][]float64{
				{1, 0},
				{0, 1},
				{1, 0},
				{0, 1},
				{1, 0},
			}
			hs := []struct{ x, y [][]float64 }{
				{x: [][]float64{{0, 1}}, y: [][]float64{{1, 0}}},
				{x: [][]float64{{1, 2}}, y: [][]float64{{0, 1}}},
				{x: [][]float64{{2, 3}}, y: [][]float64{{1, 0}}},
				{x: [][]float64{{3, 4}}, y: [][]float64{{0, 1}}},
				{x: [][]float64{{4, 5}}, y: [][]float64{{1, 0}}},
			}

			conf := &batchgens.SimpleConfig{
				BatchSize: 1,
				Shuffle:   false,
				Device:    d1,
			}

			c, err := batchgens.NewSimple(ix, iy, conf)
			if err != nil {
				t.Fatal(err)
			}

			conf.Device = d2

			for _, h := range hs {
				assertNextBatch(t, c, h.x, h.y, d1)
			}
		})
	})
}

/* ----- helpers ----- */

func assertNextBatch(
	t *testing.T,
	c *batchgens.Simple,
	hx [][]float64,
	hy [][]float64,
	dev tensor.Device,
) {
	t.Helper()

	ixt, iyt, err := c.NextBatch()
	if err != nil {
		t.Fatal(err)
	}

	hxt, err := tensor.Of(hx, &tensor.Config{Device: dev})
	if err != nil {
		t.Fatal(err)
	}
	hyt, err := tensor.Of(hy, &tensor.Config{Device: dev})
	if err != nil {
		t.Fatal(err)
	}

	if eq, err := ixt[0].Equals(hxt); err != nil {
		t.Fatal(err)
	} else if !eq {
		t.Fatal("expected tensors to be equal")
	}
	if eq, err := iyt.Equals(hyt); err != nil {
		t.Fatal(err)
	} else if !eq {
		t.Fatal("expected tensors to be equal")
	}
}

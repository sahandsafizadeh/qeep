package metrics_test

import (
	"math"
	"testing"

	"github.com/sahandsafizadeh/qeep/component/metrics"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestAccuracy(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("NewAccuracy(OneHotMode=false) | Result() | returns NaN", func(t *testing.T) {
			c := metrics.NewAccuracy(&metrics.AccuracyConfig{OneHotMode: false})

			if y := c.Result(); !math.IsNaN(y) {
				t.Fatalf("expected result to be (NaN): got (%f)", y)
			}
		})

		t.Run("NewAccuracy(OneHotMode=false) | Accumulate(yp=[[0]], yt=[[0]]) then Result() | returns 1", func(t *testing.T) {
			c := metrics.NewAccuracy(&metrics.AccuracyConfig{OneHotMode: false})

			xp, err := tensor.Of([][]float64{{0.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Of([][]float64{{0.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Accumulate(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			if y := c.Result(); y != 1. {
				t.Fatalf("expected result to be (1): got (%f)", y)
			}
		})

		t.Run("NewAccuracy(OneHotMode=false) | Accumulate(yp=[[0]], yt=[[0]]) then Accumulate(yp=[[0.1],[0.8],[0.5],[0.4999]], yt=[[0],[0],[0],[0]]) then Result() | returns 0.6", func(t *testing.T) {
			c := metrics.NewAccuracy(&metrics.AccuracyConfig{OneHotMode: false})

			xp, err := tensor.Of([][]float64{{0.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Of([][]float64{{0.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Accumulate(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			xp, err = tensor.Of([][]float64{{0.1}, {0.8}, {0.5}, {0.4999}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err = tensor.Of([][]float64{{0.}, {0.}, {0.}, {0.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Accumulate(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			if y := c.Result(); y != 0.6 {
				t.Fatalf("expected result to be (0.6): got (%f)", y)
			}
		})

		t.Run("NewAccuracy(OneHotMode=true) | Result() | returns NaN", func(t *testing.T) {
			c := metrics.NewAccuracy(&metrics.AccuracyConfig{OneHotMode: true})

			if y := c.Result(); !math.IsNaN(y) {
				t.Fatalf("expected result to be (NaN): got (%f)", y)
			}
		})

		t.Run("NewAccuracy(OneHotMode=true) | Accumulate(yp=[[1]], yt=[[1]]) then Result() | returns 1", func(t *testing.T) {
			c := metrics.NewAccuracy(&metrics.AccuracyConfig{OneHotMode: true})

			xp, err := tensor.Of([][]float64{
				{1.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Of([][]float64{
				{1.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Accumulate(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			if y := c.Result(); y != 1. {
				t.Fatalf("expected result to be (1): got (%f)", y)
			}
		})

		t.Run("NewAccuracy(OneHotMode=true) | Accumulate(yp=[[1]], yt=[[1]]) then Accumulate(yp=[[0.1,0.9],[0.8,0.2],[0.7,0.3]], yt=[[0,1],[0,1],[0,1]]) then Result() | returns 0.5", func(t *testing.T) {
			c := metrics.NewAccuracy(&metrics.AccuracyConfig{OneHotMode: true})

			xp, err := tensor.Of([][]float64{
				{1.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Of([][]float64{
				{1.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Accumulate(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			xp, err = tensor.Of([][]float64{
				{0.1, 0.9},
				{0.8, 0.2},
				{0.7, 0.3},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err = tensor.Of([][]float64{
				{0., 1.},
				{0., 1.},
				{0., 1.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Accumulate(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			if y := c.Result(); y != 0.5 {
				t.Fatalf("expected result to be (0.5): got (%f)", y)
			}
		})

		t.Run("NewAccuracy(OneHotMode=true) | Accumulate(yp=[[1]], yt=[[1]]) then Accumulate(yp=[[0.1,0.9],[0.8,0.2],[0.7,0.3]], yt=[[0,1],[0,1],[0,1]]) then Accumulate(yp=[4,4] batch, yt=[4,4] one-hot) then Result() | returns 0.375", func(t *testing.T) {
			c := metrics.NewAccuracy(&metrics.AccuracyConfig{OneHotMode: true})

			xp, err := tensor.Of([][]float64{
				{1.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Of([][]float64{
				{1.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Accumulate(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			xp, err = tensor.Of([][]float64{
				{0.1, 0.9},
				{0.8, 0.2},
				{0.7, 0.3},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err = tensor.Of([][]float64{
				{0., 1.},
				{0., 1.},
				{0., 1.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Accumulate(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			xp, err = tensor.Of([][]float64{
				{0.2, 0.2, 0.2, 0.4},
				{0.6, 0.1, 0.1, 0.2},
				{0.1, 0.3, 0.1, 0.5},
				{0.2, 0.2, 0.4, 0.2},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err = tensor.Of([][]float64{
				{0., 0., 0., 1.},
				{0., 0., 1., 0.},
				{0., 1., 0., 0.},
				{1., 0., 0., 0.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Accumulate(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			if y := c.Result(); y != 0.375 {
				t.Fatalf("expected result to be (0.375): got (%f)", y)
			}
		})

		// ============================== extra functionalities ==============================

		t.Run("large [2^20,3] tensors filled with yp=-1000, yt=1000 | Accuracy{OneHotMode: true} Accumulate then Result() | returns 1", func(t *testing.T) {
			n := 1 << 20

			c := metrics.NewAccuracy(&metrics.AccuracyConfig{OneHotMode: true})

			xp, err := tensor.Full([]int{n, 3}, -1000., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Full([]int{n, 3}, 1000., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Accumulate(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			if y := c.Result(); y != 1. {
				t.Fatalf("expected result to be (1): got (%f)", y)
			}
		})

		// ============================== side effects ==============================

		t.Run("NewAccuracy(conf{OneHotMode: false}) | conf.OneHotMode = true then Accumulate([2,1] distinct values) again | returns same Result() as before config change", func(t *testing.T) {
			conf := &metrics.AccuracyConfig{OneHotMode: false}

			c := metrics.NewAccuracy(conf)

			xp, err := tensor.Of([][]float64{
				{0.9},
				{0.1},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Of([][]float64{
				{1.},
				{1.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Accumulate(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			y1 := c.Result()

			conf.OneHotMode = true

			err = c.Accumulate(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			if y2 := c.Result(); y2 != y1 {
				t.Fatalf("expected result to be (%f): got (%f)", y1, y2)
			}
		})

		// ============================== validations ==============================

		t.Run("NewAccuracy(nil) | Accumulate(yp=[1] zeros, yt=[1,1] zeros) | returns error: expected input tensors to have exactly two dimensions (batch, class)", func(t *testing.T) {
			c := metrics.NewAccuracy(nil)

			xp, err := tensor.Zeros([]int{1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Zeros([]int{1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Accumulate(xp, xt)
			if err == nil {
				t.Fatal("expected error because of tensors having more/less than two dimensions")
			} else if err.Error() != "Accuracy input data validation failed: expected input tensors to have exactly two dimensions (batch, class)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewAccuracy(nil) | Accumulate(yp=[1,1] zeros, yt=[1,1,1] zeros) | returns error: expected input tensors to have exactly two dimensions (batch, class)", func(t *testing.T) {
			c := metrics.NewAccuracy(nil)

			xp, err := tensor.Zeros([]int{1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Zeros([]int{1, 1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Accumulate(xp, xt)
			if err == nil {
				t.Fatal("expected error because of tensors having more/less than two dimensions")
			} else if err.Error() != "Accuracy input data validation failed: expected input tensors to have exactly two dimensions (batch, class)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewAccuracy(nil) | Accumulate(yp=[1,1] zeros, yt=[2,1] zeros) | returns error: expected input tensor sizes to match along batch dimension: (1) != (2)", func(t *testing.T) {
			c := metrics.NewAccuracy(nil)

			xp, err := tensor.Zeros([]int{1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Zeros([]int{2, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Accumulate(xp, xt)
			if err == nil {
				t.Fatal("expected error because of tensors having unequal batch sizes")
			} else if err.Error() != "Accuracy input data validation failed: expected input tensor sizes to match along batch dimension: (1) != (2)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewAccuracy(nil) | Accumulate(yp=[1,1] zeros, yt=[1,2] zeros) | returns error: expected input tensor sizes to match along class dimension: (1) != (2)", func(t *testing.T) {
			c := metrics.NewAccuracy(nil)

			xp, err := tensor.Zeros([]int{1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Zeros([]int{1, 2}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Accumulate(xp, xt)
			if err == nil {
				t.Fatal("expected error because of tensors having unequal class sizes")
			} else if err.Error() != "Accuracy input data validation failed: expected input tensor sizes to match along class dimension: (1) != (2)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewAccuracy(nil) | Accumulate(yp=[1,2] zeros, yt=[1,2] zeros) | returns error: expected input tensor sizes to be equal to (1) along class dimension when not in one-hot mode: got (2)", func(t *testing.T) {
			c := metrics.NewAccuracy(nil)

			xp, err := tensor.Zeros([]int{1, 2}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Zeros([]int{1, 2}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Accumulate(xp, xt)
			if err == nil {
				t.Fatal("expected error because of tensors having class sizes unequal to (1) in not one-hot mode")
			} else if err.Error() != "Accuracy input data validation failed: expected input tensor sizes to be equal to (1) along class dimension when not in one-hot mode: got (2)" {
				t.Fatal("unexpected error message returned")
			}
		})
	})
}

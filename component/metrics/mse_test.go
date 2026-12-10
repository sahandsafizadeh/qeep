package metrics_test

import (
	"math"
	"testing"

	"github.com/sahandsafizadeh/qeep/component/metrics"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestMSE(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("NewMSE() | Result() | returns NaN", func(t *testing.T) {
			c := metrics.NewMSE()

			if y := c.Result(); !math.IsNaN(y) {
				t.Fatalf("expected result to be (NaN): got (%f)", y)
			}
		})

		t.Run("NewMSE() | Accumulate(yp=[[0]], yt=[[1]]) then Result() | returns 1", func(t *testing.T) {
			c := metrics.NewMSE()

			xp, err := tensor.Of([][]float64{
				{0.},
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

		t.Run("NewMSE() | Accumulate(yp=[[0]], yt=[[1]]) then Accumulate(yp=[[2],[2],[0]], yt=[[2],[-1],[6]]) then Result() | returns 11.5", func(t *testing.T) {
			c := metrics.NewMSE()

			xp, err := tensor.Of([][]float64{
				{0.},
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
				{2.},
				{2.},
				{0.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err = tensor.Of([][]float64{
				{2.},
				{-1.},
				{6.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Accumulate(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			if y := c.Result(); y != 11.5 {
				t.Fatalf("expected result to be (11.5): got (%f)", y)
			}
		})

		t.Run("NewMSE() | Accumulate(yp=[[0]], yt=[[1]]) then Accumulate(yp=[[2],[2],[0]], yt=[[2],[-1],[6]]) then Accumulate(yp=[[0,0,3],[1,0,3]], yt=[[0,-2,3],[1,0,-3]]) then Result() | returns 8.6", func(t *testing.T) {
			c := metrics.NewMSE()

			xp, err := tensor.Of([][]float64{
				{0.},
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
				{2.},
				{2.},
				{0.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err = tensor.Of([][]float64{
				{2.},
				{-1.},
				{6.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Accumulate(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			xp, err = tensor.Of([][]float64{
				{0., 0., 3.},
				{1., 0., 3.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err = tensor.Of([][]float64{
				{0., -2., 3.},
				{1., 0., -3.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Accumulate(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			if y := c.Result(); y != 8.6 {
				t.Fatalf("expected result to be (8.6): got (%f)", y)
			}
		})

		// ============================== extra functionalities ==============================

		t.Run("large [2^20,1] tensors filled with yp=-1000, yt=1000 | MSE Accumulate then Result() | returns 4000000", func(t *testing.T) {
			n := 1 << 20

			c := metrics.NewMSE()

			xp, err := tensor.Full([]int{n, 1}, -1000., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Full([]int{n, 1}, 1000., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Accumulate(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			if y := c.Result(); y != 4000000. {
				t.Fatalf("expected result to be (4000000): got (%f)", y)
			}
		})

		// ============================== validations ==============================

		t.Run("NewMSE() | Accumulate(yp=[1] zeros, yt=[1,1] zeros) | returns error: expected input tensors to have exactly two dimensions (batch, data)", func(t *testing.T) {
			c := metrics.NewMSE()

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
			} else if err.Error() != "MSE input data validation failed: expected input tensors to have exactly two dimensions (batch, data)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewMSE() | Accumulate(yp=[1,1] zeros, yt=[1,1,1] zeros) | returns error: expected input tensors to have exactly two dimensions (batch, data)", func(t *testing.T) {
			c := metrics.NewMSE()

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
			} else if err.Error() != "MSE input data validation failed: expected input tensors to have exactly two dimensions (batch, data)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewMSE() | Accumulate(yp=[1,1] zeros, yt=[2,1] zeros) | returns error: expected input tensor sizes to match along batch dimension: (1) != (2)", func(t *testing.T) {
			c := metrics.NewMSE()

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
			} else if err.Error() != "MSE input data validation failed: expected input tensor sizes to match along batch dimension: (1) != (2)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewMSE() | Accumulate(yp=[1,1] zeros, yt=[1,2] zeros) | returns error: expected input tensor sizes to match along data dimension: (1) != (2)", func(t *testing.T) {
			c := metrics.NewMSE()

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
				t.Fatal("expected error because of tensors having unequal data sizes")
			} else if err.Error() != "MSE input data validation failed: expected input tensor sizes to match along data dimension: (1) != (2)" {
				t.Fatal("unexpected error message returned")
			}
		})
	})
}

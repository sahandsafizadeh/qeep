package losses_test

import (
	"testing"

	"github.com/sahandsafizadeh/qeep/component/losses"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestCE(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("NewCE() | Compute(yp=[[0]], yt=[[0]]) | returns 0", func(t *testing.T) {
			c := losses.NewCE()

			xp, err := tensor.Of([][]float64{{0.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Of([][]float64{{0.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Compute(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of(0., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewCE() | Compute(yp=[[1]], yt=[[1]]) | returns 0", func(t *testing.T) {
			c := losses.NewCE()

			xp, err := tensor.Of([][]float64{{1.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Of([][]float64{{1.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Compute(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of(0., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewCE() | Compute(yp=[[0,1.5]], yt=[[2,-1]]) | returns ~27.631", func(t *testing.T) {
			c := losses.NewCE()

			xp, err := tensor.Of([][]float64{{0., 1.5}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Of([][]float64{{2., -1.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Compute(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Of(27.630, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Of(27.632, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if p, err := y.Gt(hl); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected output to be in range")
			}
			if p, err := y.Lt(hu); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected output to be in range")
			}
		})

		t.Run("NewCE() | Compute(yp=[3,3] near-correct predictions, yt=[3,3] one-hot) | returns ~0.228", func(t *testing.T) {
			c := losses.NewCE()

			xp, err := tensor.Of([][]float64{
				{0.1, 0.8, 0.1},
				{0.1, 0.2, 0.7},
				{0.9, 0.1, 0.0},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Of([][]float64{
				{0., 1., 0.},
				{0., 0., 1.},
				{1., 0., 0.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Compute(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Of(0.227, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Of(0.229, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if p, err := y.Gt(hl); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected output to be in range")
			}
			if p, err := y.Lt(hu); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected output to be in range")
			}
		})

		t.Run("NewCE() | Compute(yp=[3,3] spread predictions, yt=[3,3] one-hot) | returns ~1.705", func(t *testing.T) {
			c := losses.NewCE()

			xp, err := tensor.Of([][]float64{
				{0.4, 0.1, 0.5},
				{0.4, 0.4, 0.2},
				{0.3, 0.3, 0.4},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Of([][]float64{
				{0., 1., 0.},
				{0., 0., 1.},
				{1., 0., 0.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Compute(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Of(1.704, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Of(1.706, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if p, err := y.Gt(hl); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected output to be in range")
			}
			if p, err := y.Lt(hu); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected output to be in range")
			}
		})

		// ============================== extra functionalities ==============================

		t.Run("large [2^20,3] tensors filled with yp=-1000, yt=1000 | CE Compute | returns ~82.893", func(t *testing.T) {
			n := 1 << 20

			c := losses.NewCE()

			xp, err := tensor.Full([]int{n, 3}, -1000., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Full([]int{n, 3}, 1000., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Compute(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Of(82.892, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Of(82.894, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if p, err := y.Gt(hl); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected output to be in range")
			}
			if p, err := y.Lt(hu); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected output to be in range")
			}
		})

		// ============================== validations ==============================

		t.Run("NewCE() | Compute(yp=[1] zeros, yt=[1,1] zeros) | returns error: expected input tensors to have exactly two dimensions (batch, class)", func(t *testing.T) {
			c := losses.NewCE()

			xp, err := tensor.Zeros([]int{1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Zeros([]int{1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Compute(xp, xt)
			if err == nil {
				t.Fatal("expected error because of tensors having more/less than two dimensions")
			} else if err.Error() != "CE input data validation failed: expected input tensors to have exactly two dimensions (batch, class)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewCE() | Compute(yp=[1,1] zeros, yt=[1,1,1] zeros) | returns error: expected input tensors to have exactly two dimensions (batch, class)", func(t *testing.T) {
			c := losses.NewCE()

			xp, err := tensor.Zeros([]int{1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Zeros([]int{1, 1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Compute(xp, xt)
			if err == nil {
				t.Fatal("expected error because of tensors having more/less than two dimensions")
			} else if err.Error() != "CE input data validation failed: expected input tensors to have exactly two dimensions (batch, class)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewCE() | Compute(yp=[1,1] zeros, yt=[2,1] zeros) | returns error: expected input tensor sizes to match along batch dimension: (1) != (2)", func(t *testing.T) {
			c := losses.NewCE()

			xp, err := tensor.Zeros([]int{1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Zeros([]int{2, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Compute(xp, xt)
			if err == nil {
				t.Fatal("expected error because of tensors having unequal batch sizes")
			} else if err.Error() != "CE input data validation failed: expected input tensor sizes to match along batch dimension: (1) != (2)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewCE() | Compute(yp=[1,1] zeros, yt=[1,2] zeros) | returns error: expected input tensor sizes to match along class dimension: (1) != (2)", func(t *testing.T) {
			c := losses.NewCE()

			xp, err := tensor.Zeros([]int{1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Zeros([]int{1, 2}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Compute(xp, xt)
			if err == nil {
				t.Fatal("expected error because of tensors having unequal class sizes")
			} else if err.Error() != "CE input data validation failed: expected input tensor sizes to match along class dimension: (1) != (2)" {
				t.Fatal("unexpected error message returned")
			}
		})
	})
}

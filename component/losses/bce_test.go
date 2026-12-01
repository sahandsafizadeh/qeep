package losses_test

import (
	"testing"

	"github.com/sahandsafizadeh/qeep/component/losses"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestBCE(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("NewBCE() | Compute(yp=[[0]], yt=[[0]]) | returns 0", func(t *testing.T) {
			c := losses.NewBCE()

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

		t.Run("NewBCE() | Compute(yp=[[1]], yt=[[1]]) | returns 0", func(t *testing.T) {
			c := losses.NewBCE()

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

		t.Run("NewBCE() | Compute(yp=[[0]], yt=[[2]]) | returns ~27.631", func(t *testing.T) {
			c := losses.NewBCE()

			xp, err := tensor.Of([][]float64{{0.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Of([][]float64{{2.}}, &tensor.Config{Device: dev})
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

		t.Run("NewBCE() | Compute(yp=[[1.5]], yt=[[-1]]) | returns ~27.631", func(t *testing.T) {
			c := losses.NewBCE()

			xp, err := tensor.Of([][]float64{{1.5}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Of([][]float64{{-1.}}, &tensor.Config{Device: dev})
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

		t.Run("NewBCE() | Compute(yp=[[0.1],[0.2],[0.8],[0.9]], yt=[[0],[0],[1],[1]]) | returns ~0.164", func(t *testing.T) {
			c := losses.NewBCE()

			xp, err := tensor.Of([][]float64{{0.1}, {0.2}, {0.8}, {0.9}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Of([][]float64{{0.}, {0.}, {1.}, {1.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Compute(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Of(0.163, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Of(0.165, &tensor.Config{Device: dev})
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

		t.Run("NewBCE() | Compute(yp=[[0.9],[0.8],[0.2],[0.1]], yt=[[0],[0],[1],[1]]) | returns ~1.956", func(t *testing.T) {
			c := losses.NewBCE()

			xp, err := tensor.Of([][]float64{{0.9}, {0.8}, {0.2}, {0.1}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Of([][]float64{{0.}, {0.}, {1.}, {1.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Compute(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Of(1.955, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Of(1.957, &tensor.Config{Device: dev})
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

		t.Run("large [2^20,1] tensors filled with yp=-1000, yt=1000 | BCE Compute | returns ~27.631", func(t *testing.T) {
			n := 1 << 20

			c := losses.NewBCE()

			xp, err := tensor.Full([]int{n, 1}, -1000., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Full([]int{n, 1}, 1000., &tensor.Config{Device: dev})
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

		// ============================== validations ==============================

		t.Run("NewBCE() | Compute(yp=[1] zeros, yt=[1,1] zeros) | returns error: expected input tensors to have exactly two dimensions (batch, class=1)", func(t *testing.T) {
			c := losses.NewBCE()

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
			} else if err.Error() != "BCE input data validation failed: expected input tensors to have exactly two dimensions (batch, class=1)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewBCE() | Compute(yp=[1,1] zeros, yt=[1,1,1] zeros) | returns error: expected input tensors to have exactly two dimensions (batch, class=1)", func(t *testing.T) {
			c := losses.NewBCE()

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
			} else if err.Error() != "BCE input data validation failed: expected input tensors to have exactly two dimensions (batch, class=1)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewBCE() | Compute(yp=[1,1] zeros, yt=[2,1] zeros) | returns error: expected input tensor sizes to match along batch dimension: (1) != (2)", func(t *testing.T) {
			c := losses.NewBCE()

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
			} else if err.Error() != "BCE input data validation failed: expected input tensor sizes to match along batch dimension: (1) != (2)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewBCE() | Compute(yp=[1,1] zeros, yt=[1,2] zeros) | returns error: expected input tensor sizes to be equal to (1) along class dimension", func(t *testing.T) {
			c := losses.NewBCE()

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
				t.Fatal("expected error because of tensors having class sizes unequal to (1)")
			} else if err.Error() != "BCE input data validation failed: expected input tensor sizes to be equal to (1) along class dimension" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewBCE() | Compute(yp=[1,2] zeros, yt=[1,1] zeros) | returns error: expected input tensor sizes to be equal to (1) along class dimension", func(t *testing.T) {
			c := losses.NewBCE()

			xp, err := tensor.Zeros([]int{1, 2}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Zeros([]int{1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Compute(xp, xt)
			if err == nil {
				t.Fatal("expected error because of tensors having class sizes unequal to (1)")
			} else if err.Error() != "BCE input data validation failed: expected input tensor sizes to be equal to (1) along class dimension" {
				t.Fatal("unexpected error message returned")
			}
		})
	})
}

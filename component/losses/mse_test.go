package losses_test

import (
	"testing"

	"github.com/sahandsafizadeh/qeep/component/losses"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestMSE(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("NewMSE() | Compute(yp=[[0.5]], yt=[[0]]) | returns 0.25", func(t *testing.T) {
			c := losses.NewMSE()

			xp, err := tensor.Of([][]float64{
				{0.5},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Of([][]float64{
				{0.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Compute(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of(0.25, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewMSE() | Compute(yp=[[2],[2],[0]], yt=[[2],[-1],[6]]) | returns 15", func(t *testing.T) {
			c := losses.NewMSE()

			xp, err := tensor.Of([][]float64{
				{2.},
				{2.},
				{0.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Of([][]float64{
				{2.},
				{-1.},
				{6.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Compute(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of(15., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewMSE() | Compute(yp=[4,4] batch, yt=[4,4] batch with partial overlap) | returns 2.5", func(t *testing.T) {
			c := losses.NewMSE()

			xp, err := tensor.Of([][]float64{
				{0., 1., 2., 3.},
				{4., 5., 6., 7.},
				{4., 5., 6., 7.},
				{3., 2., 1., 0.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.Of([][]float64{
				{3., 2., 1., 0.},
				{4., 5., 6., 7.},
				{7., 6., 5., 4.},
				{3., 2., 1., 0.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Compute(xp, xt)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of(2.5, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		// ============================== extra functionalities ==============================

		t.Run("large [2^20,1] tensors filled with yp=-1000, yt=1000 | MSE Compute | returns 4000000", func(t *testing.T) {
			n := 1 << 20

			c := losses.NewMSE()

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

			h, err := tensor.Of(4000000., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		// ============================== validations ==============================

		t.Run("NewMSE() | Compute(yp=[1] zeros, yt=[1,1] zeros) | returns error: expected input tensors to have exactly two dimensions (batch, data)", func(t *testing.T) {
			c := losses.NewMSE()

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
			} else if err.Error() != "MSE input data validation failed: expected input tensors to have exactly two dimensions (batch, data)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewMSE() | Compute(yp=[1,1] zeros, yt=[1,1,1] zeros) | returns error: expected input tensors to have exactly two dimensions (batch, data)", func(t *testing.T) {
			c := losses.NewMSE()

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
			} else if err.Error() != "MSE input data validation failed: expected input tensors to have exactly two dimensions (batch, data)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewMSE() | Compute(yp=[1,1] zeros, yt=[2,1] zeros) | returns error: expected input tensor sizes to match along batch dimension: (1) != (2)", func(t *testing.T) {
			c := losses.NewMSE()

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
			} else if err.Error() != "MSE input data validation failed: expected input tensor sizes to match along batch dimension: (1) != (2)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewMSE() | Compute(yp=[1,1] zeros, yt=[1,2] zeros) | returns error: expected input tensor sizes to match along data dimension: (1) != (2)", func(t *testing.T) {
			c := losses.NewMSE()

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
				t.Fatal("expected error because of tensors having unequal data sizes")
			} else if err.Error() != "MSE input data validation failed: expected input tensor sizes to match along data dimension: (1) != (2)" {
				t.Fatal("unexpected error message returned")
			}
		})
	})
}

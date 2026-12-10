package layers_test

import (
	"testing"

	"github.com/sahandsafizadeh/qeep/component/layers"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestInput(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("NewInput() with SeedFunc returning nil | Forward() | returns nil tensor", func(t *testing.T) {
			c := layers.NewInput()
			c.SeedFunc = func() tensor.Tensor { return nil }

			y, err := c.Forward()
			if err != nil {
				t.Fatal(err)
			}

			if y != nil {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewInput() with SeedFunc returning [0,1,2,3,4,5] | Forward() | returns [0,1,2,3,4,5]", func(t *testing.T) {
			c := layers.NewInput()

			x, err := tensor.Of([]float64{0., 1., 2., 3., 4., 5.}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			c.SeedFunc = func() tensor.Tensor { return x }

			y, err := c.Forward()
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([]float64{0., 1., 2., 3., 4., 5.}, &tensor.Config{Device: dev})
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

		t.Run("large [1,2^20] tensor filled with -2 | Input Forward | returns Full([1,2^20], -2)", func(t *testing.T) {
			n := 1 << 20

			c := layers.NewInput()

			x, err := tensor.Full([]int{1, n}, -2., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			c.SeedFunc = func() tensor.Tensor { return x }

			y, err := c.Forward()
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{1, n}, -2., &tensor.Config{Device: dev})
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

		t.Run("NewInput() | Forward(x) | returns error: expected no input tensors: got (1)", func(t *testing.T) {
			c := layers.NewInput()
			c.SeedFunc = func() tensor.Tensor { return nil }

			x, err := tensor.Zeros(nil, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x)
			if err == nil {
				t.Fatal("expected error because of receiving input tensors")
			} else if err.Error() != "Input input data validation failed: expected no input tensors: got (1)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewInput() | Forward(x, x) | returns error: expected no input tensors: got (2)", func(t *testing.T) {
			c := layers.NewInput()
			c.SeedFunc = func() tensor.Tensor { return nil }

			x, err := tensor.Zeros(nil, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x, x)
			if err == nil {
				t.Fatal("expected error because of receiving input tensors")
			} else if err.Error() != "Input input data validation failed: expected no input tensors: got (2)" {
				t.Fatal("unexpected error message returned")
			}
		})
	})
}

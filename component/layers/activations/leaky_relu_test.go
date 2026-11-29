package activations_test

import (
	"testing"

	"github.com/sahandsafizadeh/qeep/component/layers/activations"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestLeakyRelu(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("NewLeakyRelu(nil) | Forward([3,3] mixed negative/zero/positive) | returns negatives scaled by default 0.01 and positives unchanged", func(t *testing.T) {
			c := activations.NewLeakyRelu(nil)

			x, err := tensor.Of([][]float64{
				{-2., -1., -0.01},
				{0., 0., 0.},
				{0.01, 1., 2.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([][]float64{
				{-0.02, -0.01, -0.0001},
				{0., 0., 0.},
				{0.01, 1., 2.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewLeakyRelu(&LeakyReluConfig{M: 0.5}) | Forward([3,3] mixed negative/zero/positive) | returns negatives scaled by 0.5 and positives unchanged", func(t *testing.T) {
			c := activations.NewLeakyRelu(&activations.LeakyReluConfig{M: 0.5})

			x, err := tensor.Of([][]float64{
				{-2., -1., -0.01},
				{0., 0., 0.},
				{0.01, 1., 2.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([][]float64{
				{-1., -0.5, -0.005},
				{0., 0., 0.},
				{0.01, 1., 2.},
			}, &tensor.Config{Device: dev})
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

		// ============================== side effects ==============================

		// ============================== validations ==============================

		t.Run("NewLeakyRelu(nil) | Forward() | returns error: expected exactly one input tensor: got (0)", func(t *testing.T) {
			c := activations.NewLeakyRelu(nil)

			_, err := c.Forward()
			if err == nil {
				t.Fatal("expected error because of not receiving one input tensor")
			} else if err.Error() != "LeakyRelu input data validation failed: expected exactly one input tensor: got (0)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewLeakyRelu(nil) | Forward(x, x) | returns error: expected exactly one input tensor: got (2)", func(t *testing.T) {
			c := activations.NewLeakyRelu(nil)

			x, err := tensor.Zeros(nil, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x, x)
			if err == nil {
				t.Fatal("expected error because of not receiving one input tensor")
			} else if err.Error() != "LeakyRelu input data validation failed: expected exactly one input tensor: got (2)" {
				t.Fatal("unexpected error message returned")
			}
		})
	})
}

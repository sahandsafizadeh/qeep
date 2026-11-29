package activations_test

import (
	"sync"
	"testing"

	"github.com/sahandsafizadeh/qeep/component/layers/activations"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestRelu(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("NewRelu() | Forward([3,3] mixed negative/zero/positive) | returns 0 for negatives and zeros, and positives unchanged", func(t *testing.T) {
			c := activations.NewRelu()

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
				{0., 0., 0.},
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

		t.Run("large [1,2^20] tensor filled with -2 | Relu Forward | returns Full([1,2^20], 0)", func(t *testing.T) {
			n := 1 << 20

			c := activations.NewRelu()

			x, err := tensor.Full([]int{1, n}, -2., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{1, n}, 0., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("[1,2^10] tensor filled with -2 | concurrent repeated Relu Forward over every iteration | never errors and always equal", func(t *testing.T) {
			const (
				n  = 1 << 10
				ni = 1 << 4
				ng = 1 << 8
			)

			c := activations.NewRelu()

			x, err := tensor.Full([]int{1, n}, -2., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{1, n}, 0., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			var wg sync.WaitGroup
			for range ng {
				wg.Go(func() {
					for range ni {
						y, err := c.Forward(x)
						if err != nil {
							t.Error(err)
							return
						}

						if eq, err := y.Equals(h); err != nil {
							t.Error(err)
							return
						} else if !eq {
							t.Error("expected tensors to be equal")
							return
						}
					}
				})
			}
			wg.Wait()
		})

		// ============================== validations ==============================

		t.Run("NewRelu() | Forward() | returns error: expected exactly one input tensor: got (0)", func(t *testing.T) {
			c := activations.NewRelu()

			_, err := c.Forward()
			if err == nil {
				t.Fatal("expected error because of not receiving one input tensor")
			} else if err.Error() != "Relu input data validation failed: expected exactly one input tensor: got (0)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewRelu() | Forward(x, x) | returns error: expected exactly one input tensor: got (2)", func(t *testing.T) {
			c := activations.NewRelu()

			x, err := tensor.Zeros(nil, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x, x)
			if err == nil {
				t.Fatal("expected error because of not receiving one input tensor")
			} else if err.Error() != "Relu input data validation failed: expected exactly one input tensor: got (2)" {
				t.Fatal("unexpected error message returned")
			}
		})
	})
}

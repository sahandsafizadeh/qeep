package activations_test

import (
	"math"
	"sync"
	"testing"

	"github.com/sahandsafizadeh/qeep/component/layers/activations"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestSoftmax(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("NewSoftmax(&SoftmaxConfig{Dim: 0}) | Forward([4] zeros) | returns [4] tensor of 0.25", func(t *testing.T) {
			c, err := activations.NewSoftmax(&activations.SoftmaxConfig{Dim: 0})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Full([]int{4}, 0., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{4}, 0.25, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewSoftmax(&SoftmaxConfig{Dim: 0}) | Forward([8,6,4] of 15) | returns [8,6,4] tensor of 0.125", func(t *testing.T) {
			c, err := activations.NewSoftmax(&activations.SoftmaxConfig{Dim: 0})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Full([]int{8, 6, 4}, 15., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{8, 6, 4}, 0.125, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewSoftmax(&SoftmaxConfig{Dim: 1}) | Forward([6,4] of 7) | returns [6,4] tensor of 0.25", func(t *testing.T) {
			c, err := activations.NewSoftmax(&activations.SoftmaxConfig{Dim: 1})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Full([]int{6, 4}, 7., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{6, 4}, 0.25, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewSoftmax(&SoftmaxConfig{Dim: 1}) | Forward([4,8,6] of 1) | returns [4,8,6] tensor of 0.125", func(t *testing.T) {
			c, err := activations.NewSoftmax(&activations.SoftmaxConfig{Dim: 1})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Full([]int{4, 8, 6}, 1., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{4, 8, 6}, 0.125, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewSoftmax(&SoftmaxConfig{Dim: 0}) | Forward([4] of 1e300) | returns [4] tensor of 0.25 without overflow", func(t *testing.T) {
			c, err := activations.NewSoftmax(&activations.SoftmaxConfig{Dim: 0})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Full([]int{4}, 1e300, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{4}, 0.25, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewSoftmax(&SoftmaxConfig{Dim: 0}) | Forward([4] of -1e300) | returns [4] tensor of 0.25 without underflow", func(t *testing.T) {
			c, err := activations.NewSoftmax(&activations.SoftmaxConfig{Dim: 0})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Full([]int{4}, -1e300, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{4}, 0.25, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewSoftmax(&SoftmaxConfig{Dim: 0}) | Forward([1000,0,0,0]) | returns [1,0,0,0] without overflow", func(t *testing.T) {
			c, err := activations.NewSoftmax(&activations.SoftmaxConfig{Dim: 0})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([]float64{1000., 0., 0., 0.}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([]float64{1., 0., 0., 0.}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewSoftmax(&SoftmaxConfig{Dim: 1}) | Forward([3,4] of 1e308) | returns [3,4] tensor of 0.25 without overflow", func(t *testing.T) {
			c, err := activations.NewSoftmax(&activations.SoftmaxConfig{Dim: 1})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Full([]int{3, 4}, 1e308, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{3, 4}, 0.25, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewSoftmax(&SoftmaxConfig{Dim: 0}) | Forward([900,901,902,903]) | returns softmax of [-3,-2,-1,0] without overflow", func(t *testing.T) {
			c, err := activations.NewSoftmax(&activations.SoftmaxConfig{Dim: 0})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([]float64{900., 901., 902., 903.}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			e0, e1, e2, e3 := math.Exp(-3.), math.Exp(-2.), math.Exp(-1.), math.Exp(0.)
			s := e0 + e1 + e2 + e3

			h, err := tensor.Of([]float64{e0 / s, e1 / s, e2 / s, e3 / s}, &tensor.Config{Device: dev})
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

		t.Run("large [1,2^20] tensor filled with -2 | Softmax{Dim: 1} Forward | returns Full([1,2^20], 2^(-20))", func(t *testing.T) {
			n := 1 << 20

			c, err := activations.NewSoftmax(&activations.SoftmaxConfig{Dim: 1})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Full([]int{1, n}, -2., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{1, n}, 1./float64(n), &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("[1,2^10] tensor filled with -2 | concurrent repeated Softmax{Dim: 1} Forward over every iteration | never errors and always equal", func(t *testing.T) {
			const (
				n  = 1 << 10
				ni = 1 << 4
				ng = 1 << 8
			)

			c, err := activations.NewSoftmax(&activations.SoftmaxConfig{Dim: 1})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Full([]int{1, n}, -2., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{1, n}, 1./float64(n), &tensor.Config{Device: dev})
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

		// ============================== side effects ==============================

		t.Run("NewSoftmax(conf{Dim: 0}) | conf.Dim = 1 then Forward([2,2] distinct values) | returns same output as before config change", func(t *testing.T) {
			conf := &activations.SoftmaxConfig{Dim: 0}

			c, err := activations.NewSoftmax(conf)
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{
				{1., 2.},
				{4., 8.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y1, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			conf.Dim = 1

			y2, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y1.Equals(y2); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		// ============================== validations ==============================

		t.Run("NewSoftmax(nil) | returns error: expected config not to be nil", func(t *testing.T) {
			_, err := activations.NewSoftmax(nil)
			if err == nil {
				t.Fatal("expected error because of nil input config")
			} else if err.Error() != "Softmax config data validation failed: expected config not to be nil" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewSoftmax(&SoftmaxConfig{Dim: -1}) | returns error: expected 'Dim' not to be negative", func(t *testing.T) {
			_, err := activations.NewSoftmax(&activations.SoftmaxConfig{Dim: -1})
			if err == nil {
				t.Fatal("expected error because of negative 'Dim'")
			} else if err.Error() != "Softmax config data validation failed: expected 'Dim' not to be negative: got (-1)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewSoftmax(&SoftmaxConfig{}) | Forward() | returns error: expected exactly one input tensor: got (0)", func(t *testing.T) {
			c, err := activations.NewSoftmax(&activations.SoftmaxConfig{})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward()
			if err == nil {
				t.Fatal("expected error because of not receiving one input tensor")
			} else if err.Error() != "Softmax input data validation failed: expected exactly one input tensor: got (0)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewSoftmax(&SoftmaxConfig{}) | Forward(x, x) | returns error: expected exactly one input tensor: got (2)", func(t *testing.T) {
			c, err := activations.NewSoftmax(&activations.SoftmaxConfig{})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Zeros(nil, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x, x)
			if err == nil {
				t.Fatal("expected error because of not receiving one input tensor")
			} else if err.Error() != "Softmax input data validation failed: expected exactly one input tensor: got (2)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewSoftmax(&SoftmaxConfig{}) | Forward(scalar) | returns error: expected input tensor shape to match 'Dim'", func(t *testing.T) {
			c, err := activations.NewSoftmax(&activations.SoftmaxConfig{})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Zeros(nil, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x)
			if err == nil {
				t.Fatal("expected error because of input tensors shape not matching softmax 'Dim'")
			} else if err.Error() != "Softmax input data validation failed: expected input tensor shape to match 'Dim': [] !~ (0)" {
				t.Fatal("unexpected error message returned")
			}
		})
	})
}

package layers_test

import (
	"slices"
	"testing"

	"github.com/sahandsafizadeh/qeep/component/layers"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestConcat(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("NewConcat(&ConcatConfig{Dim: 0}) | Forward([-1,2,-3], [4,-5]) mixed tracking | returns [-1,2,-3,4,-5]", func(t *testing.T) {
			c, err := layers.NewConcat(&layers.ConcatConfig{Dim: 0})
			if err != nil {
				t.Fatal(err)
			}

			x1, err := tensor.Of([]float64{-1., 2., -3.}, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			x2, err := tensor.Of([]float64{4., -5.}, &tensor.Config{
				Device:    dev,
				GradTrack: false,
			})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x1, x2)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([]float64{-1., 2., -3., 4., -5.}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewConcat(&ConcatConfig{Dim: 1}) | Forward([2,2], [2,3]) mixed tracking | returns [2,5] concatenated tensor", func(t *testing.T) {
			c, err := layers.NewConcat(&layers.ConcatConfig{Dim: 1})
			if err != nil {
				t.Fatal(err)
			}

			x1, err := tensor.Of([][]float64{
				{-1., 2.},
				{3., -4.},
			}, &tensor.Config{
				Device:    dev,
				GradTrack: false,
			})
			if err != nil {
				t.Fatal(err)
			}
			x2, err := tensor.Of([][]float64{
				{5., -6., 7.},
				{-8., 9., -10.},
			}, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x1, x2)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([][]float64{
				{-1., 2., 5., -6., 7.},
				{3., -4., -8., 9., -10.},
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

		t.Run("NewConcat(&ConcatConfig{Dim: 0}) | Forward three [1,2,1] tensors mixed tracking | returns [3,2,1] concatenated tensor", func(t *testing.T) {
			c, err := layers.NewConcat(&layers.ConcatConfig{Dim: 0})
			if err != nil {
				t.Fatal(err)
			}

			x1, err := tensor.Of([][][]float64{{{-5.}, {1.}}}, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			x2, err := tensor.Of([][][]float64{{{-9.}, {2.}}}, &tensor.Config{
				Device:    dev,
				GradTrack: false,
			})
			if err != nil {
				t.Fatal(err)
			}
			x3, err := tensor.Of([][][]float64{{{-4.}, {7.}}}, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x1, x2, x3)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([][][]float64{
				{{-5.}, {1.}},
				{{-9.}, {2.}},
				{{-4.}, {7.}},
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

		t.Run("large [1,2^20] tensors filled with -2 and 3 | Concat{Dim: 0} Forward | returns [2,2^20] tensor with rows of -2 and 3", func(t *testing.T) {
			n := 1 << 20

			c, err := layers.NewConcat(&layers.ConcatConfig{Dim: 0})
			if err != nil {
				t.Fatal(err)
			}

			x1, err := tensor.Full([]int{1, n}, -2., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			x2, err := tensor.Full([]int{1, n}, 3., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x1, x2)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([][]float64{
				slices.Repeat([]float64{-2.}, n),
				slices.Repeat([]float64{3.}, n),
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

		// ============================== side effects ==============================

		t.Run("NewConcat(conf{Dim: 0}) | conf.Dim = 1 then Forward([2,2], [2,2]) | returns same output as before config change", func(t *testing.T) {
			conf := &layers.ConcatConfig{Dim: 0}

			c, err := layers.NewConcat(conf)
			if err != nil {
				t.Fatal(err)
			}

			x1, err := tensor.Of([][]float64{
				{1., 2.},
				{4., 8.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			x2, err := tensor.Of([][]float64{
				{16., 32.},
				{64., 128.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y1, err := c.Forward(x1, x2)
			if err != nil {
				t.Fatal(err)
			}

			conf.Dim = 1

			y2, err := c.Forward(x1, x2)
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

		t.Run("NewConcat(nil) | returns error: expected config not to be nil", func(t *testing.T) {
			_, err := layers.NewConcat(nil)
			if err == nil {
				t.Fatal("expected error because of nil input config")
			} else if err.Error() != "Concat config data validation failed: expected config not to be nil" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewConcat(&ConcatConfig{Dim: -1}) | returns error: expected 'Dim' not to be negative: got (-1)", func(t *testing.T) {
			_, err := layers.NewConcat(&layers.ConcatConfig{Dim: -1})
			if err == nil {
				t.Fatal("expected error because of negative 'Dim'")
			} else if err.Error() != "Concat config data validation failed: expected 'Dim' not to be negative: got (-1)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewConcat(&ConcatConfig{Dim: 0}) | Forward() | returns error: expected at least two input tensors: got (0)", func(t *testing.T) {
			c, err := layers.NewConcat(&layers.ConcatConfig{Dim: 0})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward()
			if err == nil {
				t.Fatal("expected error because of not receiving at least two input tensors")
			} else if err.Error() != "Concat input data validation failed: expected at least two input tensors: got (0)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewConcat(&ConcatConfig{Dim: 0}) | Forward(x) | returns error: expected at least two input tensors: got (1)", func(t *testing.T) {
			c, err := layers.NewConcat(&layers.ConcatConfig{Dim: 0})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Zeros([]int{1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x)
			if err == nil {
				t.Fatal("expected error because of not receiving at least two input tensors")
			} else if err.Error() != "Concat input data validation failed: expected at least two input tensors: got (1)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewConcat(&ConcatConfig{Dim: 1}) | Forward([2,2], [3,2]) | returns error: expected tensor sizes to match in all dimensions except (1)", func(t *testing.T) {
			c, err := layers.NewConcat(&layers.ConcatConfig{Dim: 1})
			if err != nil {
				t.Fatal(err)
			}

			x1, err := tensor.Zeros([]int{2, 2}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			x2, err := tensor.Zeros([]int{3, 2}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x1, x2)
			if err == nil {
				t.Fatal("expected error because of mismatching tensor sizes in non-concatenation dimension")
			} else if err.Error() != "Concat forward failed: Concat: Concat inputs' dimension validation failed: expected tensor sizes to match in all dimensions except (1): (3) != (2) for dimension (0) for tensor (1)" {
				t.Fatal("unexpected error message returned")
			}
		})
	})
}

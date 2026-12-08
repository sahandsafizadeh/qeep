package layers_test

import (
	"testing"

	"github.com/sahandsafizadeh/qeep/component/initializers"
	"github.com/sahandsafizadeh/qeep/component/layers"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestFC(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("NewFC(&FCConfig{Outputs: 1}) with Weight=3, Bias=1 | Forward([[-1]]) | returns [[-2]]", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 1,
				Initializers: map[string]layers.Initializer{
					"Weight": initializers.NewFull(&initializers.FullConfig{Value: 3.}),
					"Bias":   initializers.NewFull(&initializers.FullConfig{Value: 1.}),
				},
				Device: dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{{-1.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([][]float64{{-2.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: 1}) with Weight=-2, Bias=3 | Forward([[-2,0,1,2]]) | returns [[1]]", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 1,
				Initializers: map[string]layers.Initializer{
					"Weight": initializers.NewFull(&initializers.FullConfig{Value: -2.}),
					"Bias":   initializers.NewFull(&initializers.FullConfig{Value: 3.}),
				},
				Device: dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{{-2., 0., 1., 2.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([][]float64{{1.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: 2}) with Weight=5, Bias=-1 | Forward([[-3,-2,1,1,5]]) | returns [[9,9]]", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 2,
				Initializers: map[string]layers.Initializer{
					"Weight": initializers.NewFull(&initializers.FullConfig{Value: 5.}),
					"Bias":   initializers.NewFull(&initializers.FullConfig{Value: -1.}),
				},
				Device: dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{{-3., -2., 1., 1., 5.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([][]float64{{9., 9.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: 3}) with Weight=2, Bias=1 | Forward([4,8] batch) | returns expected [4,3] output", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 3,
				Initializers: map[string]layers.Initializer{
					"Weight": initializers.NewFull(&initializers.FullConfig{Value: 2.}),
					"Bias":   initializers.NewFull(&initializers.FullConfig{Value: 1.}),
				},
				Device: dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{
				{0., 1., 2., 3., 4., 5., 6., 7.},
				{1., 2., 3., 4., 5., 6., 7., 8.},
				{2., 3., 4., 5., 6., 7., 8., 9.},
				{3., 4., 5., 6., 7., 8., 9., 0.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([][]float64{
				{57., 57., 57.},
				{73., 73., 73.},
				{89., 89., 89.},
				{85., 85., 85.},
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

		t.Run("NewFC(&FCConfig{Outputs: 2}) with sequential Weight and Bias | Forward([[3]]) | returns [[4,8]]", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 2,
				Initializers: map[string]layers.Initializer{
					"Weight": new(seqInitializer),
					"Bias":   new(seqInitializer),
				},
				Device: dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			/*
				weight = [[1, 2]]
				bias = [1, 2]
			*/

			x, err := tensor.Of([][]float64{{3.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([][]float64{{4., 8.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: 3}) with sequential Weight and Bias | Forward([[1,2]]) | returns [[10,14,18]]", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 3,
				Initializers: map[string]layers.Initializer{
					"Weight": new(seqInitializer),
					"Bias":   new(seqInitializer),
				},
				Device: dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			/*
				weight = [
							[1,2,3],
							[4,5,6],
						 ]
				bias = [1, 2]
			*/

			x, err := tensor.Of([][]float64{{1., 2.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([][]float64{{10., 14., 18.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: 3}) with sequential Weight and Bias | Forward([5,8] batch) | returns expected [5,3] output", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 3,
				Initializers: map[string]layers.Initializer{
					"Weight": new(seqInitializer),
					"Bias":   new(seqInitializer),
				},
				Device: dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			/*
				weight = [
							[1,2,3],
							[4,5,6],
							[7,8,9],
							[10,11,12],
							[13,14,15],
							[16,17,18],
							[19,20,21],
							[22,23,24],
						  ]
				bias = [1, 2, 3]
			*/

			x, err := tensor.Of([][]float64{
				{1., 1., 1., 1., 1., 1., 1., 1.},
				{2., 2., 2., 2., 2., 2., 2., 2.},
				{0., 0., 0., 0., 0., 0., 0., 0.},
				{1., 0., 0., 0., 0., 0., 0., 0.},
				{0., 0., 0., 0., 0., 0., 0., 1.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([][]float64{
				{93., 102., 111.},
				{185., 202., 219.},
				{1., 2., 3.},
				{2., 4., 6.},
				{23., 25., 27.},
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

		t.Run("NewFC(&FCConfig{Outputs: 3}) before any Forward | Weights() | returns 2 trainable nil weights", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 3,
				Device:  dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			ws := c.Weights()
			if len(ws) != 2 {
				t.Fatalf("expected FC to have (2) weights: got (%d)", len(ws))
			}

			if *ws[0].Value != nil || ws[0].Device != dev || !ws[0].Trainable {
				t.Fatal("expected FC weight (0) to be nil, be on the component device and be trainable")
			}
			if *ws[1].Value != nil || ws[1].Device != dev || !ws[1].Trainable {
				t.Fatal("expected FC weight (1) to be nil, be on the component device and be trainable")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: 3}) after Forward([4,8] ones) | Weights() | returns 2 initialized trainable weights pointing to Weight and Bias", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 3,
				Device:  dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Ones([]int{4, 8}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			ws := c.Weights()
			if len(ws) != 2 {
				t.Fatalf("expected FC to have (2) weights: got (%d)", len(ws))
			}

			if *ws[0].Value == nil || ws[0].Value != &c.Weight || ws[0].Device != dev || !ws[0].Trainable {
				t.Fatal("expected FC weight (0) to be non-nil, point to 'Weight', be on the component device and be trainable")
			}
			if *ws[1].Value == nil || ws[1].Value != &c.Bias || ws[1].Device != dev || !ws[1].Trainable {
				t.Fatal("expected FC weight (1) to be non-nil, point to 'Bias', be on the component device and be trainable")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: 3}) with pre-initialized Weight and Bias | Forward([4,8] ones) | does not replace Weight and Bias", func(t *testing.T) {
			// ----- given -----
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 3,
				Device:  dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			w, err := tensor.Ones([]int{8, 3}, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			b, err := tensor.Ones([]int{3}, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			c.Weight = w
			c.Bias = b

			// ----- when -----
			x, err := tensor.Ones([]int{4, 8}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			ws := c.Weights()
			if len(ws) != 2 {
				t.Fatalf("expected FC to have (2) weights: got (%d)", len(ws))
			}

			if *ws[0].Value != w || ws[0].Value != &c.Weight || ws[0].Device != dev || !ws[0].Trainable {
				t.Fatal("expected FC weight (0) to stay the same, point to 'Weight', be on the component device and be trainable")
			}
			if *ws[1].Value != b || ws[1].Value != &c.Bias || ws[1].Device != dev || !ws[1].Trainable {
				t.Fatal("expected FC weight (1) to stay the same, point to 'Bias', be on the component device and be trainable")
			}
		})

		// ============================== extra functionalities ==============================

		t.Run("large [1,2^20] tensor filled with 2 | FC{Outputs: 1} with Weight=3, Bias=1 Forward | returns Full([1,1], 6*2^20+1)", func(t *testing.T) {
			n := 1 << 20

			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 1,
				Initializers: map[string]layers.Initializer{
					"Weight": initializers.NewFull(&initializers.FullConfig{Value: 3.}),
					"Bias":   initializers.NewFull(&initializers.FullConfig{Value: 1.}),
				},
				Device: dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Full([]int{1, n}, 2., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{1, 1}, 6.*float64(n)+1., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("small [1,1] tensor filled with 2 | FC{Outputs: 2^20} with Weight=3, Bias=1 Forward | returns Full([1,2^20], 7)", func(t *testing.T) {
			n := 1 << 20

			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: n,
				Initializers: map[string]layers.Initializer{
					"Weight": initializers.NewFull(&initializers.FullConfig{Value: 3.}),
					"Bias":   initializers.NewFull(&initializers.FullConfig{Value: 1.}),
				},
				Device: dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Full([]int{1, 1}, 2., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{1, n}, 7., &tensor.Config{Device: dev})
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

		t.Run("NewFC(conf{Outputs: 1}) | conf.Outputs = 2 then Forward([[1,2],[4,8]]) | returns same output as before config change", func(t *testing.T) {
			conf := &layers.FCConfig{
				Outputs: 1,
				Initializers: map[string]layers.Initializer{
					"Weight": initializers.NewFull(&initializers.FullConfig{Value: 3.}),
					"Bias":   initializers.NewFull(&initializers.FullConfig{Value: 1.}),
				},
				Device: dev,
			}

			c, err := layers.NewFC(conf)
			if err != nil {
				t.Fatal(err)
			}

			conf.Outputs = 2

			x, err := tensor.Of([][]float64{
				{1., 2.},
				{4., 8.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([][]float64{
				{10.},
				{37.},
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

		t.Run("NewFC(conf{Initializers: Weight=3, Bias=1}) | conf.Initializers[\"Weight\"] = Full(5) then Forward([[1,2],[4,8]]) | returns same output as before config change", func(t *testing.T) {
			conf := &layers.FCConfig{
				Outputs: 1,
				Initializers: map[string]layers.Initializer{
					"Weight": initializers.NewFull(&initializers.FullConfig{Value: 3.}),
					"Bias":   initializers.NewFull(&initializers.FullConfig{Value: 1.}),
				},
				Device: dev,
			}

			c, err := layers.NewFC(conf)
			if err != nil {
				t.Fatal(err)
			}

			conf.Initializers["Weight"] = initializers.NewFull(&initializers.FullConfig{Value: 5.})

			x, err := tensor.Of([][]float64{
				{1., 2.},
				{4., 8.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([][]float64{
				{10.},
				{37.},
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

		// ============================== validations ==============================

		t.Run("NewFC(nil) | returns error: expected config not to be nil", func(t *testing.T) {
			_, err := layers.NewFC(nil)
			if err == nil {
				t.Fatal("expected error because of nil input config")
			} else if err.Error() != "FC config data validation failed: expected config not to be nil" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: 0}) | returns error: expected 'Outputs' to be positive: got (0)", func(t *testing.T) {
			_, err := layers.NewFC(&layers.FCConfig{Outputs: 0})
			if err == nil {
				t.Fatal("expected error because of non-positive 'Outputs'")
			} else if err.Error() != "FC config data validation failed: expected 'Outputs' to be positive: got (0)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: -1}) | returns error: expected 'Outputs' to be positive: got (-1)", func(t *testing.T) {
			_, err := layers.NewFC(&layers.FCConfig{Outputs: -1})
			if err == nil {
				t.Fatal("expected error because of non-positive 'Outputs'")
			} else if err.Error() != "FC config data validation failed: expected 'Outputs' to be positive: got (-1)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: 1}) | Forward() | returns error: expected exactly one input tensor: got (0)", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 1,
				Device:  dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward()
			if err == nil {
				t.Fatal("expected error because of not receiving one input tensor")
			} else if err.Error() != "FC input data validation failed: expected exactly one input tensor: got (0)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: 1}) | Forward(x, x) | returns error: expected exactly one input tensor: got (2)", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 1,
				Device:  dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Zeros([]int{1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x, x)
			if err == nil {
				t.Fatal("expected error because of not receiving one input tensor")
			} else if err.Error() != "FC input data validation failed: expected exactly one input tensor: got (2)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: 1}) | Forward([1] zeros) | returns error: expected input tensor to have exactly two dimensions (batch, data): got (1)", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 1,
				Device:  dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Zeros([]int{1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x)
			if err == nil {
				t.Fatal("expected error because of tensor having more/less than two dimensions")
			} else if err.Error() != "FC input data validation failed: expected input tensor to have exactly two dimensions (batch, data): got (1)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: 1}) | Forward([1,1,1] zeros) | returns error: expected input tensor to have exactly two dimensions (batch, data): got (3)", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 1,
				Device:  dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Zeros([]int{1, 1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x)
			if err == nil {
				t.Fatal("expected error because of tensor having more/less than two dimensions")
			} else if err.Error() != "FC input data validation failed: expected input tensor to have exactly two dimensions (batch, data): got (3)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: 1}) with Weight initializer returning 1D tensor | Forward([1,1] zeros) | returns error: expected 'Weight' parameter to have exactly two dimensions", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 1,
				Initializers: map[string]layers.Initializer{
					"Weight": new(oneDInitializer),
				},
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Zeros([]int{1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x)
			if err == nil {
				t.Fatal("expected error because of weight initialized with wrong number of dimensions")
			} else if err.Error() != "FC weight initialization failed: expected 'Weight' parameter to have exactly two dimensions" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: 1}) with Weight initializer returning 3D tensor | Forward([1,1] zeros) | returns error: expected 'Weight' parameter to have exactly two dimensions", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 1,
				Initializers: map[string]layers.Initializer{
					"Weight": new(threeDInitializer),
				},
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Zeros([]int{1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x)
			if err == nil {
				t.Fatal("expected error because of weight initialized with wrong number of dimensions")
			} else if err.Error() != "FC weight initialization failed: expected 'Weight' parameter to have exactly two dimensions" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: 1}) with Bias initializer returning 0D tensor | Forward([1,1] zeros) | returns error: expected 'Bias' parameter to have exactly one dimension", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 1,
				Initializers: map[string]layers.Initializer{
					"Bias": new(zeroDInitializer),
				},
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Zeros([]int{1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x)
			if err == nil {
				t.Fatal("expected error because of weights initialized with more/less than one dimension")
			} else if err.Error() != "FC weight initialization failed: expected 'Bias' parameter to have exactly one dimension" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: 1}) with Bias initializer returning 2D tensor | Forward([1,1] zeros) | returns error: expected 'Bias' parameter to have exactly one dimension", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 1,
				Initializers: map[string]layers.Initializer{
					"Bias": new(twoDInitializer),
				},
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Zeros([]int{1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x)
			if err == nil {
				t.Fatal("expected error because of weights initialized with more/less than one dimension")
			} else if err.Error() != "FC weight initialization failed: expected 'Bias' parameter to have exactly one dimension" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: 1}) with Weight initializer returning wrong row size | Forward([1,1] zeros) | returns error: expected 'Weight' parameter row size to match the input size: (2) != (1)", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 1,
				Initializers: map[string]layers.Initializer{
					"Weight": new(wrong2DInitializer),
				},
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Zeros([]int{1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x)
			if err == nil {
				t.Fatal("expected error because of weight initialized with wrong row size")
			} else if err.Error() != "FC weight initialization failed: expected 'Weight' parameter row size to match the input size: (2) != (1)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: 1}) with Weight initializer returning wrong column size | Forward([1,1] zeros) | returns error: expected 'Weight' parameter column size to match the output size: (2) != (1)", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 1,
				Initializers: map[string]layers.Initializer{
					"Weight": new(wrongColumn2DInitializer),
				},
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Zeros([]int{1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x)
			if err == nil {
				t.Fatal("expected error because of weight initialized with wrong column size")
			} else if err.Error() != "FC weight initialization failed: expected 'Weight' parameter column size to match the output size: (2) != (1)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: 1}) with Bias initializer returning wrong size | Forward([1,1] zeros) | returns error: expected 'Bias' parameter size to match the output size: (2) != (1)", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 1,
				Initializers: map[string]layers.Initializer{
					"Bias": new(wrong1DInitializer),
				},
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Zeros([]int{1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x)
			if err == nil {
				t.Fatal("expected error because of weights initialized with wrong size")
			} else if err.Error() != "FC weight initialization failed: expected 'Bias' parameter size to match the output size: (2) != (1)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewFC(&FCConfig{Outputs: 1}) after Forward([1,1] zeros) | Forward([1,2] zeros) | returns error: expected dimension (1) of first tensor to be equal to dimension (0) of second tensor for matrix multiplication: (2) != (1)", func(t *testing.T) {
			c, err := layers.NewFC(&layers.FCConfig{
				Outputs: 1,
				Device:  dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Zeros([]int{1, 1}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			x, err = tensor.Zeros([]int{1, 2}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x)
			if err == nil {
				t.Fatal("expected error because of input size not matching the weight row size")
			} else if err.Error() != "FC forward failed: MatMul tensors' dimension validation failed: expected dimension (1) of first tensor to be equal to dimension (0) of second tensor for matrix multiplication: (2) != (1)" {
				t.Fatal("unexpected error message returned")
			}
		})
	})

	tensor.RunTestLogicCrossDevice(func(d1 tensor.Device, d2 tensor.Device) {

		// ============================== side effects ==============================

		t.Run("NewFC(conf{Device: d1}) | conf.Device = d2 then Forward([[1,2],[4,8]] on d1) | returns same output as before config change", func(t *testing.T) {
			conf := &layers.FCConfig{
				Outputs: 1,
				Initializers: map[string]layers.Initializer{
					"Weight": initializers.NewFull(&initializers.FullConfig{Value: 3.}),
					"Bias":   initializers.NewFull(&initializers.FullConfig{Value: 1.}),
				},
				Device: d1,
			}

			c, err := layers.NewFC(conf)
			if err != nil {
				t.Fatal(err)
			}

			conf.Device = d2

			x, err := tensor.Of([][]float64{
				{1., 2.},
				{4., 8.},
			}, &tensor.Config{Device: d1})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([][]float64{
				{10.},
				{37.},
			}, &tensor.Config{Device: d1})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})
	})
}

/* ----- helpers ----- */

type seqInitializer struct{}
type zeroDInitializer struct{}
type oneDInitializer struct{}
type twoDInitializer struct{}
type threeDInitializer struct{}
type wrong1DInitializer struct{}
type wrong2DInitializer struct{}
type wrongColumn2DInitializer struct{}

func (c *seqInitializer) Init(shape []int, device tensor.Device) (x tensor.Tensor, err error) {
	switch len(shape) {
	case 1:
		v := 1.
		data := make([]float64, shape[0])
		for i := range data {
			data[i] = v
			v++
		}

		return tensor.Of(data, &tensor.Config{Device: device})

	case 2:
		v := 1.
		data := make([][]float64, shape[0])
		for i := range data {
			data[i] = make([]float64, shape[1])
			for j := range data[i] {
				data[i][j] = v
				v++
			}
		}

		return tensor.Of(data, &tensor.Config{Device: device})

	default:
		panic("unsupported sequence initializer")
	}
}

func (c *zeroDInitializer) Init(shape []int, device tensor.Device) (x tensor.Tensor, err error) {
	return tensor.Zeros(nil, nil)
}

func (c *oneDInitializer) Init(shape []int, device tensor.Device) (x tensor.Tensor, err error) {
	return tensor.Zeros([]int{1}, nil)
}

func (c *twoDInitializer) Init(shape []int, device tensor.Device) (x tensor.Tensor, err error) {
	return tensor.Zeros([]int{1, 1}, nil)
}

func (c *threeDInitializer) Init(shape []int, device tensor.Device) (x tensor.Tensor, err error) {
	return tensor.Zeros([]int{1, 1, 1}, nil)
}

func (c *wrong1DInitializer) Init(shape []int, device tensor.Device) (x tensor.Tensor, err error) {
	return tensor.Zeros([]int{shape[0] + 1}, nil)
}

func (c *wrong2DInitializer) Init(shape []int, device tensor.Device) (x tensor.Tensor, err error) {
	return tensor.Zeros([]int{shape[0] + 1, shape[1]}, nil)
}

func (c *wrongColumn2DInitializer) Init(shape []int, device tensor.Device) (x tensor.Tensor, err error) {
	return tensor.Zeros([]int{shape[0], shape[1] + 1}, nil)
}

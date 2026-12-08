package layers_test

import (
	"testing"

	"github.com/sahandsafizadeh/qeep/component/layers"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestBatchNorm(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("NewBatchNorm(&BatchNormConfig{Eps: 1e-10}) | Forward([[3]]) without grad track | returns value near 3", func(t *testing.T) {
			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Eps:    1e-10,
				Device: dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{{3.}}, &tensor.Config{
				Device:    dev,
				GradTrack: false,
			})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Of([][]float64{{2.9998}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Of([][]float64{{3.}}, &tensor.Config{Device: dev})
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

		t.Run("NewBatchNorm(&BatchNormConfig{Eps: 1e-10}) | Forward([[3]]) with grad track | returns value near 0", func(t *testing.T) {
			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Eps:    1e-10,
				Device: dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{{3.}}, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Of([][]float64{{-0.0001}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Of([][]float64{{0.0001}}, &tensor.Config{Device: dev})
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

		t.Run("NewBatchNorm(&BatchNormConfig{Momentum: 0.5, Eps: 0.5}) | Forward([[3,1,2]]) with grad track | returns values near 0", func(t *testing.T) {
			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Momentum: 0.5,
				Eps:      0.5,
				Device:   dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{{3., 1., 2.}}, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Of([][]float64{{-0.0001, -0.0001, -0.0001}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Of([][]float64{{0.0001, 0.0001, 0.0001}}, &tensor.Config{Device: dev})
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

		t.Run("NewBatchNorm(&BatchNormConfig{Momentum: 0.5, Eps: 0.5}) after tracked Forward([[3,1,2]]) | Forward([[3,1,2]]) without grad track | returns values normalized by running stats", func(t *testing.T) {
			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Momentum: 0.5,
				Eps:      0.5,
				Device:   dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			// tracked pass to update running stat
			xinit, err := tensor.Of([][]float64{{3., 1., 2.}}, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			_, err = c.Forward(xinit)
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{{3., 1., 2.}}, &tensor.Config{
				Device:    dev,
				GradTrack: false,
			})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Of([][]float64{{1.4999, 0.4999, 0.9998}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Of([][]float64{{1.5001, 0.5001, 1.0001}}, &tensor.Config{Device: dev})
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

		t.Run("NewBatchNorm(&BatchNormConfig{Momentum: 0.5, Eps: 1e-10}) | Forward([3,4] distinct values) with grad track | returns values normalized across batch", func(t *testing.T) {
			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Momentum: 0.5,
				Eps:      1e-10,
				Device:   dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{
				{3., 0., 1., 2.},
				{1., 0., 2., 3.},
				{2., 0., 3., 1.},
			}, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Of([][]float64{
				{0.9998, -0.0001, -1.0001, -0.0001},
				{-1.0001, -0.0001, -0.0001, 0.9998},
				{-0.0001, -0.0001, 0.9998, -1.0001},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Of([][]float64{
				{1.001, 0.0001, -0.9998, 0.0001},
				{-0.9998, 0.0001, 0.0001, 1.0001},
				{0.0001, 0.0001, 1.0001, -0.9998},
			}, &tensor.Config{Device: dev})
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

		t.Run("NewBatchNorm(&BatchNormConfig{Momentum: 0.5, Eps: 1e-10}) | Forward([2,4] distinct values) with grad track | returns values near 0 or ±0.707", func(t *testing.T) {
			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Momentum: 0.5,
				Eps:      1e-10,
				Device:   dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{
				{6., 0., 2., 4.},
				{2., 0., 4., 6.},
			}, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Of([][]float64{
				{0.7070, -0.0001, -0.7072, -0.7072},
				{-0.7072, -0.0001, 0.7070, 0.7070},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Of([][]float64{
				{0.7072, 0.0001, -0.7070, -0.7070},
				{-0.7070, 0.0001, 0.7072, 0.7072},
			}, &tensor.Config{Device: dev})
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

		t.Run("NewBatchNorm(&BatchNormConfig{Momentum: 0.5, Eps: 1e-10}) after tracked Forward([3,4]) then tracked Forward([2,4]) | Forward([[0,0,0,0]]) without grad track | returns values normalized by running stats", func(t *testing.T) {
			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Momentum: 0.5,
				Eps:      1e-10,
				Device:   dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			// tracked pass to update running stat
			xinit1, err := tensor.Of([][]float64{
				{3., 0., 1., 2.},
				{1., 0., 2., 3.},
				{2., 0., 3., 1.},
			}, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			_, err = c.Forward(xinit1)
			if err != nil {
				t.Fatal(err)
			}

			// tracked pass to update running stats
			xinit2, err := tensor.Of([][]float64{
				{6., 0., 2., 4.},
				{2., 0., 4., 6.},
			}, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			_, err = c.Forward(xinit2)
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{
				{0., 0., 0., 0.},
			}, &tensor.Config{
				Device:    dev,
				GradTrack: false,
			})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Of([][]float64{
				{-1.1786, -0.0001, -1.6330, -2.4495},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Of([][]float64{
				{-1.1785, 0.0001, -1.6329, -2.4494},
			}, &tensor.Config{Device: dev})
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

		t.Run("NewBatchNorm(&BatchNormConfig{Momentum: 0.5, Eps: 1e-10}) | Forward([2,3,4] distinct values) with grad track | returns values normalized across batch and spatial dims", func(t *testing.T) {
			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Momentum: 0.5,
				Eps:      1e-10,
				Device:   dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][][]float64{
				{
					{3., 0., 1., 2.},
					{1., 0., 2., 3.},
					{2., 0., 3., 1.},
				},
				{
					{3., 0., 1., 2.},
					{1., 0., 2., 3.},
					{2., 0., 3., 1.},
				},
			}, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Of([][][]float64{
				{
					{1.1179, -0.0001, -1.1181, -0.0001},
					{-1.1181, -0.0001, -0.0001, 1.1179},
					{-0.0001, -0.0001, 1.1179, -1.1181},
				},
				{
					{1.1179, -0.0001, -1.1181, -0.0001},
					{-1.1181, -0.0001, -0.0001, 1.1179},
					{-0.0001, -0.0001, 1.1179, -1.1181},
				},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Of([][][]float64{
				{
					{1.1181, 0.0001, -1.1179, 0.0001},
					{-1.1179, 0.0001, 0.0001, 1.1181},
					{0.0001, 0.0001, 1.1181, -1.1179},
				},
				{
					{1.1181, 0.0001, -1.1179, 0.0001},
					{-1.1179, 0.0001, 0.0001, 1.1181},
					{0.0001, 0.0001, 1.1181, -1.1179},
				},
			}, &tensor.Config{Device: dev})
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

		t.Run("NewBatchNorm(&BatchNormConfig{Momentum: 0.5, Eps: 1e-10}) after tracked Forward([2,3,4]) | Forward([[[0,0,0,0]]]) without grad track | returns values normalized by running stats", func(t *testing.T) {
			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Momentum: 0.5,
				Eps:      1e-10,
				Device:   dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			// tracked pass to update running stats
			xinit, err := tensor.Of([][][]float64{
				{
					{3., 0., 1., 2.},
					{1., 0., 2., 3.},
					{2., 0., 3., 1.},
				},
				{
					{3., 0., 1., 2.},
					{1., 0., 2., 3.},
					{2., 0., 3., 1.},
				},
			}, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			_, err = c.Forward(xinit)
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][][]float64{
				{{0., 0., 0., 0.}},
			}, &tensor.Config{
				Device:    dev,
				GradTrack: false,
			})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Of([][][]float64{
				{{-1.0541, -0.0001, -1.0541, -1.0541}},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Of([][][]float64{
				{{-1.0539, 0.0001, -1.0539, -1.0539}},
			}, &tensor.Config{Device: dev})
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

		t.Run("NewBatchNorm(&BatchNormConfig{Momentum: 0.5, Eps: 1e-10}) | Forward([8,32,32,3] ones) with grad track | returns values near 0", func(t *testing.T) {
			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Momentum: 0.5,
				Eps:      1e-10,
				Device:   dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Ones([]int{8, 32, 32, 3}, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Full([]int{8, 32, 32, 3}, -0.0001, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Full([]int{8, 32, 32, 3}, 0.0001, &tensor.Config{Device: dev})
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

		t.Run("NewBatchNorm(&BatchNormConfig{Momentum: 0.5, Eps: 1e-10}) after tracked Forward([8,32,32,3] ones) | Forward([1,32,32,3] zeros) without grad track | returns values near -0.707", func(t *testing.T) {
			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Momentum: 0.5,
				Eps:      1e-10,
				Device:   dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			// tracked pass to update running stats
			xinit, err := tensor.Ones([]int{8, 32, 32, 3}, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			_, err = c.Forward(xinit)
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Zeros([]int{1, 32, 32, 3}, &tensor.Config{
				Device:    dev,
				GradTrack: false,
			})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Full([]int{1, 32, 32, 3}, -0.7072, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Full([]int{1, 32, 32, 3}, -0.7070, &tensor.Config{Device: dev})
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

		t.Run("NewBatchNorm(nil) after tracked Forward([[99,199],[101,201]]) | Forward([[101,202]]) without grad track | returns values normalized by running stats with default Momentum, Eps and Device", func(t *testing.T) {
			c, err := layers.NewBatchNorm(nil)
			if err != nil {
				t.Fatal(err)
			}

			// tracked pass to update running stat
			xinit, err := tensor.Of([][]float64{
				{99., 199.},
				{101., 201.},
			}, &tensor.Config{
				Device:    tensor.CPU,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			_, err = c.Forward(xinit)
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{{101., 202.}}, &tensor.Config{
				Device:    tensor.CPU,
				GradTrack: false,
			})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Of([][]float64{{99.4544, 198.9089}}, &tensor.Config{Device: tensor.CPU})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Of([][]float64{{99.4546, 198.9091}}, &tensor.Config{Device: tensor.CPU})
			if err != nil {
				t.Fatal(err)
			}

			if p, err := y.Gt(hl); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected test output to be in range")
			}
			if p, err := y.Lt(hu); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected test output to be in range")
			}
		})

		t.Run("NewBatchNorm(&BatchNormConfig{}) after tracked Forward([[99,199],[101,201]]) | Forward([[101,202]]) without grad track | returns values normalized by running stats with default Momentum, Eps and Device", func(t *testing.T) {
			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{})
			if err != nil {
				t.Fatal(err)
			}

			// tracked pass to update running stat
			xinit, err := tensor.Of([][]float64{
				{99., 199.},
				{101., 201.},
			}, &tensor.Config{
				Device:    tensor.CPU,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			_, err = c.Forward(xinit)
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{{101., 202.}}, &tensor.Config{
				Device:    tensor.CPU,
				GradTrack: false,
			})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Of([][]float64{{99.4544, 198.9089}}, &tensor.Config{Device: tensor.CPU})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Of([][]float64{{99.4546, 198.9091}}, &tensor.Config{Device: tensor.CPU})
			if err != nil {
				t.Fatal(err)
			}

			if p, err := y.Gt(hl); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected test output to be in range")
			}
			if p, err := y.Lt(hu); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected test output to be in range")
			}
		})

		t.Run("NewBatchNorm(&BatchNormConfig{Momentum: 0.5, Eps: 1e-10}) before any Forward | Weights() | returns 4 nil weights with only first 2 trainable", func(t *testing.T) {
			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Momentum: 0.5,
				Eps:      1e-10,
				Device:   dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			ws := c.Weights()
			if len(ws) != 4 {
				t.Fatalf("expected BatchNorm to have (4) weights: got (%d)", len(ws))
			}

			if *ws[0].Value != nil || ws[0].Device != dev || !ws[0].Trainable {
				t.Fatal("expected BatchNorm weight (0) to be nil, be on the component device and be trainable")
			}
			if *ws[1].Value != nil || ws[1].Device != dev || !ws[1].Trainable {
				t.Fatal("expected BatchNorm weight (1) to be nil, be on the component device and be trainable")
			}
			if *ws[2].Value != nil || ws[2].Device != dev || ws[2].Trainable {
				t.Fatal("expected BatchNorm weight (2) to be nil, be on the component device and be non-trainable")
			}
			if *ws[3].Value != nil || ws[3].Device != dev || ws[3].Trainable {
				t.Fatal("expected BatchNorm weight (3) to be nil, be on the component device and be non-trainable")
			}
		})

		t.Run("NewBatchNorm(&BatchNormConfig{Momentum: 0.5, Eps: 1e-10}) after Forward([4,8,8] ones) | Weights() | returns 4 initialized weights pointing to Beta, Gamma, MovingMean, MovingVar", func(t *testing.T) {
			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Momentum: 0.5,
				Eps:      1e-10,
				Device:   dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Ones([]int{4, 8, 8}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			_, err = c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			ws := c.Weights()
			if len(ws) != 4 {
				t.Fatalf("expected BatchNorm to have (4) weights: got (%d)", len(ws))
			}

			if *ws[0].Value == nil || ws[0].Value != &c.Beta || ws[0].Device != dev || !ws[0].Trainable {
				t.Fatal("expected BatchNorm weight (0) to be non-nil, point to 'Beta', be on the component device and be trainable")
			}
			if *ws[1].Value == nil || ws[1].Value != &c.Gamma || ws[1].Device != dev || !ws[1].Trainable {
				t.Fatal("expected BatchNorm weight (1) to be non-nil, point to 'Gamma', be on the component device and be trainable")
			}
			if *ws[2].Value == nil || ws[2].Value != &c.MovingMean || ws[2].Device != dev || ws[2].Trainable {
				t.Fatal("expected BatchNorm weight (2) to be non-nil, point to 'MovingMean', be on the component device and be non-trainable")
			}
			if *ws[3].Value == nil || ws[3].Value != &c.MovingVar || ws[3].Device != dev || ws[3].Trainable {
				t.Fatal("expected BatchNorm weight (3) to be non-nil, point to 'MovingVar', be on the component device and be non-trainable")
			}
		})

		t.Run("NewBatchNorm(&BatchNormConfig{Momentum: 0.5, Eps: 1e-10}) with pre-initialized weights | Forward([4,8,8] ones) without grad track | does not replace any weight", func(t *testing.T) {
			// ----- given -----
			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Momentum: 0.5,
				Eps:      1e-10,
				Device:   dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			b, err := tensor.Ones(nil, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			g, err := tensor.Ones(nil, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			mm, err := tensor.Ones(nil, &tensor.Config{
				Device:    dev,
				GradTrack: false,
			})
			if err != nil {
				t.Fatal(err)
			}
			mv, err := tensor.Ones(nil, &tensor.Config{
				Device:    dev,
				GradTrack: false,
			})
			if err != nil {
				t.Fatal(err)
			}

			c.Beta = b
			c.Gamma = g
			c.MovingMean = mm
			c.MovingVar = mv

			// ----- when -----
			x, err := tensor.Ones([]int{4, 8, 8}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			_, err = c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			ws := c.Weights()
			if len(ws) != 4 {
				t.Fatalf("expected BatchNorm to have (4) weights: got (%d)", len(ws))
			}

			if *ws[0].Value != b || ws[0].Value != &c.Beta || ws[0].Device != dev || !ws[0].Trainable {
				t.Fatal("expected BatchNorm weight (0) to stay the same, point to 'Beta', be on the component device and be trainable")
			}
			if *ws[1].Value != g || ws[1].Value != &c.Gamma || ws[1].Device != dev || !ws[1].Trainable {
				t.Fatal("expected BatchNorm weight (1) to stay the same, point to 'Gamma', be on the component device and be trainable")
			}
			if *ws[2].Value != mm || ws[2].Value != &c.MovingMean || ws[2].Device != dev || ws[2].Trainable {
				t.Fatal("expected BatchNorm weight (2) to stay the same, point to 'MovingMean', be on the component device and be non-trainable")
			}
			if *ws[3].Value != mv || ws[3].Value != &c.MovingVar || ws[3].Device != dev || ws[3].Trainable {
				t.Fatal("expected BatchNorm weight (3) to stay the same, point to 'MovingVar', be on the component device and be non-trainable")
			}
		})

		t.Run("NewBatchNorm(&BatchNormConfig{Momentum: 0.5, Eps: 1e-10}) with pre-initialized weights | Forward([4,8,8] ones) with grad track | does not replace Beta and Gamma but replaces MovingMean and MovingVar", func(t *testing.T) {
			// ----- given -----
			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Momentum: 0.5,
				Eps:      1e-10,
				Device:   dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			b, err := tensor.Ones(nil, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			g, err := tensor.Ones(nil, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			mm, err := tensor.Ones(nil, &tensor.Config{
				Device:    dev,
				GradTrack: false,
			})
			if err != nil {
				t.Fatal(err)
			}
			mv, err := tensor.Ones(nil, &tensor.Config{
				Device:    dev,
				GradTrack: false,
			})
			if err != nil {
				t.Fatal(err)
			}

			c.Beta = b
			c.Gamma = g
			c.MovingMean = mm
			c.MovingVar = mv

			// ----- when -----
			x, err := tensor.Ones([]int{4, 8, 8}, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			_, err = c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			ws := c.Weights()
			if len(ws) != 4 {
				t.Fatalf("expected BatchNorm to have (4) weights: got (%d)", len(ws))
			}

			if *ws[0].Value != b || ws[0].Value != &c.Beta || ws[0].Device != dev || !ws[0].Trainable {
				t.Fatal("expected BatchNorm weight (0) to stay the same, point to 'Beta', be on the component device and be trainable")
			}
			if *ws[1].Value != g || ws[1].Value != &c.Gamma || ws[1].Device != dev || !ws[1].Trainable {
				t.Fatal("expected BatchNorm weight (1) to stay the same, point to 'Gamma', be on the component device and be trainable")
			}
			if *ws[2].Value == mm || ws[2].Value != &c.MovingMean || ws[2].Device != dev || ws[2].Trainable {
				t.Fatal("expected BatchNorm weight (2) to change, point to 'MovingMean', be on the component device and be non-trainable")
			}
			if *ws[3].Value == mv || ws[3].Value != &c.MovingVar || ws[3].Device != dev || ws[3].Trainable {
				t.Fatal("expected BatchNorm weight (3) to change, point to 'MovingVar', be on the component device and be non-trainable")
			}
		})

		// ============================== extra functionalities ==============================

		t.Run("large [2^20,1] tensor filled with 5 | BatchNorm{Momentum: 0.5, Eps: 1} Forward with grad track | returns Full([2^20,1], 0)", func(t *testing.T) {
			n := 1 << 20

			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Momentum: 0.5,
				Eps:      1.,
				Device:   dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Full([]int{n, 1}, 5., &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{n, 1}, 0., &tensor.Config{Device: dev})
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

		t.Run("NewBatchNorm(conf{Momentum: 0.5, Eps: 0.5}) | conf.Momentum = 0.9 then tracked Forward([[2,4],[2,4]]) and untracked Forward([[2,4],[8,16]]) | returns same output as before config change", func(t *testing.T) {
			conf := &layers.BatchNormConfig{
				Momentum: 0.5,
				Eps:      0.5,
				Device:   dev,
			}

			c, err := layers.NewBatchNorm(conf)
			if err != nil {
				t.Fatal(err)
			}

			conf.Momentum = 0.9

			xinit, err := tensor.Of([][]float64{
				{2., 4.},
				{2., 4.},
			}, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(xinit)
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{
				{2., 4.},
				{8., 16.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([][]float64{
				{1., 2.},
				{7., 14.},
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

		t.Run("NewBatchNorm(conf{Eps: 3}) | conf.Eps = 15 then Forward([[2,4],[8,16]]) without grad track | returns same output as before config change", func(t *testing.T) {
			conf := &layers.BatchNormConfig{
				Momentum: 0.5,
				Eps:      3.,
				Device:   dev,
			}

			c, err := layers.NewBatchNorm(conf)
			if err != nil {
				t.Fatal(err)
			}

			conf.Eps = 15.

			x, err := tensor.Of([][]float64{
				{2., 4.},
				{8., 16.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([][]float64{
				{1., 2.},
				{4., 8.},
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

		t.Run("NewBatchNorm(&BatchNormConfig{Momentum: -0.01}) | returns error: expected 'Momentum' to be positive: got (-0.010000)", func(t *testing.T) {
			_, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Momentum: -0.01,
			})
			if err == nil {
				t.Fatal("expected error because of negative 'Momentum'")
			} else if err.Error() != "BatchNorm config data validation failed: expected 'Momentum' to be positive: got (-0.010000)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewBatchNorm(&BatchNormConfig{Eps: -0.001}) | returns error: expected 'Eps' to be positive: got (-0.001000)", func(t *testing.T) {
			_, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Momentum: 0,
				Eps:      -0.001,
			})
			if err == nil {
				t.Fatal("expected error because of non-positive 'Eps'")
			} else if err.Error() != "BatchNorm config data validation failed: expected 'Eps' to be positive: got (-0.001000)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewBatchNorm(&BatchNormConfig{default Momentum, Eps and Device}) | Forward() | returns error: expected exactly one input tensor: got (0)", func(t *testing.T) {
			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Momentum: layers.BatchNormDefaultMomentum,
				Eps:      layers.BatchNormDefaultEps,
			})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward()
			if err == nil {
				t.Fatal("expected error because of not receiving one input tensor")
			} else if err.Error() != "BatchNorm input data validation failed: expected exactly one input tensor: got (0)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewBatchNorm(&BatchNormConfig{default Momentum, Eps and Device}) | Forward(x, x) | returns error: expected exactly one input tensor: got (2)", func(t *testing.T) {
			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Momentum: layers.BatchNormDefaultMomentum,
				Eps:      layers.BatchNormDefaultEps,
			})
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
			} else if err.Error() != "BatchNorm input data validation failed: expected exactly one input tensor: got (2)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewBatchNorm(&BatchNormConfig{default Momentum, Eps and Device}) | Forward(scalar) | returns error: expected input tensor to have at least two dimensions (batch, ..., feature): got (0)", func(t *testing.T) {
			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Momentum: layers.BatchNormDefaultMomentum,
				Eps:      layers.BatchNormDefaultEps,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Zeros(nil, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x)
			if err == nil {
				t.Fatal("expected error because of scalar input")
			} else if err.Error() != "BatchNorm input data validation failed: expected input tensor to have at least two dimensions (batch, ..., feature): got (0)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewBatchNorm(&BatchNormConfig{default Momentum, Eps and Device}) | Forward([4] zeros) | returns error: expected input tensor to have at least two dimensions (batch, ..., feature): got (1)", func(t *testing.T) {
			c, err := layers.NewBatchNorm(&layers.BatchNormConfig{
				Momentum: layers.BatchNormDefaultMomentum,
				Eps:      layers.BatchNormDefaultEps,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Zeros([]int{4}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward(x)
			if err == nil {
				t.Fatal("expected error because of 1D input")
			} else if err.Error() != "BatchNorm input data validation failed: expected input tensor to have at least two dimensions (batch, ..., feature): got (1)" {
				t.Fatal("unexpected error message returned")
			}
		})
	})

	tensor.RunTestLogicCrossDevice(func(d1 tensor.Device, d2 tensor.Device) {

		// ============================== side effects ==============================

		t.Run("NewBatchNorm(conf{Device: d1}) | conf.Device = d2 then Forward([[2,4],[8,16]] on d1) without grad track | returns same output as before config change", func(t *testing.T) {
			conf := &layers.BatchNormConfig{
				Momentum: 0.5,
				Eps:      3.,
				Device:   d1,
			}

			c, err := layers.NewBatchNorm(conf)
			if err != nil {
				t.Fatal(err)
			}

			conf.Device = d2

			x, err := tensor.Of([][]float64{
				{2., 4.},
				{8., 16.},
			}, &tensor.Config{Device: d1})
			if err != nil {
				t.Fatal(err)
			}

			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Of([][]float64{
				{1., 2.},
				{4., 8.},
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

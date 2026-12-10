package optimizers_test

import (
	"testing"

	"github.com/sahandsafizadeh/qeep/component/optimizers"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestAdamW(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("AdamW lr=2 wd=1 beta1=0.5 beta2=0.75 eps=100, 32x32 tensor x=2 | 3 consecutive update steps with grad 100 | x oscillates: 2→-3→2→-3", func(t *testing.T) {
			c, err := optimizers.NewAdamW(&optimizers.AdamWConfig{
				LearningRate: 2.,
				WeightDecay:  1.,
				Beta1:        0.5,
				Beta2:        0.75,
				Eps:          100.,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Full([]int{32, 32}, 2., &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			// step 1: x = 2 → -3
			y := x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{32, 32}, -3., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := x.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal after step 1")
			}

			err = tensor.ResetGradient(x, true)
			if err != nil {
				t.Fatal(err)
			}

			// step 2: x = -3 → 2
			y = x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			h, err = tensor.Full([]int{32, 32}, 2., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := x.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal after step 2")
			}

			err = tensor.ResetGradient(x, true)
			if err != nil {
				t.Fatal(err)
			}

			// step 3: x = 2 → -3
			y = x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			h, err = tensor.Full([]int{32, 32}, -3., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := x.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal after step 3")
			}
		})

		t.Run("AdamW lr=2 wd=1 beta1=0.5 beta2=0.75 eps=100, 16x16 tensor x=3 | 3 consecutive update steps with grad 100 | x oscillates: 3→-4→3→-4", func(t *testing.T) {
			c, err := optimizers.NewAdamW(&optimizers.AdamWConfig{
				LearningRate: 2.,
				WeightDecay:  1.,
				Beta1:        0.5,
				Beta2:        0.75,
				Eps:          100.,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Full([]int{16, 16}, 3., &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			// step 1: x = 3 → -4
			y := x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{16, 16}, -4., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := x.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal after step 1")
			}

			err = tensor.ResetGradient(x, true)
			if err != nil {
				t.Fatal(err)
			}

			// step 2: x = -4 → 3
			y = x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			h, err = tensor.Full([]int{16, 16}, 3., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := x.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal after step 2")
			}

			err = tensor.ResetGradient(x, true)
			if err != nil {
				t.Fatal(err)
			}

			// step 3: x = 3 → -4
			y = x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			h, err = tensor.Full([]int{16, 16}, -4., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := x.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal after step 3")
			}
		})

		t.Run("AdamW nil config (defaults), scalar x=1 | 2 consecutive update steps with grad 100 | x converges: ~0.99899→~0.99798", func(t *testing.T) {
			c, err := optimizers.NewAdamW(nil)
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Full(nil, 1., &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			// step 1: x ≈ 0.99899
			y := x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Full(nil, 0.99899-1e-5, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Full(nil, 0.99899+1e-5, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if p, err := x.Gt(hl); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected output to be in range")
			}
			if p, err := x.Lt(hu); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected output to be in range")
			}

			err = tensor.ResetGradient(x, true)
			if err != nil {
				t.Fatal(err)
			}

			// step 2: x ≈ 0.99798
			y = x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err = tensor.Full(nil, 0.99798-1e-5, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err = tensor.Full(nil, 0.99798+1e-5, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if p, err := x.Gt(hl); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected output to be in range")
			}
			if p, err := x.Lt(hu); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected output to be in range")
			}
		})

		t.Run("AdamW empty config (defaults), scalar x=1 | 2 consecutive update steps with grad 100 | x converges: ~0.99899→~0.99798", func(t *testing.T) {
			c, err := optimizers.NewAdamW(&optimizers.AdamWConfig{})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Full(nil, 1., &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			// step 1: x ≈ 0.99899
			y := x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Full(nil, 0.99899-1e-5, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Full(nil, 0.99899+1e-5, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if p, err := x.Gt(hl); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected output to be in range")
			}
			if p, err := x.Lt(hu); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected output to be in range")
			}

			err = tensor.ResetGradient(x, true)
			if err != nil {
				t.Fatal(err)
			}

			// step 2: x ≈ 0.99798
			y = x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err = tensor.Full(nil, 0.99798-1e-5, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err = tensor.Full(nil, 0.99798+1e-5, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if p, err := x.Gt(hl); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected output to be in range")
			}
			if p, err := x.Lt(hu); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected output to be in range")
			}
		})

		// ============================== extra functionalities ==============================

		t.Run("AdamW lr=2 wd=1 beta1=0.5 beta2=0.75 eps=100, large [2^20,1] tensor x=2 | one update step with grad 100 | x becomes Full([2^20,1], -3)", func(t *testing.T) {
			n := 1 << 20

			c, err := optimizers.NewAdamW(&optimizers.AdamWConfig{
				LearningRate: 2.,
				WeightDecay:  1.,
				Beta1:        0.5,
				Beta2:        0.75,
				Eps:          100.,
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Full([]int{n, 1}, 2., &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			y := x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{n, 1}, -3., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := x.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		// ============================== side effects ==============================

		t.Run("NewAdamW(conf{LearningRate: 2, WeightDecay: 1, Beta1: 0.5, Beta2: 0.75, Eps: 100}), x=2 | conf.LearningRate = 5 then one update step with grad 100 | x becomes -3 as before config change", func(t *testing.T) {
			conf := &optimizers.AdamWConfig{
				LearningRate: 2.,
				WeightDecay:  1.,
				Beta1:        0.5,
				Beta2:        0.75,
				Eps:          100.,
			}

			c, err := optimizers.NewAdamW(conf)
			if err != nil {
				t.Fatal(err)
			}

			conf.LearningRate = 5.

			x, err := tensor.Full(nil, 2., &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			y := x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full(nil, -3., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := x.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewAdamW(conf{LearningRate: 2, WeightDecay: 1, Beta1: 0.5, Beta2: 0.75, Eps: 100}), x=2 | conf.WeightDecay = 3 then one update step with grad 100 | x becomes -3 as before config change", func(t *testing.T) {
			conf := &optimizers.AdamWConfig{
				LearningRate: 2.,
				WeightDecay:  1.,
				Beta1:        0.5,
				Beta2:        0.75,
				Eps:          100.,
			}

			c, err := optimizers.NewAdamW(conf)
			if err != nil {
				t.Fatal(err)
			}

			conf.WeightDecay = 3.

			x, err := tensor.Full(nil, 2., &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			y := x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full(nil, -3., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := x.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewAdamW(conf{LearningRate: 2, WeightDecay: 1, Beta1: 0.5, Beta2: 0.75, Eps: 100}), x=2 | conf.Beta1 = 0.1 then 2 update steps: grad 100 then 250 | x becomes -3 then ~1.6667 as before config change", func(t *testing.T) {
			conf := &optimizers.AdamWConfig{
				LearningRate: 2.,
				WeightDecay:  1.,
				Beta1:        0.5,
				Beta2:        0.75,
				Eps:          100.,
			}

			c, err := optimizers.NewAdamW(conf)
			if err != nil {
				t.Fatal(err)
			}

			conf.Beta1 = 0.1

			x, err := tensor.Full(nil, 2., &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			// step 1: bias correction makes the first step independent of Beta1: x = -3
			y := x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full(nil, -3., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := x.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal after step 1")
			}

			err = tensor.ResetGradient(x, true)
			if err != nil {
				t.Fatal(err)
			}

			// step 2: a different gradient makes the result depend on Beta1: x ≈ 1.6667 (a leaked Beta1=0.1 would give ≈ 1.4242)
			y = x.Scale(10.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Full(nil, 1.6667-1e-4, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Full(nil, 1.6667+1e-4, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if p, err := x.Gt(hl); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected output to be in range after step 2")
			}
			if p, err := x.Lt(hu); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected output to be in range after step 2")
			}
		})

		t.Run("NewAdamW(conf{LearningRate: 2, WeightDecay: 1, Beta1: 0.5, Beta2: 0.75, Eps: 100}), x=2 | conf.Beta2 = 0.2 then 2 update steps: grad 100 then 250 | x becomes -3 then ~1.6667 as before config change", func(t *testing.T) {
			conf := &optimizers.AdamWConfig{
				LearningRate: 2.,
				WeightDecay:  1.,
				Beta1:        0.5,
				Beta2:        0.75,
				Eps:          100.,
			}

			c, err := optimizers.NewAdamW(conf)
			if err != nil {
				t.Fatal(err)
			}

			conf.Beta2 = 0.2

			x, err := tensor.Full(nil, 2., &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			// step 1: bias correction makes the first step independent of Beta2: x = -3
			y := x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full(nil, -3., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := x.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal after step 1")
			}

			err = tensor.ResetGradient(x, true)
			if err != nil {
				t.Fatal(err)
			}

			// step 2: a different gradient makes the result depend on Beta2: x ≈ 1.6667 (a leaked Beta2=0.2 would give ≈ 1.7946)
			y = x.Scale(10.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Full(nil, 1.6667-1e-4, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Full(nil, 1.6667+1e-4, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if p, err := x.Gt(hl); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected output to be in range after step 2")
			}
			if p, err := x.Lt(hu); err != nil {
				t.Fatal(err)
			} else if p.Sum() < float64(p.NElems()) {
				t.Fatal("expected output to be in range after step 2")
			}
		})

		t.Run("NewAdamW(conf{LearningRate: 2, WeightDecay: 1, Beta1: 0.5, Beta2: 0.75, Eps: 100}), x=2 | conf.Eps = 1 then one update step with grad 100 | x becomes -3 as before config change", func(t *testing.T) {
			conf := &optimizers.AdamWConfig{
				LearningRate: 2.,
				WeightDecay:  1.,
				Beta1:        0.5,
				Beta2:        0.75,
				Eps:          100.,
			}

			c, err := optimizers.NewAdamW(conf)
			if err != nil {
				t.Fatal(err)
			}

			conf.Eps = 1.

			x, err := tensor.Full(nil, 2., &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			y := x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full(nil, -3., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := x.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		// ============================== validations ==============================

		t.Run("NewAdamW with LearningRate=-1 | returns error: non-positive LearningRate", func(t *testing.T) {
			_, err := optimizers.NewAdamW(&optimizers.AdamWConfig{
				LearningRate: -1,
			})
			if err == nil {
				t.Fatal("expected error because of non-positive 'LearningRate'")
			} else if err.Error() != "AdamW config data validation failed: expected 'LearningRate' to be positive: got (-1.000000)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewAdamW with WeightDecay=-1 | returns error: negative WeightDecay", func(t *testing.T) {
			_, err := optimizers.NewAdamW(&optimizers.AdamWConfig{
				LearningRate: 1,
				WeightDecay:  -1,
			})
			if err == nil {
				t.Fatal("expected error because of negative 'WeightDecay'")
			} else if err.Error() != "AdamW config data validation failed: expected 'WeightDecay' to be positive: got (-1.000000)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewAdamW with Beta1=-0.5 | returns error: negative Beta1", func(t *testing.T) {
			_, err := optimizers.NewAdamW(&optimizers.AdamWConfig{
				LearningRate: 10,
				WeightDecay:  0,
				Beta1:        -0.5,
			})
			if err == nil {
				t.Fatal("expected error because of negative 'Beta1'")
			} else if err.Error() != "AdamW config data validation failed: expected 'Beta1' to be positive: got (-0.500000)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewAdamW with Beta2=-0.1 | returns error: negative Beta2", func(t *testing.T) {
			_, err := optimizers.NewAdamW(&optimizers.AdamWConfig{
				LearningRate: 10,
				WeightDecay:  1,
				Beta1:        0,
				Beta2:        -0.1,
			})
			if err == nil {
				t.Fatal("expected error because of negative 'Beta2'")
			} else if err.Error() != "AdamW config data validation failed: expected 'Beta2' to be positive: got (-0.100000)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewAdamW with Eps=-1 | returns error: non-positive Eps", func(t *testing.T) {
			_, err := optimizers.NewAdamW(&optimizers.AdamWConfig{
				LearningRate: 100,
				WeightDecay:  10,
				Beta1:        1,
				Beta2:        0.5,
				Eps:          -1,
			})
			if err == nil {
				t.Fatal("expected error because of non-positive 'Eps'")
			} else if err.Error() != "AdamW config data validation failed: expected 'Eps' to be positive: got (-1.000000)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("AdamW, nil tensor | Update | returns error: nil tensor", func(t *testing.T) {
			c, err := optimizers.NewAdamW(nil)
			if err != nil {
				t.Fatal(err)
			}

			var x tensor.Tensor

			err = c.Update(&x)
			if err == nil {
				t.Fatal("expected error because of nil tensor")
			} else if err.Error() != "AdamW input data validation failed: expected optimized tensor not to be nil" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("AdamW, tensor without gradient tracking | Update | returns error: nil gradient", func(t *testing.T) {
			c, err := optimizers.NewAdamW(nil)
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Zeros(nil, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Update(&x)
			if err == nil {
				t.Fatal("expected error because of nil tensor gradient")
			} else if err.Error() != "AdamW input data validation failed: expected tensor's gradient not to be nil" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("AdamW, tracked tensor before backward pass | Update | returns error: nil gradient", func(t *testing.T) {
			c, err := optimizers.NewAdamW(nil)
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Zeros(nil, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			err = c.Update(&x)
			if err == nil {
				t.Fatal("expected error because of nil tensor gradient")
			} else if err.Error() != "AdamW input data validation failed: expected tensor's gradient not to be nil" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("AdamW, untracked tensor after backward pass | Update | returns error: nil gradient", func(t *testing.T) {
			c, err := optimizers.NewAdamW(nil)
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Zeros(nil, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			err = tensor.BackPropagate(x)
			if err != nil {
				t.Fatal(err)
			}

			err = c.Update(&x)
			if err == nil {
				t.Fatal("expected error because of nil tensor gradient")
			} else if err.Error() != "AdamW input data validation failed: expected tensor's gradient not to be nil" {
				t.Fatal("unexpected error message returned")
			}
		})
	})
}

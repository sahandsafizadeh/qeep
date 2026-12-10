package optimizers_test

import (
	"testing"

	"github.com/sahandsafizadeh/qeep/component/optimizers"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestAdam(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("Adam lr=2 beta1=0.5 beta2=0.75 eps=100, 32x32 tensor x=2 | 3 consecutive update steps with grad 100 | x decreases by 1 each step: 2→1→0→-1", func(t *testing.T) {
			c, err := optimizers.NewAdam(&optimizers.AdamConfig{
				LearningRate: 2.,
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

			// step 1: x = 2 → 1
			y := x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{32, 32}, 1., &tensor.Config{Device: dev})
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

			// step 2: x = 1 → 0
			y = x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			h, err = tensor.Full([]int{32, 32}, 0., &tensor.Config{Device: dev})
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

			// step 3: x = 0 → -1
			y = x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			h, err = tensor.Full([]int{32, 32}, -1., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := x.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal after step 3")
			}
		})

		t.Run("Adam lr=2 beta1=0.5 beta2=0.75 eps=100, 16x16 tensor x=3 | 3 consecutive update steps with grad 100 | x decreases by 1 each step: 3→2→1→0", func(t *testing.T) {
			c, err := optimizers.NewAdam(&optimizers.AdamConfig{
				LearningRate: 2.,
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

			// step 1: x = 3 → 2
			y := x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{16, 16}, 2., &tensor.Config{Device: dev})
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

			// step 2: x = 2 → 1
			y = x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			h, err = tensor.Full([]int{16, 16}, 1., &tensor.Config{Device: dev})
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

			// step 3: x = 1 → 0
			y = x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			h, err = tensor.Full([]int{16, 16}, 0., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := x.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal after step 3")
			}
		})

		t.Run("Adam lr=2 weightDecay=2 beta1=0.5 beta2=0.75 eps=100, scalar x=2 | one update step with grad 100 | x becomes ~0.9803", func(t *testing.T) {
			c, err := optimizers.NewAdam(&optimizers.AdamConfig{
				LearningRate: 2.,
				WeightDecay:  2.,
				Beta1:        0.5,
				Beta2:        0.75,
				Eps:          100.,
			})
			if err != nil {
				t.Fatal(err)
			}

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

			hl, err := tensor.Full(nil, 0.9803-1e-4, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Full(nil, 0.9803+1e-4, &tensor.Config{Device: dev})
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

		t.Run("Adam nil config (defaults), scalar x=1 | 2 consecutive update steps with grad 100 | x converges by 0.001 each step: 1→0.999→0.998", func(t *testing.T) {
			c, err := optimizers.NewAdam(nil)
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

			// step 1: x ≈ 0.999
			y := x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Full(nil, 0.999-1e-5, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Full(nil, 0.999+1e-5, &tensor.Config{Device: dev})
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

			// step 2: x ≈ 0.998
			y = x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err = tensor.Full(nil, 0.998-1e-5, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err = tensor.Full(nil, 0.998+1e-5, &tensor.Config{Device: dev})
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

		t.Run("Adam empty config (defaults), scalar x=1 | 2 consecutive update steps with grad 100 | x converges by 0.001 each step: 1→0.999→0.998", func(t *testing.T) {
			c, err := optimizers.NewAdam(&optimizers.AdamConfig{})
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

			// step 1: x ≈ 0.999
			y := x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Full(nil, 0.999-1e-5, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Full(nil, 0.999+1e-5, &tensor.Config{Device: dev})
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

			// step 2: x ≈ 0.998
			y = x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err = tensor.Full(nil, 0.998-1e-5, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err = tensor.Full(nil, 0.998+1e-5, &tensor.Config{Device: dev})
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

		t.Run("Adam lr=2 beta1=0.5 beta2=0.75 eps=100, large [2^20,1] tensor x=2 | one update step with grad 100 | x becomes Full([2^20,1], 1)", func(t *testing.T) {
			n := 1 << 20

			c, err := optimizers.NewAdam(&optimizers.AdamConfig{
				LearningRate: 2.,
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

			h, err := tensor.Full([]int{n, 1}, 1., &tensor.Config{Device: dev})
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

		t.Run("NewAdam(conf{LearningRate: 2, Beta1: 0.5, Beta2: 0.75, Eps: 100}), x=2 | conf.LearningRate = 5 then one update step with grad 100 | x becomes 1 as before config change", func(t *testing.T) {
			conf := &optimizers.AdamConfig{
				LearningRate: 2.,
				Beta1:        0.5,
				Beta2:        0.75,
				Eps:          100.,
			}

			c, err := optimizers.NewAdam(conf)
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

			h, err := tensor.Full(nil, 1., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := x.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewAdam(conf{LearningRate: 2, Beta1: 0.5, Beta2: 0.75, Eps: 100}), x=2 | conf.WeightDecay = 1 then one update step with grad 100 | x becomes 1 as before config change", func(t *testing.T) {
			conf := &optimizers.AdamConfig{
				LearningRate: 2.,
				Beta1:        0.5,
				Beta2:        0.75,
				Eps:          100.,
			}

			c, err := optimizers.NewAdam(conf)
			if err != nil {
				t.Fatal(err)
			}

			conf.WeightDecay = 1.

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

			h, err := tensor.Full(nil, 1., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := x.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewAdam(conf{LearningRate: 2, Beta1: 0.5, Beta2: 0.75, Eps: 100}), x=2 | conf.Beta1 = 0.1 then 2 update steps: grad 100 then 250 | x becomes 1 then ~-0.3333 as before config change", func(t *testing.T) {
			conf := &optimizers.AdamConfig{
				LearningRate: 2.,
				Beta1:        0.5,
				Beta2:        0.75,
				Eps:          100.,
			}

			c, err := optimizers.NewAdam(conf)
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

			// step 1: bias correction makes the first step independent of Beta1: x = 1
			y := x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full(nil, 1., &tensor.Config{Device: dev})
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

			// step 2: a different gradient makes the result depend on Beta1: x ≈ -0.3333 (a leaked Beta1=0.1 would give ≈ -0.5758)
			y = x.Scale(10.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Full(nil, -0.3333-1e-4, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Full(nil, -0.3333+1e-4, &tensor.Config{Device: dev})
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

		t.Run("NewAdam(conf{LearningRate: 2, Beta1: 0.5, Beta2: 0.75, Eps: 100}), x=2 | conf.Beta2 = 0.2 then 2 update steps: grad 100 then 250 | x becomes 1 then ~-0.3333 as before config change", func(t *testing.T) {
			conf := &optimizers.AdamConfig{
				LearningRate: 2.,
				Beta1:        0.5,
				Beta2:        0.75,
				Eps:          100.,
			}

			c, err := optimizers.NewAdam(conf)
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

			// step 1: bias correction makes the first step independent of Beta2: x = 1
			y := x.Scale(4.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full(nil, 1., &tensor.Config{Device: dev})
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

			// step 2: a different gradient makes the result depend on Beta2: x ≈ -0.3333 (a leaked Beta2=0.2 would give ≈ -0.2054)
			y = x.Scale(10.).Scale(5.).Scale(5.)

			err = tensor.BackPropagate(y)
			if err != nil {
				t.Fatal(err)
			}
			err = c.Update(&x)
			if err != nil {
				t.Fatal(err)
			}

			hl, err := tensor.Full(nil, -0.3333-1e-4, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu, err := tensor.Full(nil, -0.3333+1e-4, &tensor.Config{Device: dev})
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

		t.Run("NewAdam(conf{LearningRate: 2, Beta1: 0.5, Beta2: 0.75, Eps: 100}), x=2 | conf.Eps = 1 then one update step with grad 100 | x becomes 1 as before config change", func(t *testing.T) {
			conf := &optimizers.AdamConfig{
				LearningRate: 2.,
				Beta1:        0.5,
				Beta2:        0.75,
				Eps:          100.,
			}

			c, err := optimizers.NewAdam(conf)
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

			h, err := tensor.Full(nil, 1., &tensor.Config{Device: dev})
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

		t.Run("NewAdam with LearningRate=-1 | returns error: non-positive LearningRate", func(t *testing.T) {
			_, err := optimizers.NewAdam(&optimizers.AdamConfig{
				LearningRate: -1,
			})
			if err == nil {
				t.Fatal("expected error because of non-positive 'LearningRate'")
			} else if err.Error() != "Adam config data validation failed: expected 'LearningRate' to be positive: got (-1.000000)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewAdam with WeightDecay=-1 | returns error: negative WeightDecay", func(t *testing.T) {
			_, err := optimizers.NewAdam(&optimizers.AdamConfig{
				LearningRate: 1,
				WeightDecay:  -1,
			})
			if err == nil {
				t.Fatal("expected error because of negative 'WeightDecay'")
			} else if err.Error() != "Adam config data validation failed: expected 'WeightDecay' to be positive: got (-1.000000)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewAdam with Beta1=-0.5 | returns error: negative Beta1", func(t *testing.T) {
			_, err := optimizers.NewAdam(&optimizers.AdamConfig{
				LearningRate: 10,
				WeightDecay:  0,
				Beta1:        -0.5,
			})
			if err == nil {
				t.Fatal("expected error because of negative 'Beta1'")
			} else if err.Error() != "Adam config data validation failed: expected 'Beta1' to be positive: got (-0.500000)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewAdam with Beta2=-0.1 | returns error: negative Beta2", func(t *testing.T) {
			_, err := optimizers.NewAdam(&optimizers.AdamConfig{
				LearningRate: 10,
				WeightDecay:  1,
				Beta1:        0,
				Beta2:        -0.1,
			})
			if err == nil {
				t.Fatal("expected error because of negative 'Beta2'")
			} else if err.Error() != "Adam config data validation failed: expected 'Beta2' to be positive: got (-0.100000)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewAdam with Eps=-1 | returns error: non-positive Eps", func(t *testing.T) {
			_, err := optimizers.NewAdam(&optimizers.AdamConfig{
				LearningRate: 100,
				WeightDecay:  10,
				Beta1:        1,
				Beta2:        0.5,
				Eps:          -1,
			})
			if err == nil {
				t.Fatal("expected error because of non-positive 'Eps'")
			} else if err.Error() != "Adam config data validation failed: expected 'Eps' to be positive: got (-1.000000)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("Adam, nil tensor | Update | returns error: nil tensor", func(t *testing.T) {
			c, err := optimizers.NewAdam(nil)
			if err != nil {
				t.Fatal(err)
			}

			var x tensor.Tensor

			err = c.Update(&x)
			if err == nil {
				t.Fatal("expected error because of nil tensor")
			} else if err.Error() != "Adam input data validation failed: expected optimized tensor not to be nil" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("Adam, tensor without gradient tracking | Update | returns error: nil gradient", func(t *testing.T) {
			c, err := optimizers.NewAdam(nil)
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
			} else if err.Error() != "Adam input data validation failed: expected tensor's gradient not to be nil" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("Adam, tracked tensor before backward pass | Update | returns error: nil gradient", func(t *testing.T) {
			c, err := optimizers.NewAdam(nil)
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
			} else if err.Error() != "Adam input data validation failed: expected tensor's gradient not to be nil" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("Adam, untracked tensor after backward pass | Update | returns error: nil gradient", func(t *testing.T) {
			c, err := optimizers.NewAdam(nil)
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
			} else if err.Error() != "Adam input data validation failed: expected tensor's gradient not to be nil" {
				t.Fatal("unexpected error message returned")
			}
		})
	})
}

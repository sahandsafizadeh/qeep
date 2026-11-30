package layers_test

import (
	"sync"
	"testing"

	"github.com/sahandsafizadeh/qeep/component/layers"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestDropout(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("NewDropout(nil) | Forward([[3,1,2]]) without grad track | returns [[3,1,2]]", func(t *testing.T) {
			c, err := layers.NewDropout(nil)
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

			h, err := tensor.Of([][]float64{{3., 1., 2.}}, &tensor.Config{
				Device:    dev,
				GradTrack: false,
			})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewDropout(nil) | Forward(-5) with grad track | returns 0 or -10", func(t *testing.T) {
			c, err := layers.NewDropout(nil)
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of(-5., &tensor.Config{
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

			h1, err := tensor.Of(0., &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			h2, err := tensor.Of(-10., &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			eq1, err := y.Equals(h1)
			if err != nil {
				t.Fatal(err)
			}
			eq2, err := y.Equals(h2)
			if err != nil {
				t.Fatal(err)
			}

			if !eq1 && !eq2 {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewDropout(&DropoutConfig{Rate: 0.9}) | Forward([[1]]) with grad track | returns value near 0 or 10", func(t *testing.T) {
			c, err := layers.NewDropout(&layers.DropoutConfig{Rate: 0.9})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{{1.}}, &tensor.Config{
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

			hl1, err := tensor.Of([][]float64{{-0.1}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu1, err := tensor.Of([][]float64{{0.1}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hl2, err := tensor.Of([][]float64{{9.9}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			hu2, err := tensor.Of([][]float64{{10.1}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			inRange1 := func() (bool, error) {
				if p, err := y.Gt(hl1); err != nil {
					return false, err
				} else if p.Sum() < float64(p.NElems()) {
					return false, nil
				}
				if p, err := y.Lt(hu1); err != nil {
					return false, err
				} else if p.Sum() < float64(p.NElems()) {
					return false, nil
				}

				return true, nil
			}

			inRange2 := func() (bool, error) {
				if p, err := y.Gt(hl2); err != nil {
					return false, err
				} else if p.Sum() < float64(p.NElems()) {
					return false, nil
				}
				if p, err := y.Lt(hu2); err != nil {
					return false, err
				} else if p.Sum() < float64(p.NElems()) {
					return false, nil
				}

				return true, nil
			}

			eq1, err := inRange1()
			if err != nil {
				t.Fatal(err)
			}
			eq2, err := inRange2()
			if err != nil {
				t.Fatal(err)
			}

			if !eq1 && !eq2 {
				t.Fatal("expected output to be in range")
			}
		})

		t.Run("NewDropout(&DropoutConfig{Rate: 0}) | Forward(Full([10,10,100], 3)) with grad track | returns Full([10,10,100], 3)", func(t *testing.T) {
			c, err := layers.NewDropout(&layers.DropoutConfig{Rate: 0})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Full([]int{10, 10, 100}, 3., &tensor.Config{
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

			h, err := tensor.Full([]int{10, 10, 100}, 3., &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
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

		t.Run("large [1,2^20] tracked tensor filled with -2 | Dropout(&DropoutConfig{Rate: 0}) Forward | returns [1,2^20] tensor filled with -2", func(t *testing.T) {
			n := 1 << 20

			c, err := layers.NewDropout(&layers.DropoutConfig{Rate: 0})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Full([]int{1, n}, -2., &tensor.Config{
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

		t.Run("[1,2^10] untracked tensor filled with 3 | concurrent repeated Dropout(nil) Forward over every iteration | never errors and always equal", func(t *testing.T) {
			const (
				n  = 1 << 10
				ni = 1 << 4
				ng = 1 << 8
			)

			c, err := layers.NewDropout(nil)
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Full([]int{1, n}, 3., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{1, n}, 3., &tensor.Config{Device: dev})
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

		t.Run("NewDropout(conf{Rate: 0}) | conf.Rate = 0.9 then Forward([[1,2],[4,8]]) with grad track | returns same output as before config change", func(t *testing.T) {
			conf := &layers.DropoutConfig{Rate: 0}

			c, err := layers.NewDropout(conf)
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{
				{1., 2.},
				{4., 8.},
			}, &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			y1, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}

			conf.Rate = 0.9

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

		t.Run("NewDropout(&DropoutConfig{Rate: -0.1}) | returns error: expected 'Rate' to be in range [0,1): got (-0.100000)", func(t *testing.T) {
			_, err := layers.NewDropout(&layers.DropoutConfig{Rate: -0.1})
			if err == nil {
				t.Fatal("expected error because of non-positive 'Rate'")
			} else if err.Error() != "Dropout config data validation failed: expected 'Rate' to be in range [0,1): got (-0.100000)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewDropout(&DropoutConfig{Rate: 1}) | returns error: expected 'Rate' to be in range [0,1): got (1.000000)", func(t *testing.T) {
			_, err := layers.NewDropout(&layers.DropoutConfig{Rate: 1})
			if err == nil {
				t.Fatal("expected error because of 'Rate' being greater than or equal to (1)")
			} else if err.Error() != "Dropout config data validation failed: expected 'Rate' to be in range [0,1): got (1.000000)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewDropout(&DropoutConfig{Rate: 1.001}) | returns error: expected 'Rate' to be in range [0,1): got (1.001000)", func(t *testing.T) {
			_, err := layers.NewDropout(&layers.DropoutConfig{Rate: 1.001})
			if err == nil {
				t.Fatal("expected error because of 'Rate' being greater than or equal to (1)")
			} else if err.Error() != "Dropout config data validation failed: expected 'Rate' to be in range [0,1): got (1.001000)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewDropout(nil) | Forward() | returns error: expected exactly one input tensor: got (0)", func(t *testing.T) {
			c, err := layers.NewDropout(nil)
			if err != nil {
				t.Fatal(err)
			}

			_, err = c.Forward()
			if err == nil {
				t.Fatal("expected error because of not receiving one input tensor")
			} else if err.Error() != "Dropout input data validation failed: expected exactly one input tensor: got (0)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewDropout(nil) | Forward(x, x) | returns error: expected exactly one input tensor: got (2)", func(t *testing.T) {
			c, err := layers.NewDropout(nil)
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
			} else if err.Error() != "Dropout input data validation failed: expected exactly one input tensor: got (2)" {
				t.Fatal("unexpected error message returned")
			}
		})
	})
}

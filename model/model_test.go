package model_test

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sync"
	"testing"

	"github.com/sahandsafizadeh/qeep/component/initializers"
	"github.com/sahandsafizadeh/qeep/component/layers"
	"github.com/sahandsafizadeh/qeep/component/layers/activations"
	"github.com/sahandsafizadeh/qeep/component/losses"
	"github.com/sahandsafizadeh/qeep/component/metrics"
	"github.com/sahandsafizadeh/qeep/component/optimizers"
	"github.com/sahandsafizadeh/qeep/model"
	"github.com/sahandsafizadeh/qeep/model/batchgens"
	"github.com/sahandsafizadeh/qeep/model/stream"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestModel(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("simple ReLU chain | Predict | returns input unchanged", func(t *testing.T) {
			// ----- given -----
			input := stream.Input()
			p := stream.Relu()(input)
			p = stream.Relu()(p)
			output := stream.Relu()(p)

			m, err := model.NewModel(input, output, &model.ModelConfig{})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			x, err := tensor.Of([][]float64{{1.}, {2.}, {3.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := m.Predict([]tensor.Tensor{x})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Of([][]float64{{1.}, {2.}, {3.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("symmetric diamond: equal-depth branches merged with Add | Predict | returns 2x", func(t *testing.T) {
			// ----- given -----
			input := stream.Input()
			p1 := stream.Relu()(input)
			p2 := stream.Relu()(input)
			output := stream.Add()(p1, p2)

			m, err := model.NewModel(input, output, &model.ModelConfig{})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			x, err := tensor.Of([][]float64{{1.}, {2.}, {3.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := m.Predict([]tensor.Tensor{x})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Of([][]float64{{2.}, {4.}, {6.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("asymmetric diamond: unequal-depth branches merged with Add | Predict | returns 2x", func(t *testing.T) {
			// ----- given -----
			input := stream.Input()
			p1 := stream.Relu()(input)
			p2 := stream.Relu()(input)
			p2 = stream.Relu()(p2)
			output := stream.Add()(p1, p2)

			m, err := model.NewModel(input, output, &model.ModelConfig{})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			x, err := tensor.Of([][]float64{{1.}, {2.}, {3.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := m.Predict([]tensor.Tensor{x})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Of([][]float64{{2.}, {4.}, {6.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("residual (skip) connection over a non-leaf | Predict | returns 2x", func(t *testing.T) {
			// ----- given -----
			input := stream.Input()
			p := stream.Relu()(input)
			f := stream.Relu()(p)
			f = stream.Relu()(f)
			output := stream.Add()(f, p)

			m, err := model.NewModel(input, output, &model.ModelConfig{})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			x, err := tensor.Of([][]float64{{1.}, {2.}, {3.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := m.Predict([]tensor.Tensor{x})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Of([][]float64{{2.}, {4.}, {6.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("3-way merge with unequal depths via Concat | Predict | returns x repeated across columns", func(t *testing.T) {
			// ----- given -----
			input := stream.Input()
			p1 := stream.Relu()(input)
			p2 := stream.Relu()(input)
			p3 := stream.Relu()(input)
			p2 = stream.Relu()(p2)
			p3 = stream.Relu()(p3)
			p3 = stream.Relu()(p3)
			output := stream.Concat(&layers.ConcatConfig{Dim: 1})(p1, p2, p3)

			m, err := model.NewModel(input, output, &model.ModelConfig{})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			x, err := tensor.Of([][]float64{{1.}, {2.}, {3.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := m.Predict([]tensor.Tensor{x})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Of([][]float64{
				{1., 1., 1.},
				{2., 2., 2.},
				{3., 3., 3.},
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

		t.Run("nested merges at two depths | Predict | returns 3x", func(t *testing.T) {
			// ----- given -----
			input := stream.Input()
			p1 := stream.Relu()(input)
			p2 := stream.Relu()(p1)
			p3 := stream.Relu()(p2)
			p4 := stream.Add()(p3, p1)
			output := stream.Add()(p4, p2)

			m, err := model.NewModel(input, output, &model.ModelConfig{})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			x, err := tensor.Of([][]float64{{1.}, {2.}, {3.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := m.Predict([]tensor.Tensor{x})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Of([][]float64{{3.}, {6.}, {9.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("long pending chain before a shared merge | Predict | returns 2x", func(t *testing.T) {
			// ----- given -----
			input := stream.Input()
			p1 := stream.Relu()(input)
			p2 := stream.Relu()(p1)
			p2 = stream.Relu()(p2)
			p2 = stream.Relu()(p2)
			p2 = stream.Relu()(p2)
			output := stream.Add()(p2, p1)

			m, err := model.NewModel(input, output, &model.ModelConfig{})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			x, err := tensor.Of([][]float64{{1.}, {2.}, {3.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := m.Predict([]tensor.Tensor{x})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Of([][]float64{{2.}, {4.}, {6.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("multi-input model merging unequal-depth branches | Predict | returns x1+x2", func(t *testing.T) {
			// ----- given -----
			input1 := stream.Input()
			input2 := stream.Input()
			p1 := stream.Relu()(input1)
			p2 := stream.Relu()(input2)
			p2 = stream.Relu()(p2)
			output := stream.Add()(p1, p2)

			m, err := model.NewMultiInputModel([]*stream.Stream{input1, input2}, output, &model.ModelConfig{})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			x1, err := tensor.Of([][]float64{{1.}, {2.}, {3.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			x2, err := tensor.Of([][]float64{{4.}, {5.}, {6.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := m.Predict([]tensor.Tensor{x1, x2})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Of([][]float64{{5.}, {7.}, {9.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("output layer past an asymmetric merge | Predict | returns 2x", func(t *testing.T) {
			// ----- given -----
			input := stream.Input()
			p1 := stream.Relu()(input)
			p2 := stream.Relu()(input)
			p2 = stream.Relu()(p2)
			p3 := stream.Add()(p1, p2)
			output := stream.Relu()(p3)

			m, err := model.NewModel(input, output, &model.ModelConfig{})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			x, err := tensor.Of([][]float64{{1.}, {2.}, {3.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := m.Predict([]tensor.Tensor{x})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Of([][]float64{{2.}, {4.}, {6.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("FC+ReLU model with W=-2 B=-1 | Predict | returns [3, 1, 0, 0]", func(t *testing.T) {
			// ----- given -----
			input := stream.Input()
			hidden := stream.FC(&layers.FCConfig{
				Outputs: 1,
				Initializers: map[string]layers.Initializer{
					"Weight": initializers.NewFull(&initializers.FullConfig{Value: -2.}),
					"Bias":   initializers.NewFull(&initializers.FullConfig{Value: -1.}),
				},
				Device: dev,
			})(input)
			output := stream.Relu()(hidden)

			loss := losses.NewMSE()

			optim, err := optimizers.NewSGD(&optimizers.SGDConfig{LearningRate: 0.5})
			if err != nil {
				t.Fatal(err)
			}

			m, err := model.NewModel(input, output, &model.ModelConfig{
				Loss:      loss,
				Optimizer: optim,
			})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			x, err := tensor.Of([][]float64{{-2.}, {-1.}, {1.}, {2.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := m.Predict([]tensor.Tensor{x})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Of([][]float64{{3.}, {1.}, {0.}, {0.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("FC+ReLU model with W=-2 B=-1 | Fit for 2 epochs then Predict | returns [0, 0, 0, 2]", func(t *testing.T) {
			// ----- given -----
			input := stream.Input()
			hidden := stream.FC(&layers.FCConfig{
				Outputs: 1,
				Initializers: map[string]layers.Initializer{
					"Weight": initializers.NewFull(&initializers.FullConfig{Value: -2.}),
					"Bias":   initializers.NewFull(&initializers.FullConfig{Value: -1.}),
				},
				Device: dev,
			})(input)
			output := stream.Relu()(hidden)

			loss := losses.NewMSE()

			optim, err := optimizers.NewSGD(&optimizers.SGDConfig{LearningRate: 0.5})
			if err != nil {
				t.Fatal(err)
			}

			m, err := model.NewModel(input, output, &model.ModelConfig{
				Loss:      loss,
				Optimizer: optim,
			})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			ix := [][]float64{{-2.}, {-1.}, {1.}, {2.}}
			iy := [][]float64{{0.}, {0.}, {1.}, {2.}}

			bg, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 2,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			err = m.Fit(bg, bg, &model.FitConfig{Epochs: 2})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of(ix, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := m.Predict([]tensor.Tensor{x})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Of([][]float64{{0.}, {0.}, {0.}, {2.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("FC+ReLU model with W=-2 B=-1 | Eval with MSE metric | returns cumulative MSE 3.75", func(t *testing.T) {
			// ----- given -----
			input := stream.Input()
			hidden := stream.FC(&layers.FCConfig{
				Outputs: 1,
				Initializers: map[string]layers.Initializer{
					"Weight": initializers.NewFull(&initializers.FullConfig{Value: -2.}),
					"Bias":   initializers.NewFull(&initializers.FullConfig{Value: -1.}),
				},
				Device: dev,
			})(input)
			output := stream.Relu()(hidden)

			loss := losses.NewMSE()

			optim, err := optimizers.NewSGD(&optimizers.SGDConfig{LearningRate: 0.5})
			if err != nil {
				t.Fatal(err)
			}

			m, err := model.NewModel(input, output, &model.ModelConfig{
				Loss:      loss,
				Optimizer: optim,
			})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			ix := [][]float64{{-2.}, {-1.}, {1.}, {2.}}
			iy := [][]float64{{0.}, {0.}, {1.}, {2.}}

			bg, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 2,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			result, err := m.Eval(bg, map[string]model.Metric{
				"MSE": metrics.NewMSE(),
			})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			if val := result["MSE"]; val != 3.75 {
				t.Fatalf("expected metric value to be (3.75): got (%f)", val)
			}
		})

		t.Run("FC+ReLU model with W=-2 B=-1 | Fit for 2 epochs then Eval with MSE metric | returns cumulative MSE 0.25", func(t *testing.T) {
			// ----- given -----
			input := stream.Input()
			hidden := stream.FC(&layers.FCConfig{
				Outputs: 1,
				Initializers: map[string]layers.Initializer{
					"Weight": initializers.NewFull(&initializers.FullConfig{Value: -2.}),
					"Bias":   initializers.NewFull(&initializers.FullConfig{Value: -1.}),
				},
				Device: dev,
			})(input)
			output := stream.Relu()(hidden)

			loss := losses.NewMSE()

			optim, err := optimizers.NewSGD(&optimizers.SGDConfig{LearningRate: 0.5})
			if err != nil {
				t.Fatal(err)
			}

			m, err := model.NewModel(input, output, &model.ModelConfig{
				Loss:      loss,
				Optimizer: optim,
			})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			ix := [][]float64{{-2.}, {-1.}, {1.}, {2.}}
			iy := [][]float64{{0.}, {0.}, {1.}, {2.}}

			bg, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 2,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			err = m.Fit(bg, bg, &model.FitConfig{Epochs: 2})
			if err != nil {
				t.Fatal(err)
			}

			result, err := m.Eval(bg, map[string]model.Metric{
				"MSE": metrics.NewMSE(),
			})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			if val := result["MSE"]; val != 0.25 {
				t.Fatalf("expected metric value to be (0.25): got (%f)", val)
			}
		})

		t.Run("FC+ReLU model with W=-2 B=-1 | SaveWeights then LoadWeights on a rebuilt model and Predict | returns [3, 1, 0, 0]", func(t *testing.T) {
			// ----- given -----
			prepareModel := func() (m *model.Model, err error) {
				input := stream.Input()
				p := stream.FC(&layers.FCConfig{
					Outputs: 1,
					Initializers: map[string]layers.Initializer{
						"Weight": initializers.NewFull(&initializers.FullConfig{Value: -2.}),
						"Bias":   initializers.NewFull(&initializers.FullConfig{Value: -1.}),
					},
					Device: dev,
				})(input)
				output := stream.Relu()(p)

				return model.NewModel(input, output, &model.ModelConfig{})
			}

			m, err := prepareModel()
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{{-2.}, {-1.}, {1.}, {2.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = m.Predict([]tensor.Tensor{x}) // weight initialization
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			path := filepath.Join(t.TempDir(), "model.qeep")

			err = m.SaveWeights(path)
			if err != nil {
				t.Fatal(err)
			}

			m, err = prepareModel()
			if err != nil {
				t.Fatal(err)
			}

			err = m.LoadWeights(path)
			if err != nil {
				t.Fatal(err)
			}

			y, err := m.Predict([]tensor.Tensor{x})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Of([][]float64{{3.}, {1.}, {0.}, {0.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("2-input model with FC_a(3->2)->{FC_c(2->1), FC_d(2->2)} and FC_b(3->3)->FC_e(3->3) merged by Concat with default initializers | SaveWeights then LoadWeights on a rebuilt model and Predict | returns the same output as before saving", func(t *testing.T) {
			// ----- given -----
			prepareModel := func() (m *model.Model, err error) {
				input1 := stream.Input()
				input2 := stream.Input()
				a := stream.FC(&layers.FCConfig{Outputs: 2, Device: dev})(input1)
				b := stream.FC(&layers.FCConfig{Outputs: 3, Device: dev})(input2)
				c := stream.FC(&layers.FCConfig{Outputs: 1, Device: dev})(a)
				d := stream.FC(&layers.FCConfig{Outputs: 2, Device: dev})(a)
				e := stream.FC(&layers.FCConfig{Outputs: 3, Device: dev})(b)
				output := stream.Concat(&layers.ConcatConfig{Dim: 1})(c, d, e)

				return model.NewMultiInputModel([]*stream.Stream{input1, input2}, output, &model.ModelConfig{})
			}

			m, err := prepareModel()
			if err != nil {
				t.Fatal(err)
			}

			x1, err := tensor.Of([][]float64{
				{1., 2., 3.},
				{0., 0., 1.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			x2, err := tensor.Of([][]float64{
				{1., 1., 1.},
				{-1., 0., 2.},
			}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			h, err := m.Predict([]tensor.Tensor{x1, x2})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			path := filepath.Join(t.TempDir(), "model.qeep")

			err = m.SaveWeights(path)
			if err != nil {
				t.Fatal(err)
			}

			m, err = prepareModel()
			if err != nil {
				t.Fatal(err)
			}

			err = m.LoadWeights(path)
			if err != nil {
				t.Fatal(err)
			}

			y, err := m.Predict([]tensor.Tensor{x1, x2})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("FC+ReLU model with W=-2 B=-1 fitted for 2 epochs | SaveWeights then LoadWeights on a rebuilt model and Fit for 1 epoch | returns [24, 15, 0, 0]", func(t *testing.T) {
			// ----- given -----
			prepareModel := func() (m *model.Model, err error) {
				input := stream.Input()
				p := stream.FC(&layers.FCConfig{
					Outputs: 1,
					Initializers: map[string]layers.Initializer{
						"Weight": initializers.NewFull(&initializers.FullConfig{Value: -2.}),
						"Bias":   initializers.NewFull(&initializers.FullConfig{Value: -1.}),
					},
					Device: dev,
				})(input)
				output := stream.Relu()(p)

				loss := losses.NewMSE()

				optim, err := optimizers.NewSGD(&optimizers.SGDConfig{LearningRate: 0.125})
				if err != nil {
					return m, err
				}

				return model.NewModel(input, output, &model.ModelConfig{
					Loss:      loss,
					Optimizer: optim,
				})
			}

			m, err := prepareModel()
			if err != nil {
				t.Fatal(err)
			}

			bg, err := batchgens.NewSimple(
				[][]float64{{-1.}},
				[][]float64{{17.}},
				&batchgens.SimpleConfig{
					BatchSize: 1,
					Device:    dev,
				})
			if err != nil {
				t.Fatal(err)
			}

			// (W, B): (-2, -1) -> (-6, 3) -> (-8, 5)
			err = m.Fit(bg, nil, &model.FitConfig{Epochs: 2})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			path := filepath.Join(t.TempDir(), "model.qeep")

			err = m.SaveWeights(path)
			if err != nil {
				t.Fatal(err)
			}

			m, err = prepareModel()
			if err != nil {
				t.Fatal(err)
			}

			err = m.LoadWeights(path)
			if err != nil {
				t.Fatal(err)
			}

			// (W, B): (-8, 5) -> (-9, 6)
			err = m.Fit(bg, nil, &model.FitConfig{Epochs: 1})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{{-2.}, {-1.}, {1.}, {2.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := m.Predict([]tensor.Tensor{x})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Of([][]float64{{24.}, {15.}, {0.}, {0.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("1-input model with FC_a(3->2)->{FC_c(2->1), FC_d(2->2)} and FC_b(3->3)->FC_e(3->3) merged by Concat fitted for 2 epochs with Adam(lr=0.5) | SaveWeights then Fit for 5 more epochs then LoadWeights on the same model and Predict | returns the same output as before saving", func(t *testing.T) {
			// ----- given -----
			prepareModel := func() (m *model.Model, err error) {
				input := stream.Input()
				a := stream.FC(&layers.FCConfig{Outputs: 2, Device: dev})(input)
				b := stream.FC(&layers.FCConfig{Outputs: 3, Device: dev})(input)
				c := stream.FC(&layers.FCConfig{Outputs: 1, Device: dev})(a)
				d := stream.FC(&layers.FCConfig{Outputs: 2, Device: dev})(a)
				e := stream.FC(&layers.FCConfig{Outputs: 3, Device: dev})(b)
				output := stream.Concat(&layers.ConcatConfig{Dim: 1})(c, d, e)

				loss := losses.NewMSE()

				optim, err := optimizers.NewAdam(&optimizers.AdamConfig{LearningRate: 0.5})
				if err != nil {
					return m, err
				}

				return model.NewModel(input, output, &model.ModelConfig{
					Loss:      loss,
					Optimizer: optim,
				})
			}

			m, err := prepareModel()
			if err != nil {
				t.Fatal(err)
			}

			ix := [][]float64{
				{1., 2., 3.},
				{0., 0., 1.},
				{-1., 0., 2.},
			}
			iy := [][]float64{
				{10., -10., 5., 20., -5., 15.},
				{-8., 12., -6., 3., 9., -12.},
				{4., 7., -9., -3., 11., 6.},
			}

			bg, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 2,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			err = m.Fit(bg, nil, &model.FitConfig{Epochs: 2})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of(ix, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			h, err := m.Predict([]tensor.Tensor{x})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			path := filepath.Join(t.TempDir(), "model.qeep")

			err = m.SaveWeights(path)
			if err != nil {
				t.Fatal(err)
			}

			err = m.Fit(bg, nil, &model.FitConfig{Epochs: 5})
			if err != nil {
				t.Fatal(err)
			}

			err = m.LoadWeights(path)
			if err != nil {
				t.Fatal(err)
			}

			y, err := m.Predict([]tensor.Tensor{x})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("1-input model with no weights: Relu(input) merged with input by Add then Concat(Relu, Add) | Fit for 2 epochs, SaveWeights then LoadWeights on the same model and Predict | does not error in any step and returns the same output as before fitting", func(t *testing.T) {
			// ----- given -----
			prepareModel := func() (m *model.Model, err error) {
				input := stream.Input()
				a := stream.Relu()(input)
				b := stream.Add()(input, a)
				output := stream.Concat(&layers.ConcatConfig{Dim: 1})(a, b)

				loss := losses.NewMSE()

				optim, err := optimizers.NewSGD(nil)
				if err != nil {
					return m, err
				}

				return model.NewModel(input, output, &model.ModelConfig{
					Loss:      loss,
					Optimizer: optim,
				})
			}

			m, err := prepareModel()
			if err != nil {
				t.Fatal(err)
			}

			ix := [][]float64{
				{-1., 2.},
				{3., -4.},
			}
			iy := [][]float64{
				{1., 1., 1., 1.},
				{1., 1., 1., 1.},
			}

			x, err := tensor.Of(ix, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			h, err := m.Predict([]tensor.Tensor{x})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			bg, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 2,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			err = m.Fit(bg, nil, &model.FitConfig{Epochs: 2})
			if err != nil {
				t.Fatal(err)
			}

			path := filepath.Join(t.TempDir(), "model.qeep")

			err = m.SaveWeights(path)
			if err != nil {
				t.Fatal(err)
			}

			err = m.LoadWeights(path)
			if err != nil {
				t.Fatal(err)
			}

			y, err := m.Predict([]tensor.Tensor{x})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		// =============== error handling ===============

		t.Run("FC layer connected to 2 inputs | Fit | returns forward validation error", func(t *testing.T) {
			// ----- given -----
			input := stream.Input()
			hidden := stream.FC(&layers.FCConfig{
				Outputs: 1,
				Device:  dev,
			})(input, input)
			output := stream.Tanh()(hidden)

			loss := losses.NewMSE()

			optim, err := optimizers.NewSGD(nil)
			if err != nil {
				t.Fatal(err)
			}

			m, err := model.NewModel(input, output, &model.ModelConfig{
				Loss:      loss,
				Optimizer: optim,
			})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			ix := [][]float64{{0.}}
			iy := [][]float64{{0.}}

			bg, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 1,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			err = m.Fit(bg, nil, &model.FitConfig{Epochs: 1})
			if err == nil {
				t.Fatal("expected error because of feed-forward validation")
			} else if err.Error() != "Fit operation failed: (Layer 1): forward operation on node: FC input data validation failed: expected exactly one input tensor: got (2)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("FC layer connected to 2 inputs | Eval | returns forward validation error", func(t *testing.T) {
			// ----- given -----
			input := stream.Input()
			hidden := stream.FC(&layers.FCConfig{
				Outputs: 1,
				Device:  dev,
			})(input, input)
			output := stream.Tanh()(hidden)

			loss := losses.NewMSE()

			optim, err := optimizers.NewSGD(nil)
			if err != nil {
				t.Fatal(err)
			}

			m, err := model.NewModel(input, output, &model.ModelConfig{
				Loss:      loss,
				Optimizer: optim,
			})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			ix := [][]float64{{0.}}
			iy := [][]float64{{0.}}

			bg, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 1,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			_, err = m.Eval(bg, nil)
			if err == nil {
				t.Fatal("expected error because of feed-forward validation")
			} else if err.Error() != "Eval operation failed: (Layer 1): forward operation on node: FC input data validation failed: expected exactly one input tensor: got (2)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("2-output model with 1-output training labels | Fit | returns MSE loss dimension mismatch error", func(t *testing.T) {
			// ----- given -----
			input := stream.Input()
			hidden := stream.FC(&layers.FCConfig{
				Outputs: 2,
				Device:  dev,
			})(input)
			output := stream.Tanh()(hidden)

			loss := losses.NewMSE()

			optim, err := optimizers.NewSGD(nil)
			if err != nil {
				t.Fatal(err)
			}

			m, err := model.NewModel(input, output, &model.ModelConfig{
				Loss:      loss,
				Optimizer: optim,
			})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			ix := [][]float64{{0.}}
			iy := [][]float64{{0.}}

			bg, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 1,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			err = m.Fit(bg, nil, &model.FitConfig{Epochs: 1})
			if err == nil {
				t.Fatal("expected error because of loss validation")
			} else if err.Error() != "Fit operation failed: MSE input data validation failed: expected input tensor sizes to match along data dimension: (2) != (1)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("2-output model with 1-output test labels | Eval with MSE metric | returns metric dimension mismatch error", func(t *testing.T) {
			// ----- given -----
			input := stream.Input()
			hidden := stream.FC(&layers.FCConfig{
				Outputs: 2,
				Device:  dev,
			})(input)
			output := stream.Tanh()(hidden)

			loss := losses.NewMSE()

			optim, err := optimizers.NewSGD(nil)
			if err != nil {
				t.Fatal(err)
			}

			m, err := model.NewModel(input, output, &model.ModelConfig{
				Loss:      loss,
				Optimizer: optim,
			})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			ix := [][]float64{{0.}}
			iy := [][]float64{{0.}}

			bg, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 1,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			_, err = m.Eval(bg, map[string]model.Metric{"MSE": metrics.NewMSE()})
			if err == nil {
				t.Fatal("expected error because of metric validation")
			} else if err.Error() != "Eval operation failed: MSE input data validation failed: expected input tensor sizes to match along data dimension: (2) != (1)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("2-output model with 1-output validation labels | Fit with MSE metric | returns metric dimension mismatch error during validation", func(t *testing.T) {
			// ----- given -----
			input := stream.Input()
			hidden := stream.FC(&layers.FCConfig{
				Outputs: 2,
				Device:  dev,
			})(input)
			output := stream.Tanh()(hidden)

			loss := losses.NewMSE()

			optim, err := optimizers.NewSGD(nil)
			if err != nil {
				t.Fatal(err)
			}

			m, err := model.NewModel(input, output, &model.ModelConfig{
				Loss:      loss,
				Optimizer: optim,
			})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			ix := [][]float64{{0.}}
			iy1 := [][]float64{{0., 0.}}
			iy2 := [][]float64{{0.}}

			trbg, err := batchgens.NewSimple(ix, iy1, &batchgens.SimpleConfig{
				BatchSize: 1,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			vlbg, err := batchgens.NewSimple(ix, iy2, &batchgens.SimpleConfig{
				BatchSize: 1,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			err = m.Fit(trbg, vlbg, &model.FitConfig{
				Epochs:  1,
				Metrics: map[string]model.Metric{"MSE": metrics.NewMSE()},
			})
			if err == nil {
				t.Fatal("expected error because of metric validation")
			} else if err.Error() != "Fit operation failed: MSE input data validation failed: expected input tensor sizes to match along data dimension: (2) != (1)" {
				t.Fatal("unexpected error message returned")
			}
		})

		// ============================== extra functionalities ==============================

		t.Run("large 1-input model with 16 parallel paths of 128 FC(->1)+Tanh pairs merged by Concat then FC(->1), all FC with W=0 B=0, MSE loss and SGD(lr=0.25), fitted for 1 epoch | SaveWeights then LoadWeights on a rebuilt model and Predict | returns 7 for every row", func(t *testing.T) {
			const (
				paths = 1 << 4
				depth = 1 << 8
			)

			// ----- given -----
			prepareModel := func() (m *model.Model, err error) {
				input := stream.Input()

				branches := make([]*stream.Stream, paths)
				for i := range paths {
					p := input
					for range depth / 2 { // FC + Tanh = 2 layers
						p = stream.FC(&layers.FCConfig{
							Outputs: 1,
							Initializers: map[string]layers.Initializer{
								"Weight": initializers.NewFull(&initializers.FullConfig{Value: 0.}),
								"Bias":   initializers.NewFull(&initializers.FullConfig{Value: 0.}),
							},
							Device: dev,
						})(p)
						p = stream.Tanh()(p)
					}
					branches[i] = p
				}

				p := stream.Concat(&layers.ConcatConfig{Dim: 1})(branches...)
				output := stream.FC(&layers.FCConfig{
					Outputs: 1,
					Initializers: map[string]layers.Initializer{
						"Weight": initializers.NewFull(&initializers.FullConfig{Value: 0.}),
						"Bias":   initializers.NewFull(&initializers.FullConfig{Value: 0.}),
					},
					Device: dev,
				})(p)

				loss := losses.NewMSE()

				optim, err := optimizers.NewSGD(&optimizers.SGDConfig{LearningRate: 0.25})
				if err != nil {
					return m, err
				}

				return model.NewModel(input, output, &model.ModelConfig{
					Loss:      loss,
					Optimizer: optim,
				})
			}

			m, err := prepareModel()
			if err != nil {
				t.Fatal(err)
			}

			ix := [][]float64{
				{-2., 1.},
				{-1., 0.5},
				{0., 0.},
				{1., -0.5},
				{2., -1.},
				{3., 2.},
			}
			iy := [][]float64{
				{6.},
				{10.},
				{7.},
				{9.},
				{8.},
				{8.},
			}

			bg, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 2,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			err = m.Fit(bg, bg, &model.FitConfig{
				Epochs: 1,
				Metrics: map[string]model.Metric{
					"MSE": metrics.NewMSE(),
				},
			})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of(ix, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			// all weights start at 0, all paths go through tanh(0) = 0 and the final W = 0 blocks gradients.
			// So only the final bias learns and the model is deterministic.
			h, err := tensor.Full([]int{len(ix), 1}, 7., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			path := filepath.Join(t.TempDir(), "model.qeep")

			err = m.SaveWeights(path)
			if err != nil {
				t.Fatal(err)
			}

			m, err = prepareModel()
			if err != nil {
				t.Fatal(err)
			}

			err = m.LoadWeights(path)
			if err != nil {
				t.Fatal(err)
			}

			y, err := m.Predict([]tensor.Tensor{x})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("1-input model with 4 parallel paths of 8 FC(->1)+Tanh pairs merged by Concat then FC(->1), all FC with W=0 B=0, MSE loss and SGD(lr=0.25), fitted for 1 epoch and saved | 256 goroutines each rebuild, LoadWeights and Predict 16 times | returns 7 for every row", func(t *testing.T) {
			const (
				paths = 1 << 2
				depth = 1 << 4
				ni    = 1 << 4
				ng    = 1 << 4
			)

			// ----- given -----
			prepareModel := func() (m *model.Model, err error) {
				input := stream.Input()

				branches := make([]*stream.Stream, paths)
				for i := range paths {
					p := input
					for range depth / 2 { // FC + Tanh = 2 layers
						p = stream.FC(&layers.FCConfig{
							Outputs: 1,
							Initializers: map[string]layers.Initializer{
								"Weight": initializers.NewFull(&initializers.FullConfig{Value: 0.}),
								"Bias":   initializers.NewFull(&initializers.FullConfig{Value: 0.}),
							},
							Device: dev,
						})(p)
						p = stream.Tanh()(p)
					}
					branches[i] = p
				}

				p := stream.Concat(&layers.ConcatConfig{Dim: 1})(branches...)
				output := stream.FC(&layers.FCConfig{
					Outputs: 1,
					Initializers: map[string]layers.Initializer{
						"Weight": initializers.NewFull(&initializers.FullConfig{Value: 0.}),
						"Bias":   initializers.NewFull(&initializers.FullConfig{Value: 0.}),
					},
					Device: dev,
				})(p)

				loss := losses.NewMSE()

				optim, err := optimizers.NewSGD(&optimizers.SGDConfig{LearningRate: 0.25})
				if err != nil {
					return m, err
				}

				return model.NewModel(input, output, &model.ModelConfig{
					Loss:      loss,
					Optimizer: optim,
				})
			}

			m, err := prepareModel()
			if err != nil {
				t.Fatal(err)
			}

			ix := [][]float64{
				{-2., 1.},
				{-1., 0.5},
				{0., 0.},
				{1., -0.5},
				{2., -1.},
				{3., 2.},
			}
			iy := [][]float64{
				{6.},
				{10.},
				{7.},
				{9.},
				{8.},
				{8.},
			}

			bg, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 2,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			err = m.Fit(bg, nil, &model.FitConfig{Epochs: 1})
			if err != nil {
				t.Fatal(err)
			}

			path := filepath.Join(t.TempDir(), "model.qeep")

			err = m.SaveWeights(path)
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of(ix, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			// all weights start at 0, all paths go through tanh(0) = 0 and the final W = 0 blocks gradients.
			// So only the final bias learns and the model is deterministic.
			h, err := tensor.Full([]int{len(ix), 1}, 7., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when & then -----
			var wg sync.WaitGroup
			for range ng {
				wg.Go(func() {
					m, err := prepareModel()
					if err != nil {
						t.Error(err)
						return
					}

					err = m.LoadWeights(path)
					if err != nil {
						t.Error(err)
						return
					}

					for range ni {
						y, err := m.Predict([]tensor.Tensor{x})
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

		t.Run("NewModel(conf{Loss: MSE}) | conf.Loss = BCE then Fit for 2 epochs and Predict | returns same output as before config change", func(t *testing.T) {
			// ----- given -----
			input := stream.Input()
			hidden := stream.FC(&layers.FCConfig{
				Outputs: 1,
				Initializers: map[string]layers.Initializer{
					"Weight": initializers.NewFull(&initializers.FullConfig{Value: -2.}),
					"Bias":   initializers.NewFull(&initializers.FullConfig{Value: -1.}),
				},
				Device: dev,
			})(input)
			output := stream.Relu()(hidden)

			loss := losses.NewMSE()

			optim, err := optimizers.NewSGD(&optimizers.SGDConfig{LearningRate: 0.5})
			if err != nil {
				t.Fatal(err)
			}

			conf := &model.ModelConfig{
				Loss:      loss,
				Optimizer: optim,
			}

			m, err := model.NewModel(input, output, conf)
			if err != nil {
				t.Fatal(err)
			}

			conf.Loss = losses.NewBCE()

			// ----- when -----
			ix := [][]float64{{-2.}, {-1.}, {1.}, {2.}}
			iy := [][]float64{{0.}, {0.}, {1.}, {2.}}

			bg, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 2,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			err = m.Fit(bg, bg, &model.FitConfig{Epochs: 2})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of(ix, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := m.Predict([]tensor.Tensor{x})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Of([][]float64{{0.}, {0.}, {0.}, {2.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewModel(conf{Optimizer: SGD(lr=0.5)}) | conf.Optimizer = SGD(lr=100) then Fit for 2 epochs and Predict | returns same output as before config change", func(t *testing.T) {
			// ----- given -----
			input := stream.Input()
			hidden := stream.FC(&layers.FCConfig{
				Outputs: 1,
				Initializers: map[string]layers.Initializer{
					"Weight": initializers.NewFull(&initializers.FullConfig{Value: -2.}),
					"Bias":   initializers.NewFull(&initializers.FullConfig{Value: -1.}),
				},
				Device: dev,
			})(input)
			output := stream.Relu()(hidden)

			loss := losses.NewMSE()

			optim, err := optimizers.NewSGD(&optimizers.SGDConfig{LearningRate: 0.5})
			if err != nil {
				t.Fatal(err)
			}

			conf := &model.ModelConfig{
				Loss:      loss,
				Optimizer: optim,
			}

			m, err := model.NewModel(input, output, conf)
			if err != nil {
				t.Fatal(err)
			}

			conf.Optimizer, err = optimizers.NewSGD(&optimizers.SGDConfig{LearningRate: 100.})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			ix := [][]float64{{-2.}, {-1.}, {1.}, {2.}}
			iy := [][]float64{{0.}, {0.}, {1.}, {2.}}

			bg, err := batchgens.NewSimple(ix, iy, &batchgens.SimpleConfig{
				BatchSize: 2,
				Device:    dev,
			})
			if err != nil {
				t.Fatal(err)
			}

			err = m.Fit(bg, bg, &model.FitConfig{Epochs: 2})
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of(ix, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			y, err := m.Predict([]tensor.Tensor{x})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Of([][]float64{{0.}, {0.}, {0.}, {2.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("FC+ReLU model with W=-2 B=-1 | Fit 2 epochs, SaveWeights, Fit 1 more epoch, SaveWeights to the same path, then LoadWeights on a rebuilt model and Predict | returns [24, 15, 0, 0]", func(t *testing.T) {
			// ----- given -----
			prepareModel := func() (m *model.Model, err error) {
				input := stream.Input()
				p := stream.FC(&layers.FCConfig{
					Outputs: 1,
					Initializers: map[string]layers.Initializer{
						"Weight": initializers.NewFull(&initializers.FullConfig{Value: -2.}),
						"Bias":   initializers.NewFull(&initializers.FullConfig{Value: -1.}),
					},
					Device: dev,
				})(input)
				output := stream.Relu()(p)

				loss := losses.NewMSE()

				optim, err := optimizers.NewSGD(&optimizers.SGDConfig{LearningRate: 0.125})
				if err != nil {
					return m, err
				}

				return model.NewModel(input, output, &model.ModelConfig{
					Loss:      loss,
					Optimizer: optim,
				})
			}

			m, err := prepareModel()
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{{-2.}, {-1.}, {1.}, {2.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			path := filepath.Join(t.TempDir(), "model.qeep")

			bg, err := batchgens.NewSimple(
				[][]float64{{-1.}},
				[][]float64{{17.}},
				&batchgens.SimpleConfig{
					BatchSize: 1,
					Device:    dev,
				})
			if err != nil {
				t.Fatal(err)
			}

			// (W, B): (-2, -1) -> (-6, 3) -> (-8, 5)
			err = m.Fit(bg, nil, &model.FitConfig{Epochs: 2})
			if err != nil {
				t.Fatal(err)
			}

			err = m.SaveWeights(path)
			if err != nil {
				t.Fatal(err)
			}

			// (W, B): (-8, 5) -> (-9, 6)
			err = m.Fit(bg, nil, &model.FitConfig{Epochs: 1})
			if err != nil {
				t.Fatal(err)
			}

			err = m.SaveWeights(path)
			if err != nil {
				t.Fatal(err)
			}

			m, err = prepareModel()
			if err != nil {
				t.Fatal(err)
			}

			err = m.LoadWeights(path)
			if err != nil {
				t.Fatal(err)
			}

			y, err := m.Predict([]tensor.Tensor{x})
			if err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Of([][]float64{{24.}, {15.}, {0.}, {0.}}, &tensor.Config{Device: dev})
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

		t.Run("NewMultiInputModel(nil config) | returns error: config not to be nil", func(t *testing.T) {
			var (
				conf   *model.ModelConfig = nil
				input  *stream.Stream     = nil
				output *stream.Stream     = nil
				inputs                    = []*stream.Stream{input}
			)

			_, err := model.NewMultiInputModel(inputs, output, conf)
			if err == nil {
				t.Fatal("expected error because of nil input config")
			} else if err.Error() != "Model initialization failed: expected config not to be nil" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewMultiInputModel(no input streams) | returns error: expected at least one input stream", func(t *testing.T) {
			var (
				conf                    = new(model.ModelConfig)
				output *stream.Stream   = nil
				inputs []*stream.Stream = nil
			)

			_, err := model.NewMultiInputModel(inputs, output, conf)
			if err == nil {
				t.Fatal("expected error because of not having at least one input stream")
			} else if err.Error() != "Model initialization failed: expected to have at least one input stream" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewMultiInputModel(nil input stream at 0) | returns error: input stream at 0 not to be nil", func(t *testing.T) {
			var (
				conf                  = new(model.ModelConfig)
				input  *stream.Stream = nil
				output *stream.Stream = nil
				inputs                = []*stream.Stream{input}
			)

			_, err := model.NewMultiInputModel(inputs, output, conf)
			if err == nil {
				t.Fatal("expected error because of receiving nil input stream")
			} else if err.Error() != "Model initialization failed: expected input stream at position (0) not to be nil" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewMultiInputModel(uninitialized input stream at 0) | returns error: input stream at 0 not properly initialized", func(t *testing.T) {
			var (
				conf                  = new(model.ModelConfig)
				input                 = new(stream.Stream)
				output *stream.Stream = nil
				inputs                = []*stream.Stream{input}
			)

			_, err := model.NewMultiInputModel(inputs, output, conf)
			if err == nil {
				t.Fatal("expected error because of receiving input stream which is not properly initialized")
			} else if err.Error() != "Model initialization failed: expected input stream at position (0) to be proparely initialized" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewMultiInputModel(non-Input layer stream at 0) | returns error: input stream at 0 must contain Input layer", func(t *testing.T) {
			var (
				conf                  = new(model.ModelConfig)
				input                 = stream.Tanh()()
				output *stream.Stream = nil
				inputs                = []*stream.Stream{input}
			)

			_, err := model.NewMultiInputModel(inputs, output, conf)
			if err == nil {
				t.Fatal("expected error because of receiving input stream which does not contain layer of type 'Input'")
			} else if err.Error() != "Model initialization failed: expected input stream at position (0) to contain layer of type 'Input'" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewMultiInputModel(nil output stream) | returns error: output stream not to be nil", func(t *testing.T) {
			var (
				conf                  = new(model.ModelConfig)
				input                 = stream.Input()
				output *stream.Stream = nil
				inputs                = []*stream.Stream{input}
			)

			_, err := model.NewMultiInputModel(inputs, output, conf)
			if err == nil {
				t.Fatal("expected error because of receiving nil output stream")
			} else if err.Error() != "Model initialization failed: expected output stream not to be nil" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewMultiInputModel(uninitialized output stream) | returns error: output stream not properly initialized", func(t *testing.T) {
			var (
				conf   = new(model.ModelConfig)
				input  = stream.Input()
				output = new(stream.Stream)
				inputs = []*stream.Stream{input}
			)

			_, err := model.NewMultiInputModel(inputs, output, conf)
			if err == nil {
				t.Fatal("expected error because of receiving output stream which is not properly initialized")
			} else if err.Error() != "Model initialization failed: expected output stream to be proparely initialized" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewMultiInputModel(output with Softmax Dim=-1) | returns error: Softmax Dim not to be negative", func(t *testing.T) {
			var (
				conf   = new(model.ModelConfig)
				input  = stream.Input()
				output = stream.Softmax(&activations.SoftmaxConfig{Dim: -1})(input)
				inputs = []*stream.Stream{input}
			)

			_, err := model.NewMultiInputModel(inputs, output, conf)
			if err == nil {
				t.Fatal("expected error because of receiving output stream which is not properly initialized")
			} else if err.Error() != "Model initialization failed: \n(Layer 1): Softmax config data validation failed: expected 'Dim' not to be negative: got (-1)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("initialized model | Fit(nil config) | returns error: Fit config not to be nil", func(t *testing.T) {
			input := stream.Input()
			output := stream.Softmax(&activations.SoftmaxConfig{Dim: 1})(input)

			m, err := model.NewMultiInputModel([]*stream.Stream{input}, output, new(model.ModelConfig))
			if err != nil {
				t.Fatal(err)
			}

			err = m.Fit(nil, nil, nil)
			if err == nil {
				t.Fatal("expected error because of nil Fit config")
			} else if err.Error() != "Fit config data validation failed: expected config not to be nil" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("initialized model | Fit(Epochs=0) | returns error: Epochs to be positive", func(t *testing.T) {
			input := stream.Input()
			output := stream.Softmax(&activations.SoftmaxConfig{Dim: 1})(input)

			m, err := model.NewMultiInputModel([]*stream.Stream{input}, output, new(model.ModelConfig))
			if err != nil {
				t.Fatal(err)
			}

			err = m.Fit(nil, nil, &model.FitConfig{Epochs: 0})
			if err == nil {
				t.Fatal("expected error because of 0 epochs")
			} else if err.Error() != "Fit config data validation failed: expected 'Epochs' to be positive: got (0)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("1-input model | Predict with 2 inputs | returns error: expected exactly 1 input tensor", func(t *testing.T) {
			input := stream.Input()
			output := stream.Softmax(&activations.SoftmaxConfig{Dim: 1})(input)

			m, err := model.NewMultiInputModel([]*stream.Stream{input}, output, new(model.ModelConfig))
			if err != nil {
				t.Fatal(err)
			}

			_, err = m.Predict([]tensor.Tensor{nil, nil})
			if err == nil {
				t.Fatal("expected error because of wrong number of input tensors")
			} else if err.Error() != "Predict operation failed: expected exactly (1) input tensors: got (2)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("FC model with uninitialized weights | SaveWeights | returns error: unsupported tensor implementation", func(t *testing.T) {
			input := stream.Input()
			output := stream.FC(&layers.FCConfig{Outputs: 1, Device: dev})(input)

			m, err := model.NewModel(input, output, new(model.ModelConfig))
			if err != nil {
				t.Fatal(err)
			}

			path := filepath.Join(t.TempDir(), "model.qeep")

			err = m.SaveWeights(path)
			if err == nil {
				t.Fatal("expected error because of uninitialized weights")
			} else if err.Error() != "SaveWeights operation failed: (Layer 1): save operation on node: Save tensor implementation validation failed: unsupported tensor implementation" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("initialized FC model | SaveWeights to unwritable path | returns error: no such file or directory", func(t *testing.T) {
			input := stream.Input()
			output := stream.FC(&layers.FCConfig{Outputs: 1, Device: dev})(input)

			m, err := model.NewModel(input, output, new(model.ModelConfig))
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{{1.}, {2.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = m.Predict([]tensor.Tensor{x}) // weight initialization
			if err != nil {
				t.Fatal(err)
			}

			path := filepath.Join(t.TempDir(), "missing-dir", "model.qeep")

			err = m.SaveWeights(path)
			if err == nil {
				t.Fatal("expected error because of unwritable path")
			} else if err.Error() != fmt.Sprintf("SaveWeights operation failed: open %s: no such file or directory", path) {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("FC model | LoadWeights from non-existing path | returns error: no such file or directory", func(t *testing.T) {
			input := stream.Input()
			output := stream.FC(&layers.FCConfig{Outputs: 1, Device: dev})(input)

			m, err := model.NewModel(input, output, new(model.ModelConfig))
			if err != nil {
				t.Fatal(err)
			}

			path := filepath.Join(t.TempDir(), "does-not-exist.qeep")

			err = m.LoadWeights(path)
			if err == nil {
				t.Fatal("expected error because of non-existing path")
			} else if err.Error() != fmt.Sprintf("LoadWeights operation failed: open %s: no such file or directory", path) {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("FC model | LoadWeights from non-archive file | returns error: not a valid zip file", func(t *testing.T) {
			input := stream.Input()
			output := stream.FC(&layers.FCConfig{Outputs: 1, Device: dev})(input)

			m, err := model.NewModel(input, output, new(model.ModelConfig))
			if err != nil {
				t.Fatal(err)
			}

			path := filepath.Join(t.TempDir(), "model.qeep")

			err = os.WriteFile(path, []byte("this is not a zip archive"), 0o644)
			if err != nil {
				t.Fatal(err)
			}

			err = m.LoadWeights(path)
			if err == nil {
				t.Fatal("expected error because path is not an archive")
			} else if err.Error() != "LoadWeights operation failed: zip: not a valid zip file" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("FC model saved | LoadWeights onto ReLU+FC model | returns error: weight file of node not found", func(t *testing.T) {
			prepareSourceModel := func() (m *model.Model, err error) {
				input := stream.Input()
				output := stream.FC(&layers.FCConfig{Outputs: 1, Device: dev})(input)

				return model.NewModel(input, output, new(model.ModelConfig))
			}
			prepareTargetModel := func() (m *model.Model, err error) {
				input := stream.Input()
				p := stream.Relu()(input)
				output := stream.FC(&layers.FCConfig{Outputs: 1, Device: dev})(p)

				return model.NewModel(input, output, new(model.ModelConfig))
			}

			m, err := prepareSourceModel()
			if err != nil {
				t.Fatal(err)
			}

			x, err := tensor.Of([][]float64{{1.}, {2.}}, &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			_, err = m.Predict([]tensor.Tensor{x}) // weight initialization
			if err != nil {
				t.Fatal(err)
			}

			path := filepath.Join(t.TempDir(), "model.qeep")

			err = m.SaveWeights(path)
			if err != nil {
				t.Fatal(err)
			}

			m, err = prepareTargetModel()
			if err != nil {
				t.Fatal(err)
			}

			err = m.LoadWeights(path)
			if err == nil {
				t.Fatal("expected error because of mismatching weight ids between saved and target models")
			} else if !regexp.MustCompile(`^LoadWeights operation failed: \(Layer 2\): load operation on node: Load operation failed: open .+\.qeep: no such file or directory$`).MatchString(err.Error()) {
				t.Fatal("unexpected error message returned")
			}
		})
	})
}

package node_test

import (
	"fmt"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sahandsafizadeh/qeep/component/layers"
	"github.com/sahandsafizadeh/qeep/component/layers/activations"
	"github.com/sahandsafizadeh/qeep/component/optimizers"
	"github.com/sahandsafizadeh/qeep/model/internal/node"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestNode(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("6-node graph (3 parents, 1 middle, 2 children) | Layer() | returns the layer passed to NewNode", func(t *testing.T) {
			lp1 := activations.NewTanh()
			lp2 := activations.NewTanh()
			lp3 := activations.NewTanh()
			lm1 := activations.NewRelu()
			lc1 := activations.NewSigmoid()
			lc2 := activations.NewSigmoid()

			np1 := node.NewNode(lp1)
			np2 := node.NewNode(lp2)
			np3 := node.NewNode(lp3)
			nm1 := node.NewNode(lm1)
			nc1 := node.NewNode(lc1)
			nc2 := node.NewNode(lc2)

			if np1.Layer() != lp1 {
				t.Fatal("unexpected node Layer")
			}
			if np2.Layer() != lp2 {
				t.Fatal("unexpected node Layer")
			}
			if np3.Layer() != lp3 {
				t.Fatal("unexpected node Layer")
			}
			if nm1.Layer() != lm1 {
				t.Fatal("unexpected node Layer")
			}
			if nc1.Layer() != lc1 {
				t.Fatal("unexpected node Layer")
			}
			if nc2.Layer() != lc2 {
				t.Fatal("unexpected node Layer")
			}
		})

		t.Run("6-node graph before any Forward | Result() | returns nil for all nodes", func(t *testing.T) {
			np1 := node.NewNode(activations.NewTanh())
			np2 := node.NewNode(activations.NewTanh())
			np3 := node.NewNode(activations.NewTanh())
			nm1 := node.NewNode(activations.NewRelu())
			nc1 := node.NewNode(activations.NewSigmoid())
			nc2 := node.NewNode(activations.NewSigmoid())

			if np1.Result() != nil {
				t.Fatal("unexpected node Result")
			}
			if np2.Result() != nil {
				t.Fatal("unexpected node Result")
			}
			if np3.Result() != nil {
				t.Fatal("unexpected node Result")
			}
			if nm1.Result() != nil {
				t.Fatal("unexpected node Result")
			}
			if nc1.Result() != nil {
				t.Fatal("unexpected node Result")
			}
			if nc2.Result() != nil {
				t.Fatal("unexpected node Result")
			}
		})

		t.Run("6-node graph with parents and children wired | Parents() | returns correct parent list for each node", func(t *testing.T) {
			np1 := node.NewNode(activations.NewTanh())
			np2 := node.NewNode(activations.NewTanh())
			np3 := node.NewNode(activations.NewTanh())
			nm1 := node.NewNode(activations.NewRelu())
			nc1 := node.NewNode(activations.NewSigmoid())
			nc2 := node.NewNode(activations.NewSigmoid())

			np1.AddChild(nm1)
			np2.AddChild(nm1)
			np3.AddChild(nm1)
			nm1.AddParent(np1)
			nm1.AddParent(np2)
			nm1.AddParent(np3)
			nm1.AddChild(nc1)
			nm1.AddChild(nc2)
			nc1.AddParent(nm1)
			nc2.AddParent(nm1)

			if !slices.Equal(np1.Parents(), nil) {
				t.Fatal("unexpected node Parents")
			}
			if !slices.Equal(np2.Parents(), nil) {
				t.Fatal("unexpected node Parents")
			}
			if !slices.Equal(np3.Parents(), nil) {
				t.Fatal("unexpected node Parents")
			}
			if !slices.Equal(nm1.Parents(), []*node.Node{np1, np2, np3}) {
				t.Fatal("unexpected node Parents")
			}
			if !slices.Equal(nc1.Parents(), []*node.Node{nm1}) {
				t.Fatal("unexpected node Parents")
			}
			if !slices.Equal(nc2.Parents(), []*node.Node{nm1}) {
				t.Fatal("unexpected node Parents")
			}
		})

		t.Run("6-node graph with parents and children wired | Children() | returns correct children list for each node", func(t *testing.T) {
			np1 := node.NewNode(activations.NewTanh())
			np2 := node.NewNode(activations.NewTanh())
			np3 := node.NewNode(activations.NewTanh())
			nm1 := node.NewNode(activations.NewRelu())
			nc1 := node.NewNode(activations.NewSigmoid())
			nc2 := node.NewNode(activations.NewSigmoid())

			np1.AddChild(nm1)
			np2.AddChild(nm1)
			np3.AddChild(nm1)
			nm1.AddParent(np1)
			nm1.AddParent(np2)
			nm1.AddParent(np3)
			nm1.AddChild(nc1)
			nm1.AddChild(nc2)
			nc1.AddParent(nm1)
			nc2.AddParent(nm1)

			if !slices.Equal(np1.Children(), []*node.Node{nm1}) {
				t.Fatal("unexpected node Children")
			}
			if !slices.Equal(np2.Children(), []*node.Node{nm1}) {
				t.Fatal("unexpected node Children")
			}
			if !slices.Equal(np3.Children(), []*node.Node{nm1}) {
				t.Fatal("unexpected node Children")
			}
			if !slices.Equal(nm1.Children(), []*node.Node{nc1, nc2}) {
				t.Fatal("unexpected node Children")
			}
			if !slices.Equal(nc1.Children(), nil) {
				t.Fatal("unexpected node Children")
			}
			if !slices.Equal(nc2.Children(), nil) {
				t.Fatal("unexpected node Children")
			}
		})

		t.Run("6-node graph with NLayer set | NLayer() | returns the value set by SetNLayer", func(t *testing.T) {
			np1 := node.NewNode(activations.NewTanh())
			np2 := node.NewNode(activations.NewTanh())
			np3 := node.NewNode(activations.NewTanh())
			nm1 := node.NewNode(activations.NewRelu())
			nc1 := node.NewNode(activations.NewSigmoid())
			nc2 := node.NewNode(activations.NewSigmoid())

			np1.SetNLayer(0)
			np2.SetNLayer(0)
			np3.SetNLayer(0)
			nm1.SetNLayer(1)
			nc1.SetNLayer(2)
			nc2.SetNLayer(2)

			if np1.NLayer() != 0 {
				t.Fatal("unexpected node NLayer")
			}
			if np2.NLayer() != 0 {
				t.Fatal("unexpected node NLayer")
			}
			if np3.NLayer() != 0 {
				t.Fatal("unexpected node NLayer")
			}
			if nm1.NLayer() != 1 {
				t.Fatal("unexpected node NLayer")
			}
			if nc1.NLayer() != 2 {
				t.Fatal("unexpected node NLayer")
			}
			if nc2.NLayer() != 2 {
				t.Fatal("unexpected node NLayer")
			}
		})

		t.Run("Input seeding [1,1], WeightedLayer(a=3, b=2), Relu | EnableGrad() then Forward() on all nodes | returns input=[1,1], weighted=[6,6], activation=[6,6]", func(t *testing.T) {
			// ----- given -----
			li := layers.NewInput()
			li.SeedFunc = func() tensor.Tensor {
				x, err := tensor.Full([]int{2}, 1., &tensor.Config{Device: dev})
				if err != nil {
					t.Fatal(err)
				}
				return x
			}

			lw, err := newSimpleWeightedLayer(&tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			la := activations.NewRelu()

			ni := node.NewNode(li)
			nw := node.NewNode(lw)
			na := node.NewNode(la)

			ni.AddChild(nw)
			nw.AddParent(ni)
			nw.AddChild(na)
			na.AddParent(nw)

			ni.SetNLayer(0)
			nw.SetNLayer(1)
			na.SetNLayer(2)

			// ----- when -----
			if err := ni.EnableGrad(); err != nil {
				t.Fatal(err)
			}
			if err := nw.EnableGrad(); err != nil {
				t.Fatal(err)
			}
			if err := na.EnableGrad(); err != nil {
				t.Fatal(err)
			}

			if err := ni.Forward(); err != nil {
				t.Fatal(err)
			}
			if err := nw.Forward(); err != nil {
				t.Fatal(err)
			}
			if err := na.Forward(); err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Full([]int{2}, 1., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			if eq, err := ni.Result().Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}

			h, err = tensor.Full([]int{2}, 6., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			if eq, err := nw.Result().Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}

			h, err = tensor.Full([]int{2}, 6., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			if eq, err := na.Result().Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("Input seeding [1,1], WeightedLayer(a=3, b=2), Relu with grad enabled | Forward() then BackPropagate then Optimize(SGD lr=1) | expected trainable a updated from 3 to 2 and non-trainable b unchanged at 2", func(t *testing.T) {
			// ----- given -----
			li := layers.NewInput()
			li.SeedFunc = func() tensor.Tensor {
				x, err := tensor.Full([]int{2}, 1., &tensor.Config{Device: dev})
				if err != nil {
					t.Fatal(err)
				}
				return x
			}

			lw, err := newSimpleWeightedLayer(&tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			la := activations.NewRelu()

			optim, err := optimizers.NewSGD(&optimizers.SGDConfig{LearningRate: 1.})
			if err != nil {
				t.Fatal(err)
			}

			ni := node.NewNode(li)
			nw := node.NewNode(lw)
			na := node.NewNode(la)

			ni.AddChild(nw)
			nw.AddParent(ni)
			nw.AddChild(na)
			na.AddParent(nw)

			ni.SetNLayer(0)
			nw.SetNLayer(1)
			na.SetNLayer(2)

			// ----- when -----
			if err := ni.EnableGrad(); err != nil {
				t.Fatal(err)
			}
			if err := nw.EnableGrad(); err != nil {
				t.Fatal(err)
			}
			if err := na.EnableGrad(); err != nil {
				t.Fatal(err)
			}

			if err := ni.Forward(); err != nil {
				t.Fatal(err)
			}
			if err := nw.Forward(); err != nil {
				t.Fatal(err)
			}
			if err := na.Forward(); err != nil {
				t.Fatal(err)
			}

			err = tensor.BackPropagate(na.Result())
			if err != nil {
				t.Fatal(err)
			}

			if err := ni.Optimize(optim); err != nil {
				t.Fatal(err)
			}
			if err := nw.Optimize(optim); err != nil {
				t.Fatal(err)
			}
			if err := na.Optimize(optim); err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Full([]int{2}, 2., &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			if eq, err := lw.a.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}

			h, err = tensor.Full([]int{2}, 2., &tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			if eq, err := lw.b.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("Input seeding [1,1], WeightedLayer(a=3, b=2) optimized to a=2, Relu | DisableGrad() then Forward() on all nodes | returns input=[1,1], weighted=[5,5], activation=[5,5]", func(t *testing.T) {
			// ----- given -----
			li := layers.NewInput()
			li.SeedFunc = func() tensor.Tensor {
				x, err := tensor.Full([]int{2}, 1., &tensor.Config{Device: dev})
				if err != nil {
					t.Fatal(err)
				}
				return x
			}

			lw, err := newSimpleWeightedLayer(&tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			la := activations.NewRelu()

			optim, err := optimizers.NewSGD(&optimizers.SGDConfig{LearningRate: 1.})
			if err != nil {
				t.Fatal(err)
			}

			ni := node.NewNode(li)
			nw := node.NewNode(lw)
			na := node.NewNode(la)

			ni.AddChild(nw)
			nw.AddParent(ni)
			nw.AddChild(na)
			na.AddParent(nw)

			ni.SetNLayer(0)
			nw.SetNLayer(1)
			na.SetNLayer(2)

			// ----- when -----
			if err := ni.EnableGrad(); err != nil {
				t.Fatal(err)
			}
			if err := nw.EnableGrad(); err != nil {
				t.Fatal(err)
			}
			if err := na.EnableGrad(); err != nil {
				t.Fatal(err)
			}

			if err := ni.Forward(); err != nil {
				t.Fatal(err)
			}
			if err := nw.Forward(); err != nil {
				t.Fatal(err)
			}
			if err := na.Forward(); err != nil {
				t.Fatal(err)
			}

			err = tensor.BackPropagate(na.Result())
			if err != nil {
				t.Fatal(err)
			}

			if err := ni.Optimize(optim); err != nil {
				t.Fatal(err)
			}
			if err := nw.Optimize(optim); err != nil {
				t.Fatal(err)
			}
			if err := na.Optimize(optim); err != nil {
				t.Fatal(err)
			}

			if err := ni.DisableGrad(); err != nil {
				t.Fatal(err)
			}
			if err := nw.DisableGrad(); err != nil {
				t.Fatal(err)
			}
			if err := na.DisableGrad(); err != nil {
				t.Fatal(err)
			}

			if err := ni.Forward(); err != nil {
				t.Fatal(err)
			}
			if err := nw.Forward(); err != nil {
				t.Fatal(err)
			}
			if err := na.Forward(); err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Full([]int{2}, 1., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			if eq, err := ni.Result().Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}

			h, err = tensor.Full([]int{2}, 5., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			if eq, err := nw.Result().Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}

			h, err = tensor.Full([]int{2}, 5., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			if eq, err := na.Result().Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("Input seeding [1,1], WeightedLayer(a=3, b=2), Relu | Save() on all nodes, weights set to nil, then Load() and Forward() on all nodes | returns a=3, b=2, input=[1,1], weighted=[6,6], activation=[6,6]", func(t *testing.T) {
			// ----- given -----
			li := layers.NewInput()
			li.SeedFunc = func() tensor.Tensor {
				x, err := tensor.Full([]int{2}, 1., &tensor.Config{Device: dev})
				if err != nil {
					t.Fatal(err)
				}
				return x
			}

			lw, err := newSimpleWeightedLayer(&tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			la := activations.NewRelu()

			ni := node.NewNode(li)
			nw := node.NewNode(lw)
			na := node.NewNode(la)

			ni.AddChild(nw)
			nw.AddParent(ni)
			nw.AddChild(na)
			na.AddParent(nw)

			ni.SetNLayer(0)
			nw.SetNLayer(1)
			na.SetNLayer(2)

			// ----- when -----
			dir := t.TempDir()

			if err := ni.Save(dir, 0); err != nil {
				t.Fatal(err)
			}
			if err := nw.Save(dir, 1); err != nil {
				t.Fatal(err)
			}
			if err := na.Save(dir, 2); err != nil {
				t.Fatal(err)
			}

			lw.a = nil
			lw.b = nil

			if err := ni.Load(dir, 0); err != nil {
				t.Fatal(err)
			}
			if err := nw.Load(dir, 1); err != nil {
				t.Fatal(err)
			}
			if err := na.Load(dir, 2); err != nil {
				t.Fatal(err)
			}

			if err := ni.Forward(); err != nil {
				t.Fatal(err)
			}
			if err := nw.Forward(); err != nil {
				t.Fatal(err)
			}
			if err := na.Forward(); err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Full([]int{2}, 3., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			if eq, err := lw.a.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}

			h, err = tensor.Full([]int{2}, 2., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			if eq, err := lw.b.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}

			h, err = tensor.Full([]int{2}, 1., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			if eq, err := ni.Result().Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}

			h, err = tensor.Full([]int{2}, 6., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			if eq, err := nw.Result().Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}

			h, err = tensor.Full([]int{2}, 6., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			if eq, err := na.Result().Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("Input seeding [1,1], WeightedLayer(a=3, b=2) optimized to a=2, Relu | Save() then weights set to nil then Load() then DisableGrad() then Forward() on all nodes | expected a=2 and b=2 restored, with input=[1,1], weighted=[5,5], activation=[5,5]", func(t *testing.T) {
			// ----- given -----
			li := layers.NewInput()
			li.SeedFunc = func() tensor.Tensor {
				x, err := tensor.Full([]int{2}, 1., &tensor.Config{Device: dev})
				if err != nil {
					t.Fatal(err)
				}
				return x
			}

			lw, err := newSimpleWeightedLayer(&tensor.Config{
				Device:    dev,
				GradTrack: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			la := activations.NewRelu()

			optim, err := optimizers.NewSGD(&optimizers.SGDConfig{LearningRate: 1.})
			if err != nil {
				t.Fatal(err)
			}

			ni := node.NewNode(li)
			nw := node.NewNode(lw)
			na := node.NewNode(la)

			ni.AddChild(nw)
			nw.AddParent(ni)
			nw.AddChild(na)
			na.AddParent(nw)

			ni.SetNLayer(0)
			nw.SetNLayer(1)
			na.SetNLayer(2)

			if err := ni.EnableGrad(); err != nil {
				t.Fatal(err)
			}
			if err := nw.EnableGrad(); err != nil {
				t.Fatal(err)
			}
			if err := na.EnableGrad(); err != nil {
				t.Fatal(err)
			}

			if err := ni.Forward(); err != nil {
				t.Fatal(err)
			}
			if err := nw.Forward(); err != nil {
				t.Fatal(err)
			}
			if err := na.Forward(); err != nil {
				t.Fatal(err)
			}

			err = tensor.BackPropagate(na.Result())
			if err != nil {
				t.Fatal(err)
			}

			if err := ni.Optimize(optim); err != nil {
				t.Fatal(err)
			}
			if err := nw.Optimize(optim); err != nil {
				t.Fatal(err)
			}
			if err := na.Optimize(optim); err != nil {
				t.Fatal(err)
			}

			// ----- when -----
			dir := t.TempDir()

			if err := ni.Save(dir, 0); err != nil {
				t.Fatal(err)
			}
			if err := nw.Save(dir, 1); err != nil {
				t.Fatal(err)
			}
			if err := na.Save(dir, 2); err != nil {
				t.Fatal(err)
			}

			lw.a = nil
			lw.b = nil

			if err := ni.Load(dir, 0); err != nil {
				t.Fatal(err)
			}
			if err := nw.Load(dir, 1); err != nil {
				t.Fatal(err)
			}
			if err := na.Load(dir, 2); err != nil {
				t.Fatal(err)
			}

			if err := ni.DisableGrad(); err != nil {
				t.Fatal(err)
			}
			if err := nw.DisableGrad(); err != nil {
				t.Fatal(err)
			}
			if err := na.DisableGrad(); err != nil {
				t.Fatal(err)
			}

			if err := ni.Forward(); err != nil {
				t.Fatal(err)
			}
			if err := nw.Forward(); err != nil {
				t.Fatal(err)
			}
			if err := na.Forward(); err != nil {
				t.Fatal(err)
			}

			// ----- then -----
			h, err := tensor.Full([]int{2}, 2., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			if eq, err := lw.a.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}

			h, err = tensor.Full([]int{2}, 2., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			if eq, err := lw.b.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}

			h, err = tensor.Full([]int{2}, 1., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			if eq, err := ni.Result().Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}

			h, err = tensor.Full([]int{2}, 5., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			if eq, err := nw.Result().Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}

			h, err = tensor.Full([]int{2}, 5., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			if eq, err := na.Result().Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		// ============================== validations ==============================

		t.Run("FC node with 2 parent inputs | Forward() | returns error: expected exactly one input tensor", func(t *testing.T) {
			li1 := layers.NewInput()
			li2 := layers.NewInput()

			li1.SeedFunc = func() tensor.Tensor { return nil }
			li2.SeedFunc = func() tensor.Tensor { return nil }

			lw, err := layers.NewFC(&layers.FCConfig{Outputs: 1})
			if err != nil {
				t.Fatal(err)
			}

			ni1 := node.NewNode(li1)
			ni2 := node.NewNode(li2)
			nw := node.NewNode(lw)

			ni1.AddChild(nw)
			ni2.AddChild(nw)
			nw.AddParent(ni1)
			nw.AddParent(ni2)

			ni1.SetNLayer(0)
			ni2.SetNLayer(0)
			nw.SetNLayer(1)

			err = nw.Forward()
			if err == nil {
				t.Fatal("expected error because of FC forward validation")
			} else if err.Error() != "forward operation on node: FC input data validation failed: expected exactly one input tensor: got (2)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("FC node with nil result | Optimize(SGD) | returns error: optimized tensor is nil", func(t *testing.T) {
			li1 := layers.NewInput()
			li2 := layers.NewInput()

			li1.SeedFunc = func() tensor.Tensor { return nil }
			li2.SeedFunc = func() tensor.Tensor { return nil }

			lw, err := layers.NewFC(&layers.FCConfig{Outputs: 1})
			if err != nil {
				t.Fatal(err)
			}

			optim, err := optimizers.NewSGD(nil)
			if err != nil {
				t.Fatal(err)
			}

			ni1 := node.NewNode(li1)
			ni2 := node.NewNode(li2)
			nw := node.NewNode(lw)

			ni1.AddChild(nw)
			ni2.AddChild(nw)
			nw.AddParent(ni1)
			nw.AddParent(ni2)

			ni1.SetNLayer(0)
			ni2.SetNLayer(0)
			nw.SetNLayer(1)

			err = nw.Optimize(optim)
			if err == nil {
				t.Fatal("expected error because of optimizer validation")
			} else if err.Error() != "optimize operation on node: SGD input data validation failed: expected optimized tensor not to be nil" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("WeightedLayer node with unsupported tensor implementation as weight | DisableGrad() | returns error: unsupported tensor implementation", func(t *testing.T) {
			lw := &simple2DWeightedLayer{a: struct{ tensor.Tensor }{}}

			nw := node.NewNode(lw)

			err := nw.DisableGrad()
			if err == nil {
				t.Fatal("expected error because of tensor implementation validation")
			} else if err.Error() != "disable grad operation on node: ResetGradient tensor implementation validation failed: unsupported tensor implementation" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("WeightedLayer node with unsupported tensor implementation as weight | EnableGrad() | returns error: unsupported tensor implementation", func(t *testing.T) {
			lw := &simple2DWeightedLayer{a: struct{ tensor.Tensor }{}}

			nw := node.NewNode(lw)

			err := nw.EnableGrad()
			if err == nil {
				t.Fatal("expected error because of tensor implementation validation")
			} else if err.Error() != "enable grad operation on node: ResetGradient tensor implementation validation failed: unsupported tensor implementation" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("WeightedLayer node with non-existing directory | Save() | returns error: no such file or directory", func(t *testing.T) {
			lw, err := newSimpleWeightedLayer(&tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			nw := node.NewNode(lw)

			dir := filepath.Join(t.TempDir(), "missing-dir")
			path := filepath.Join(dir, "0_0.qeep")

			err = nw.Save(dir, 0)
			if err == nil {
				t.Fatal("expected error because of unwritable path")
			} else if err.Error() != fmt.Sprintf("save operation on node: Save operation failed: open %s: no such file or directory", path) {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("WeightedLayer node with non-existing directory | Load() | returns error: no such file or directory", func(t *testing.T) {
			lw, err := newSimpleWeightedLayer(&tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			nw := node.NewNode(lw)

			dir := filepath.Join(t.TempDir(), "missing-dir")
			path := filepath.Join(dir, "0_0.qeep")

			err = nw.Load(dir, 0)
			if err == nil {
				t.Fatal("expected error because of non-existing path")
			} else if err.Error() != fmt.Sprintf("load operation on node: Load operation failed: open %s: no such file or directory", path) {
				t.Fatal("unexpected error message returned")
			}
		})
	})
}

/* ----- helpers ----- */

type simple2DWeightedLayer struct {
	a   tensor.Tensor
	b   tensor.Tensor
	dev tensor.Device
}

func newSimpleWeightedLayer(conf *tensor.Config) (c *simple2DWeightedLayer, err error) {
	a, err := tensor.Full([]int{2}, 3., conf)
	if err != nil {
		return c, err
	}

	b, err := tensor.Full([]int{2}, 2., conf)
	if err != nil {
		return c, err
	}

	return &simple2DWeightedLayer{a, b, conf.Device}, nil
}

func (c *simple2DWeightedLayer) Forward(xs ...tensor.Tensor) (y tensor.Tensor, err error) {
	x := xs[0]

	y, err = x.Add(c.a)
	if err != nil {
		return y, err
	}

	y, err = y.Add(c.b)
	if err != nil {
		return y, err
	}

	return y, nil
}

func (c *simple2DWeightedLayer) Weights() []layers.Weight {
	return []layers.Weight{
		{
			Value:     &c.a,
			Device:    c.dev,
			Trainable: true,
		},
		{
			Value:     &c.b,
			Device:    c.dev,
			Trainable: false,
		},
	}
}

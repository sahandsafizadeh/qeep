package node

import (
	"fmt"

	"github.com/sahandsafizadeh/qeep/model/internal/contract"
	"github.com/sahandsafizadeh/qeep/tensor"
)

type Node struct {
	layer    contract.Layer
	result   tensor.Tensor
	parents  []*Node
	children []*Node
	nlayer   int
}

func NewNode(layer contract.Layer) *Node {
	return &Node{layer: layer}
}

func (n *Node) Layer() contract.Layer {
	return n.layer
}

func (n *Node) Result() tensor.Tensor {
	return n.result
}

func (n *Node) Parents() []*Node {
	return n.parents
}

func (n *Node) Children() []*Node {
	return n.children
}

func (n *Node) NLayer() int {
	return n.nlayer
}

func (n *Node) AddParent(p *Node) {
	n.parents = append(n.parents, p)
}

func (n *Node) AddChild(c *Node) {
	n.children = append(n.children, c)
}

func (n *Node) SetNLayer(nlayer int) {
	n.nlayer = nlayer
}

func (n *Node) Forward() (err error) {
	xs := make([]tensor.Tensor, len(n.parents))
	for i, p := range n.parents {
		xs[i] = p.result
	}

	y, err := n.layer.Forward(xs...)
	if err != nil {
		return fmt.Errorf("forward operation on node: %w", err)
	}

	n.result = y

	return nil
}

func (n *Node) Optimize(optimizer contract.Optimizer) (err error) {
	wl, ok := n.layer.(contract.WeightedLayer)
	if !ok {
		return nil
	}

	for _, w := range wl.Weights() {
		if !w.Trainable {
			continue
		}

		err = optimizer.Update(w.Value)
		if err != nil {
			return fmt.Errorf("optimize operation on node: %w", err)
		}
	}

	return nil
}

func (n *Node) DisableGrad() (err error) {
	wl, ok := n.layer.(contract.WeightedLayer)
	if !ok {
		return nil
	}

	for _, w := range wl.Weights() {
		if wv := *w.Value; wv != nil /* due to lazy weight initialization, weight might still need a Forward call */ {
			err = tensor.ResetGradient(wv, false)
			if err != nil {
				return fmt.Errorf("disable grad operation on node: %w", err)
			}
		}
	}

	return nil
}

func (n *Node) EnableGrad() (err error) {
	wl, ok := n.layer.(contract.WeightedLayer)
	if !ok {
		return nil
	}

	for _, w := range wl.Weights() {
		if wv := *w.Value; wv != nil /* due to lazy weight initialization, weight might still need a Forward call */ {
			err = tensor.ResetGradient(wv, w.Trainable)
			if err != nil {
				return fmt.Errorf("enable grad operation on node: %w", err)
			}
		}
	}

	return nil
}
